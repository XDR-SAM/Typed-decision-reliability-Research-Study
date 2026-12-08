"""Persistent frozen research controller with explicit commissioning gates."""
import argparse
import fcntl
import hashlib
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from inventory import matrix
from kaggle_probe import clean
from api_roundtrip import monitor as monitor_api_probe
from monitor_transport import monitor as monitor_transport_probe
from quota_monitor import refresh as refresh_quota
from gpu_manager import tick as tick_gpu
from live_logs import collect as collect_live_logs
from deployment_settings import HISTORICAL_NOTEBOOK


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, indent=2)+'\n')


def atomic_text(path, value):
    temporary = path.with_name(path.name+'.tmp')
    with temporary.open('w') as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    fd = os.open(str(path.parent), os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def open_database(base):
    db = sqlite3.connect(base/'job_state.sqlite', timeout=30)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA synchronous=FULL')
    db.executescript('''
        CREATE TABLE IF NOT EXISTS jobs (
            run_id TEXT PRIMARY KEY, priority INTEGER UNIQUE NOT NULL,
            specification TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'blocked',
            kernel_ref TEXT, version INTEGER, attempts INTEGER NOT NULL DEFAULT 0,
            latest_verified_checkpoint TEXT, updated_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL,
            kind TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS probes (
            name TEXT PRIMARY KEY, state TEXT NOT NULL, failures INTEGER NOT NULL,
            next_attempt REAL NOT NULL, checked_at TEXT, detail TEXT);
        CREATE UNIQUE INDEX IF NOT EXISTS one_live_job ON jobs((1))
            WHERE state IN ('submitting', 'submitted', 'running', 'collecting');
    ''')
    with db:
        for priority, run in enumerate(matrix()):
            serialized = json.dumps(run, sort_keys=True)
            old = db.execute('SELECT specification FROM jobs WHERE run_id=?', (run['run_id'],)).fetchone()
            if old and old[0] != serialized:
                raise RuntimeError('Protocol/queue drift detected; refuse to modify an existing experiment')
            db.execute('INSERT OR IGNORE INTO jobs(run_id,priority,specification,updated_at) VALUES(?,?,?,?)',
                       (run['run_id'], priority, serialized, now()))
        db.execute("INSERT OR IGNORE INTO settings VALUES('deployment_stage','preflight_only')")
    return db


def event(db, base, kind, payload):
    stamp = now()
    payload = json.loads(clean(json.dumps(payload)))
    with db:
        cursor = db.execute('INSERT INTO events(timestamp,kind,payload) VALUES(?,?,?)',
                            (stamp, kind, json.dumps(payload)))
    # SQLite remains authoritative if a crash occurs between commit and JSONL append.
    log = base/'execution_log.jsonl'
    if log.exists() and log.stat().st_size > 10*1024**2:
        os.replace(log, base/f'execution_log.{time.time_ns()}.jsonl')
    with log.open('a') as stream:
        stream.write(json.dumps({'event_id': cursor.lastrowid, 'timestamp': stamp, 'kind': kind, **payload})+'\n')
        stream.flush()
        os.fsync(stream.fileno())


def accept_after_resume(db,base):
    settings=dict(db.execute('SELECT key,value FROM settings'))
    if settings.get('execution_mode')!='commissioning' or settings.get('checkpoint_training_resume_verified')!='true':return
    if settings.get('workflow_hold') or time.time()<float(settings.get('auto_acceptance_next_attempt','0')):return
    attempts=int(settings.get('auto_acceptance_attempt_count','0'))
    if attempts>=3:
        with db:db.execute("INSERT OR REPLACE INTO settings VALUES('workflow_hold','Acceptance interrupted three times; inspect before retry')")
        return
    # Acceptance has no external job-submission mutation and is idempotent. A
    # process crash may retry it after backoff, but never indefinitely.
    with db:
        db.execute("INSERT OR REPLACE INTO settings VALUES('auto_acceptance_attempt_count',?)",(str(attempts+1),))
        db.execute("INSERT OR REPLACE INTO settings VALUES('auto_acceptance_next_attempt',?)",(str(time.time()+60*2**attempts),))
    process=subprocess.run([sys.executable,str(base/'code/accept_unattended.py'),'--base',str(base),'--activate'],
                           capture_output=True,text=True,timeout=600)
    if process.returncode:
        with db:db.execute("INSERT OR REPLACE INTO settings VALUES('workflow_hold','Unattended acceptance failed; inspect acceptance log')")
        atomic_text(base/'evidence/acceptance_failure.log',clean(process.stdout+process.stderr))
    event(db,base,'unattended_acceptance',{'passed':process.returncode==0})


def probe_auth(db, base, force=False):
    prior = db.execute("SELECT * FROM probes WHERE name='kaggle_auth'").fetchone()
    credential=base/'secrets/kaggle.env'
    credential_stamp=str(credential.stat().st_mtime_ns) if credential.exists() else 'missing'
    saved=db.execute("SELECT value FROM settings WHERE key='auth_credential_mtime'").fetchone()
    if not saved or saved[0]!=credential_stamp:force=True
    if prior and not force:
        permanent_prior=any(x in (prior['detail'] or '').lower() for x in ['401','403','invalid token','unauthorized','revoked'])
        if time.time()<prior['next_attempt'] or (prior['state']=='paused' and permanent_prior):return
    env = os.environ.copy()
    secret = base/'secrets/kaggle.env'
    if secret.exists():
        for line in secret.read_text().splitlines():
            if line and not line.startswith('#'):
                key, value = line.split('=', 1)
                env[key] = value.strip()
                os.environ[key] = value.strip()  # Redaction uses the same normalized value.
    command = [str(Path(sys.executable).with_name('kaggle')), 'kernels', 'status',
               HISTORICAL_NOTEBOOK]
    try:
        p = subprocess.run(command, capture_output=True, text=True, env=env, timeout=60)
        detail = clean((p.stdout+p.stderr)[-3000:])
        ok = p.returncode == 0
    except Exception as exc:
        detail, ok = clean(str(exc)), False
    failures = 0 if ok else (prior['failures'] if prior else 0)+1
    permanent = not ok and any(x in detail.lower() for x in ['401', '403', 'invalid token', 'unauthorized', 'revoked'])
    state = 'verified' if ok else 'paused' if permanent or failures >= 5 else 'retry_wait'
    delay = 6*3600 if ok else min(3600, 60*2**(failures-1))
    if state=='paused' and not permanent:delay=3600  # Quiet recovery checks after bounded transient retries.
    with db:
        db.execute("INSERT OR REPLACE INTO settings VALUES('auth_credential_mtime',?)",(credential_stamp,))
        db.execute('INSERT OR REPLACE INTO probes VALUES(?,?,?,?,?,?)',
                   ('kaggle_auth', state, failures, time.time()+delay, now(), detail))
    event(db, base, 'authentication_probe', {'state': state, 'failures': failures, 'detail': detail})


def report(db, base):
    disk = shutil.disk_usage(base)
    available_kib = None
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            available_kib = int(line.split()[1])
    auth = db.execute("SELECT * FROM probes WHERE name='kaggle_auth'").fetchone()
    quota_path = base/'quota_status.json'
    quota = json.loads(quota_path.read_text()) if quota_path.exists() else {'remaining_hours': None, 'reset_at_utc': None}
    settings = dict(db.execute('SELECT key,value FROM settings'))
    runtime_path=base/'active_runtime.json'
    runtime=json.loads(runtime_path.read_text()) if runtime_path.exists() else {}
    measured=runtime.get('runtime_progress') or {}
    runtime_text=(f"{measured.get('optimizer_updates_this_process')} optimizer updates in this process; "
                  f"{(measured.get('global_examples_per_second') or 0):.2f} examples/s; "
                  f"{(measured.get('seconds_per_update') or 0):.2f} s/update") if measured else 'not yet observed'
    mode = settings.get('execution_mode', 'preflight_only')
    blockers = []
    if settings.get('checkpoint_training_resume_verified') != 'true':
        blockers.append('Actual frozen training continuation from an externally verified epoch checkpoint is not yet verified.')
    if mode != 'full_study':
        blockers.append('Full-study queue activation is gated on commissioning and complete downstream orchestration.')
    data_path=Path('/mnt/cfpb-research')
    data_disk=shutil.disk_usage(data_path) if os.path.ismount(data_path) else None
    archive_proof_path=base/'evidence/archive_roundtrip.json'
    archive_proof=json.loads(archive_proof_path.read_text()) if archive_proof_path.exists() else {}
    transport_path=base/'transport_probe_run.json'
    transport=json.loads(transport_path.read_text()) if transport_path.exists() else {}
    if data_disk is None:
        blockers.append('Dedicated research volume is not mounted; no root-disk checkpoint fallback permitted.')
    elif data_disk.free<5*1024**3:
        blockers.append('Research-volume free space is below its mandatory reserve; no further upload permitted.')
    if archive_proof.get('passed') is not True:
        blockers.append('Bounded Oracle archive upload and restore not verified.')
    if transport.get('state')!='verified':
        blockers.append('Kaggle-to-VPS restricted checkpoint transport test has not passed.')
    if not quota.get('automated_balance_endpoint_verified') or time.time()-quota.get('observed_at_unix',0)>600:
        blockers.append('No fresh authoritative account-wide Kaggle GPU quota response.')
    if not auth or auth['state'] != 'verified':
        blockers.append('Kaggle authentication unverified or paused; inspect authentication probe.')
    rows = [dict(r) for r in db.execute('SELECT * FROM jobs ORDER BY priority')]
    completed = sum(r['state'] == 'complete_verified' for r in rows)
    active = next((r for r in rows if r['state'] in ('submitting','submitted','running','collecting')), None)
    latest = next(({'run_id': r['run_id'], 'generation': r['latest_verified_checkpoint']}
                   for r in reversed(rows) if r['latest_verified_checkpoint']), None)
    paused = [r['run_id'] for r in rows if r['state'] == 'paused']
    if paused:
        blockers.append('Affected experiments paused for investigation: '+', '.join(paused))
    if settings.get('workflow_hold'):blockers.append('Workflow hold: '+settings['workflow_hold'])
    analysis_path=base/'analysis_status.json'
    analysis=json.loads(analysis_path.read_text()) if analysis_path.exists() else {}
    if analysis.get('state')=='paused':blockers.append('CPU analysis paused: '+analysis.get('error','inspect analysis_status.json'))
    gpu_active=None
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='gpu_jobs'").fetchone():
        found=db.execute("SELECT record FROM gpu_jobs WHERE state IN ('submitting','submitted','running','collecting') LIMIT 1").fetchone()
        if found:gpu_active=json.loads(found[0])
    bundle=Path('/mnt/cfpb-research/final_research_bundle') if base==Path('/home/ubuntu/cfpb-laya-runner') else base/'final_research_bundle'
    bundle_complete=(bundle/'COMPLETE.json').is_file()
    acceptance_path=base/'evidence/unattended_acceptance.json'
    acceptance=json.loads(acceptance_path.read_text()) if acceptance_path.exists() else {}
    predictions={}
    for p in Path('/mnt/cfpb-research/predictions').glob('*/manifest.json'):
        record=json.loads(p.read_text());predictions[record['run_id']]=record
    status = {
        'updated_at_utc': now(), 'deployment_stage': mode,
        'workflow_state': 'complete' if bundle_complete else 'running' if gpu_active else 'paused' if blockers else 'waiting',
        'safe_to_shut_down_for_unattended_research': bool(acceptance.get('all_required_checks_passed') and mode=='full_study' and not blockers),
        'completed': completed, 'total': len(rows),
        'current_active_experiment': gpu_active['run_id'] if gpu_active else None,
        'next_experiment': next((r['run_id'] for r in rows if r['state'] != 'complete_verified'), None),
        'latest_successful_checkpoint': latest, 'quota': quota, 'disk_free_bytes': disk.free,
        'active_runtime':runtime,
        'CPU_analysis':analysis,
        'research_volume_free_bytes':data_disk.free if data_disk else None,
        'research_volume_path':str(data_path),'archive_cap_bytes':18*1024**3,
        'archive_roundtrip_verified':archive_proof.get('passed') is True,
        'kaggle_checkpoint_transport_state':transport.get('state','not_submitted'),
        'memory_available_bytes': available_kib*1024 if available_kib else None,
        'remaining_training_hours_planning_only': [51, 105],
        'blockers': blockers, 'final_result_bundle': str(bundle),
        'final_bundle_complete': bundle_complete,
    }
    headline = '**COMPLETE — final research bundle verified.**' if bundle_complete else '**GPU COMMISSIONING — shutdown checks remain incomplete.**' if mode=='commissioning' else '**RUNNING — persistent frozen research queue.**' if gpu_active else '**WAITING — inspect blockers below.**'
    lines = ['# CFPB–Laya research status', '', headline, '',
             f"Last successful status update (UTC): {status['updated_at_utc']}",
             f'Current active experiment: {status["current_active_experiment"] or "none"}',
             f'Next experiment: {status["next_experiment"]}', f'Completed runs / total: {completed} / {len(rows)}',
             f'Execution mode: {mode}',
             f'Active Kaggle version: {gpu_active["kernel_ref"]+"/"+str(gpu_active["version"]) if gpu_active else "none"}',
             f'Latest successful neural checkpoint: {latest or "none verified"}',
             f'Latest measured runtime: {runtime_text}',
             f'Remaining Kaggle quota: {quota.get("remaining_hours")} hours; observed at {quota.get("observed_at_utc", quota.get("observed_at_unix", "unknown"))}.',
             f'Quota reset: {quota.get("reset_at_utc") or "unknown; automatic replenishment not configured"}',
             'Estimated remaining training work: 51–105 two-T4 wall hours (planning estimate; not a measured total).',
             f'Available VPS disk: {disk.free/1e9:.2f} GB; available RAM: {(available_kib or 0)/1024:.0f} MiB.',
             f'Dedicated checkpoint volume: {data_path}; free bytes: {status["research_volume_free_bytes"]}.',
             f'Oracle archive: capped at 18 GiB; verified round trip: {status["archive_roundtrip_verified"]}.',
             f'Kaggle checkpoint transport commissioning: {status["kaggle_checkpoint_transport_state"]}.',
             f'CPU analysis: {analysis.get("state", "waiting for complete domain inference")}; '+
                 ', '.join(t['task_id']+': '+t['state'] for t in analysis.get('tasks',[]) if t['state']!='complete_verified'),
             f'Final result bundle location: {bundle} ({"complete" if bundle_complete else "incomplete"}).',
             '', 'Blockers:', *['- '+b for b in blockers], '',
             'The systemd controller persists independently of Windows/Codex. Current mode: '+mode+'.',
             'The completed TF-IDF pilot is preserved separately and has not been rerun.', '']
    atomic_text(base/'research_status.md', '\n'.join(lines))
    atomic_json(base/'controller_status.json', status)
    atomic_json(base/'progress_manifest.json', {
        'protocol_id': 'cfpb-neural-v1', 'bundle_status': 'incomplete_'+mode,
        'updated_at_utc': status['updated_at_utc'], 'runs': rows,
        'deferred': ['neural_training', 'neural_inference', 'calibration', 'statistics', 'figures', 'technical_results'],
        'scientific_results_invented': False})
    files = []
    for root in [base/'code', base/'evidence', base/'final_research_bundle']:
        for path in sorted(root.rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts:
                files.append({'path': str(path.relative_to(base)), 'bytes': path.stat().st_size,
                              'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    atomic_json(base/'artifact_manifest.json', {
        'updated_at_utc': now(), 'status': 'incomplete_'+mode, 'files': files,
        'verified_neural_checkpoints': [dict(run_id=r['run_id'],generation=r['latest_verified_checkpoint'])
                                      for r in rows if r['latest_verified_checkpoint']], 'verified_neural_predictions': predictions,
        'selected_checkpoint_references':json.loads((base/'selected_runs.json').read_text()) if (base/'selected_runs.json').exists() else {},
        'final_bundle':str(bundle),'final_bundle_complete':bundle_complete,
        'historical_local_inventory': 'evidence/research_inventory.json',
        'pilot_release': 'https://github.com/XDR-SAM/Typed-decision-reliability-Research-Study/releases/tag/pilot-2026-10-02',
        'note': 'Inventory references to Windows files are not claims those files were copied to the VPS.'})
    return status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--check-auth', action='store_true')
    args = parser.parse_args()
    base = args.base.resolve()
    base.mkdir(parents=True, exist_ok=True)
    (base/'final_research_bundle').mkdir(exist_ok=True)
    lock = (base/'controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    db = open_database(base)
    integrity = db.execute('PRAGMA quick_check').fetchone()[0]
    if integrity != 'ok':
        raise RuntimeError('SQLite integrity failure; no GPU submission permitted')
    stop = threading.Event()
    activity={'component':'starting'}
    def heartbeat():
        while not stop.is_set():
            atomic_json(base/'controller_heartbeat.json',{'pid':os.getpid(),'updated_at_utc':now(),
                        'updated_at_unix':time.time(),'component':activity['component']})
            stop.wait(30)
    threading.Thread(target=heartbeat,daemon=True).start()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    mode=db.execute("SELECT value FROM settings WHERE key='execution_mode'").fetchone()
    event(db, base, 'controller_started', {'pid': os.getpid(), 'queue_count': 21, 'stage': mode[0] if mode else 'preflight_only'})
    while True:
        for component,operation in [
            ('authentication',lambda:probe_auth(db,base,args.check_auth)),
            ('quota',lambda:refresh_quota(base)),
            ('API_probe',lambda:monitor_api_probe(base)),
            ('transport_probe',lambda:monitor_transport_probe(base)),
            ('GPU_manager',lambda:tick_gpu(base)),
            ('unattended_acceptance',lambda:accept_after_resume(db,base)),
            ('live_logs',lambda:collect_live_logs(base)),
        ]:
            activity['component']=component
            try:operation()
            except Exception as exc:
                reason=clean(component+': '+type(exc).__name__+': '+str(exc)[:250])
                with db:db.execute("INSERT OR REPLACE INTO settings VALUES('workflow_hold',?)",(reason,))
                event(db,base,'component_paused',{'component':component,'reason':reason})
        args.check_auth = False
        activity['component']='status_report'
        status = report(db, base)
        activity['component']='waiting'
        if args.once:
            print(json.dumps(status, indent=2))
            break
        if stop.wait(60):
            break
    event(db, base, 'controller_stopped', {'pid': os.getpid()})
    db.close()


if __name__ == '__main__':
    main()
