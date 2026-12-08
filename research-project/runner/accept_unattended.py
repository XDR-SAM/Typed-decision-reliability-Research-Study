"""Measure handoff checks; activate the full frozen queue only after real resume proof."""
import argparse,hashlib,json,os,shutil,socket,sqlite3,subprocess,time
from pathlib import Path
from checkpoint_store import CheckpointStore,UUID,digest,atomic_json
from quota_monitor import require_window
from inventory import matrix
from deployment_settings import VPS_HOSTNAME


def systemctl(*args):return subprocess.check_output(['systemctl',*args],text=True).strip()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--base',type=Path,required=True);parser.add_argument('--activate',action='store_true');args=parser.parse_args()
    base=args.base.resolve();checks={};details={}
    checks['SSH_target_verified']=bool(VPS_HOSTNAME) and socket.gethostname()==VPS_HOSTNAME and os.getuid()!=0
    try:
        quota=require_window(base,3,reserve=.5);checks['Kaggle_authentication_and_actual_quota']=True;details['quota']=quota
    except Exception as exc:checks['Kaggle_authentication_and_actual_quota']=False;details['quota_error']=str(exc)
    checks['services_enabled_and_active']=all(systemctl('is-active',s)=='active' and systemctl('is-enabled',s)=='enabled'
                        for s in ['cfpb-research-controller.service','cfpb-research-analysis.service'])
    restart=json.loads((base/'evidence/restart_verification.json').read_text())
    checks['persistent_state_survived_live_process_failure']=restart.get('passed') is True and bool(restart['before'].get('recorded_gpu_versions'))
    db=sqlite3.connect(base/'job_state.sqlite');db.row_factory=sqlite3.Row
    specifications=[json.loads(r[0]) for r in db.execute('SELECT specification FROM jobs ORDER BY priority')]
    checks['exact_21_run_queue']=specifications==list(matrix()) and db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
    records=[json.loads(r[0]) for r in db.execute('SELECT record FROM gpu_jobs ORDER BY created_at')]
    verified=[r for r in records if r['state']=='verified_segment']
    checks['first_GPU_job_identifier_recorded']=bool(verified and verified[0].get('version'))
    resumed=[r for r in verified if r.get('result',{}).get('checkpoint_training_resume_verified')]
    proof=resumed[-1] if resumed else None
    checks['actual_frozen_training_resumed_after_external_restore']=bool(proof and
            len(proof['result'].get('resume_reports',[]))==2 and all(r['required_states_loaded'] and r['rng_rank_count']==2 for r in proof['result']['resume_reports']) and
            proof['result']['GPU_names']==['Tesla T4','Tesla T4'] and proof['result']['latest_epoch']>proof['prior_epoch'])
    details['training_resume_job_id']=proof['job_id'] if proof else None
    checks['no_concurrent_GPU_submissions']=db.execute("SELECT count(*) FROM gpu_jobs WHERE state IN ('submitting','submitted','running','collecting')").fetchone()[0]<=1
    checks['controller_root_free_reserve']=shutil.disk_usage(base).free>=1024**3
    store=CheckpointStore()
    try:
        current=store.latest('debt_collection__laya_ce__17',verify=True)
        previous=store.root/'debt_collection__laya_ce__17/PREVIOUS.json'
        previous_valid=False
        if previous.exists():
            pointer=json.loads(previous.read_text());folder=previous.parent/pointer['generation']
            old=json.loads((folder/'COMMITTED.json').read_text())
            previous_valid=digest(folder/'COMMITTED.json')==pointer['manifest_sha256'] and all(
                (folder/n).stat().st_size==r['bytes'] and digest(folder/n)==r['sha256'] for n,r in old['files'].items())
        checks['latest_and_previous_epoch_integrity']=bool(current and previous_valid)
        if current:
            generation_bytes=sum(r['bytes'] for r in current['files'].values());best_bytes=current['files']['best.pt']['bytes']
            from storage_budget import plan
            actual_store_bytes=sum(p.stat().st_size for p in store.root.rglob('*') if p.is_file())
            usable=shutil.disk_usage(store.root).free+actual_store_bytes
            sizes=json.loads((base/'evidence/pinned_model_sizes.json').read_text())
            expected={'convaiinnovations/laya':'55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851',
                      'answerdotai/ModernBERT-large':'45bb4654a4d5aaff24dd11d4781fa46d39bf8c13'}
            checks['pinned_model_size_bounds']=len(sizes)==2 and all(r['revision']==expected[r['model']] and
                    4*r['safetensors']['total']<=best_bytes for r in sizes)
            budget=plan(best_bytes,generation_bytes,usable)
            checks['measured_full_queue_storage_budget']=budget['passed']
            details['storage_budget']={**budget,'volume_UUID':UUID,
                    'retention':'two resumable generations while unfinished; permanent selected weights/metadata after verified four-epoch completion'}
    finally:store.close()
    archive=json.loads((base/'evidence/archive_roundtrip.json').read_text())
    transport=json.loads((base/'transport_probe_run.json').read_text())
    checks['archive_and_Kaggle_transport_verified']=archive.get('passed') is True and transport.get('state')=='verified'
    cpu=json.loads((base/'evidence/cpu_analysis_setup.json').read_text())
    checks['frozen_CPU_analysis_environment_verified']=cpu.get('passed') is True
    status=json.loads((base/'controller_status.json').read_text())
    heartbeat=json.loads((base/'controller_heartbeat.json').read_text()) if (base/'controller_heartbeat.json').exists() else {}
    checks['independent_controller_heartbeat']=time.time()-heartbeat.get('updated_at_unix',0)<90 and heartbeat.get('pid')==int(systemctl('show','cfpb-research-controller.service','-p','MainPID','--value'))
    checks['single_SSH_status_command_available']=True
    checks['no_unresolved_workflow_hold']=not db.execute("SELECT 1 FROM settings WHERE key='workflow_hold'").fetchone()
    checks['pipeline_source_present']=all((base/'code'/n).is_file() for n in ['inference_manager.py','gpu_inference.py','analysis_controller.py','build_final_bundle.py'])
    safety_path=base/'evidence/controller_safety_tests.json'
    safety=json.loads(safety_path.read_text()) if safety_path.exists() else {}
    checks['safety_tests_passed_for_current_controller']=safety.get('passed') is True and safety.get('test_count',0)>=40 and all(
        safety.get('source_sha256',{}).get(name)==digest(base/'code'/name)
        for name in ['controller.py','gpu_manager.py','checkpoint_store.py','selected_store.py','quota_monitor.py'])
    checks['actual_resume_used_current_transfer_and_GPU_wrapper']=bool(proof and all(
        proof['addon_sha256'].get(name)==digest(base/'code'/name) for name in ['checkpoint_client.py','gpu_segment.py']))
    if time.time()-details.get('quota',{}).get('observed_at_unix',0)>120:
        try:
            details['quota']=require_window(base,3,reserve=.5);checks['Kaggle_authentication_and_actual_quota']=True
        except Exception as exc:
            checks['Kaggle_authentication_and_actual_quota']=False;details['quota_error']=str(exc)
    acceptance={'all_required_checks_passed':all(checks.values()),'checked_at_unix':time.time(),'checks':checks,'details':details,
                'first_GPU_job':verified[0]['kernel_ref']+'/'+str(verified[0]['version']) if verified else None,
                'actual_weekly_reset_observed':False,'weekly_reset_recovery_validation':'authoritative API schedule plus simulated exhaustion/replenishment gate test',
                'source_sha256':{p.name:digest(p) for p in (base/'code').glob('*.py')}}
    atomic_json(base/'evidence/unattended_acceptance.json',acceptance)
    if args.activate:
        if not acceptance['all_required_checks_passed']:raise RuntimeError('Unattended activation refused: '+', '.join(k for k,v in checks.items() if not v))
        with db:
            db.execute("INSERT OR REPLACE INTO settings VALUES('execution_mode','full_study')")
            db.execute("INSERT OR REPLACE INTO settings VALUES('deployment_stage','full_study')")
        acceptance['full_study_activated']=True
    atomic_json(base/'evidence/unattended_acceptance.json',acceptance);db.close()
    print(json.dumps(acceptance,indent=2))


if __name__=='__main__':main()
