"""Independent CPU-only execution of frozen posthoc/compare and final reporting."""
import fcntl,json,os,shutil,sqlite3,subprocess,sys,time
from pathlib import Path
from inventory import matrix
from checkpoint_store import atomic_json,digest
from selected_store import domain_catalog
from prediction_store import manifest,PERIODS

BASE=Path('/home/ubuntu/cfpb-laya-runner')
PROJECT=Path('/mnt/cfpb-research/analysis/repository/research-project')
PY=Path('/home/ubuntu/cfpb-laya-runner/analysis-runtime/bin/python')


def execute(task,command,db):
    row=db.execute('SELECT state,attempts FROM analysis_tasks WHERE task_id=?',(task,)).fetchone()
    if row and row[0] in ['complete_verified','paused']:return
    attempts=(row[1] if row else 0)+1
    if attempts>2:
        with db:db.execute("UPDATE analysis_tasks SET state='paused',detail='Repeated interrupted CPU task requires investigation' WHERE task_id=?",(task,))
        return
    available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    if available<1800*1024**2:
        with db:db.execute('INSERT OR REPLACE INTO analysis_tasks VALUES(?,?,?,?,?)',(task,'waiting_for_memory',attempts-1,time.time(),'Need at least 1800 MiB available; no CPU task started'))
        return
    with db:db.execute('INSERT OR REPLACE INTO analysis_tasks VALUES(?,?,?,?,?)',(task,'running',attempts,time.time(),' '.join(map(str,command))))
    log=BASE/'evidence/analysis';log.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env.update(PYTHONPATH=str(PROJECT)+os.pathsep+str(BASE/'code'),
            OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg',PYTHONUNBUFFERED='1')
    with (log/(task+'.log')).open('a') as stream:
        try:code=subprocess.run(list(map(str,command)),cwd=PROJECT,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=48*3600).returncode
        except subprocess.TimeoutExpired:code=-124
    with db:db.execute('UPDATE analysis_tasks SET state=?,updated_at=?,detail=? WHERE task_id=?',
                      ('complete_verified' if code==0 else 'paused',time.time(),f'exit_code={code}; inspect CPU task log',task))


def tick(db):
    if not PY.is_file() or not (PROJECT/'research/protocol_freeze.json').is_file():return
    state=sqlite3.connect(BASE/'job_state.sqlite');state.row_factory=sqlite3.Row
    try:
        if not state.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='inference_runs'").fetchone():return
        rows=list(state.execute("SELECT jobs.* FROM jobs JOIN inference_runs USING(run_id) WHERE inference_runs.state='complete_verified' ORDER BY priority"))
        for row in rows:
            spec=json.loads(row['specification']);run=spec['run_id']
            task='posthoc_'+run
            done=db.execute('SELECT state FROM analysis_tasks WHERE task_id=?',(task,)).fetchone()
            if done and done[0] in ['complete_verified','paused']:continue
            domain_catalog(spec['domain']);raw=manifest(run)
            if set(raw['files'])!={f'raw_{p}.csv.gz' for p in PERIODS}:raise RuntimeError('Missing required raw period')
            folder=PROJECT/'outputs/neural'/spec['domain']/spec['model_key']/f"seed_{spec['seed']}";folder.mkdir(parents=True,exist_ok=True)
            for name,record in raw['files'].items():
                dest=folder/name
                if not dest.exists():dest.symlink_to(record['path'])
                if digest(dest)!=record['sha256']:raise RuntimeError('CPU prediction link hash mismatch')
            prior=db.execute('SELECT state FROM analysis_tasks WHERE task_id=?',(task,)).fetchone()
            if not prior or prior[0] not in ['complete_verified','paused']:
                post=folder/'posthoc'
                if (post/'complete.json').exists():
                    # A crash after atomic task output but before DB update is
                    # reconciled using all required output files, not rerun.
                    required=['metrics.csv','per_class.csv','selective.csv','risk_coverage.csv','reliability.csv',
                              'maintenance_fits.csv','frozen_gate.json','frozen_temperature.json','december_verification.json','class_conditional_gate.json']
                    complete=json.loads((post/'complete.json').read_text())
                    if complete.get('complete') and not complete.get('weights_modified') and all((post/n).is_file() for n in required):
                        with db:db.execute('INSERT OR REPLACE INTO analysis_tasks VALUES(?,?,?,?,?)',(task,'complete_verified',1,time.time(),'Reconciled completed frozen posthoc outputs'))
                        continue
                    raise RuntimeError('Incomplete or inconsistent CPU completion record')
                if post.exists():post.rename(folder/('posthoc_interrupted_'+str(time.time_ns())))
            execute(task,[PY,'-m','src.neural.posthoc','--domain',spec['domain'],'--model-key',spec['model_key'],'--seed',spec['seed']],db)
        for domain in ['debt_collection','credit_card']:
            specs=[r for r in matrix() if r['domain']==domain]
            if not all(db.execute("SELECT 1 FROM analysis_tasks WHERE task_id=? AND state='complete_verified'",('posthoc_'+r['run_id'],)).fetchone() for r in specs):continue
            task='compare_'+domain;output=PROJECT/'outputs/neural'/domain/'paired_contrasts.json'
            if output.exists() and not db.execute("SELECT 1 FROM analysis_tasks WHERE task_id=? AND state='complete_verified'",(task,)).fetchone():
                value=json.loads(output.read_text())
                if value.get('domain')==domain and value.get('training_seeds')==[17,43,101] and value.get('equal_quarter_weighting'):
                    with db:db.execute('INSERT OR REPLACE INTO analysis_tasks VALUES(?,?,?,?,?)',(task,'complete_verified',1,time.time(),'Reconciled paired comparisons'))
                else:raise RuntimeError('Paired comparison record failed reconciliation')
            execute(task,[PY,'-m','src.neural.compare','--domain',domain],db)
        if all(db.execute("SELECT 1 FROM analysis_tasks WHERE task_id=? AND state='complete_verified'",('compare_'+d,)).fetchone() for d in ['debt_collection','credit_card']):
            execute('final_bundle',[PY,BASE/'code/build_final_bundle.py','--project',PROJECT,'--base',BASE],db)
    finally:state.close()


def main():
    lock=(BASE/'analysis.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    db=sqlite3.connect(BASE/'analysis_state.sqlite',timeout=30)
    db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=FULL')
    db.execute('CREATE TABLE IF NOT EXISTS analysis_tasks(task_id TEXT PRIMARY KEY,state TEXT NOT NULL,attempts INTEGER NOT NULL,updated_at REAL NOT NULL,detail TEXT)');db.commit()
    while True:
        try:
            tick(db)
            atomic_json(BASE/'analysis_status.json',{'updated_at_unix':time.time(),'tasks':[dict(zip(['task_id','state','attempts','updated_at','detail'],r)) for r in db.execute('SELECT * FROM analysis_tasks')],
                        'mode':'frozen_CPU_postprocessing_only'})
        except Exception as exc:
            atomic_json(BASE/'analysis_status.json',{'updated_at_unix':time.time(),'state':'paused','error_type':type(exc).__name__,'error':str(exc)[:300]})
            # Permanent scientific/storage validation problems pause this workflow.
            # Repair requires an explicit operator restart; no infinite retries.
            return
        time.sleep(300)


if __name__=='__main__':main()
