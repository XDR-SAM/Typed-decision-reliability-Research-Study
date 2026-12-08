"""Domain-gated GPU inference queue, sharing the controller's one-job lock."""
import hashlib,json,re,time,uuid
from pathlib import Path
from api_roundtrip import cli
from quota_monitor import require_window
from selected_store import domain_catalog
from prediction_store import manifest,PERIODS


def state_table(db):
    db.execute("CREATE TABLE IF NOT EXISTS inference_runs(run_id TEXT PRIMARY KEY,state TEXT NOT NULL,updated_at REAL NOT NULL)")
    db.execute("INSERT OR IGNORE INTO inference_runs SELECT run_id,'waiting',0 FROM jobs")
    db.commit()


def pause(db,record,reason):
    from gpu_manager import save_record
    record['failure']=reason
    def mutation(connection):
        connection.execute("UPDATE inference_runs SET state='paused',updated_at=? WHERE run_id=?",(time.time(),record['run_id']))
        connection.execute("INSERT OR REPLACE INTO settings VALUES('workflow_hold',?)",(reason,))
    save_record(db,record,'inference_paused',mutate=mutation)


def submit(base,db):
    from gpu_manager import notebook,REF,save_record
    state_table(db)
    row=db.execute("SELECT jobs.* FROM jobs JOIN inference_runs USING(run_id) WHERE jobs.state='complete_verified' AND inference_runs.state='waiting' ORDER BY priority LIMIT 1").fetchone()
    if row is None:return
    prior=db.execute('SELECT record FROM gpu_jobs WHERE run_id=? ORDER BY created_at DESC LIMIT 1',(row['run_id'],)).fetchone()
    if prior and time.time()<json.loads(prior[0]).get('next_attempt_at',0):return
    domain_catalog(json.loads(row['specification'])['domain'],base)
    try:quota=require_window(base,3.0,reserve=.5)
    except RuntimeError:return
    job=json.loads(row['specification']);job.update(kind='inference',job_id=uuid.uuid4().hex,segment_epoch_limit=1)
    folder,source_sha,addons=notebook(base,job)
    record={'job_id':job['job_id'],'run_id':job['run_id'],'job':job,'version':None,'state':'submitting',
            'kernel_ref':REF,'source_sha256':source_sha,'submitted_at':time.time(),'deadline_at':time.time()+11400,
            'quota_before_submission':quota,'addon_sha256':{n:hashlib.sha256(s.encode()).hexdigest() for n,s in addons.items()}}
    record['prior_prediction_count']=len(manifest(job['run_id'])['files'])
    db.execute('BEGIN IMMEDIATE')
    try:
        if db.execute("SELECT 1 FROM gpu_jobs WHERE state IN ('submitting','submitted','running','collecting')").fetchone():db.rollback();return
        db.execute('INSERT INTO gpu_jobs VALUES(?,?,?,?,?,?,?)',(job['job_id'],job['run_id'],'submitting',None,time.time(),time.time(),json.dumps(record)))
        db.execute("UPDATE inference_runs SET state='running',updated_at=? WHERE run_id=?",(time.time(),job['run_id']))
        db.commit()
    except Exception:db.rollback();raise
    code,output=cli(base,'kernels','push','-p',str(folder),'--timeout','10800','--accelerator','NvidiaTeslaT4')
    version=re.search(r'Kernel version (\d+) successfully pushed',output)
    record.update(submit_exit_code=code,submit_output=output,version=int(version[1]) if version else None)
    if code or not version:pause(db,record,'Uncertain inference submission; reconcile remote version before retry')
    else:save_record(db,record,'submitted')


def monitor(base,db,row):
    from gpu_manager import REF,save_record
    state_table(db);record=json.loads(row['record'])
    if row['state']=='submitting':pause(db,record,'Controller interrupted during inference submission; reconcile remote version');return
    if time.time()<record.get('next_status_at',0):return
    code,output=cli(base,'kernels','status',REF+'/'+str(record['version']))
    record.update(last_status_at=time.time(),status_output=output)
    if code:
        failures=record.get('status_failures',0)+1;record['status_failures']=failures
        record['next_status_at']=time.time()+min(1800,30*2**(failures-1))
        if failures>=5:pause(db,record,'Inference liveness unverified after five status failures')
        else:save_record(db,record,row['state'])
        return
    record['status_failures']=0
    complete='COMPLETE' in output.upper();terminal=any(t in output.upper() for t in ['ERROR','FAILED','CANCEL_ACKNOWLEDGED'])
    if not complete and not terminal:
        if time.time()>record['deadline_at']:
            with db:db.execute("INSERT OR REPLACE INTO settings VALUES('workflow_hold','inference_liveness_uncertain')")
        save_record(db,record,'running');return
    target=base/'evidence/gpu_jobs'/record['job_id'];target.mkdir(parents=True,exist_ok=True)
    code,output=cli(base,'kernels','output',REF+'/'+str(record['version']),'-p',str(target),'--file-pattern','^(segment_result|inference_result)[.]json$')
    if terminal and not complete:
        text=''
        for path in target.glob('*.log'):
            try:text+='\n'.join(e.get('data','') for e in json.loads(path.read_text()))
            except ValueError:text+=path.read_text()
        from interruption_policy import classify
        from quota_monitor import refresh
        quota=refresh(base,force=True);probe=json.loads((base/'quota_probe_state.json').read_text())
        stage=None
        if (target/'segment_result.json').exists():stage=json.loads((target/'segment_result.json').read_text()).get('stage')
        infrastructure,evidence=classify(record,text,remaining_hours=quota.get('remaining_hours'),
                    quota_fresh=not probe.get('failures') and time.time()-quota.get('observed_at_unix',0)<120,stage=stage)
        record.update(interruption_evidence=evidence,quota_after_failure=quota)
        unchanged=0
        for old in db.execute('SELECT record FROM gpu_jobs WHERE run_id=? ORDER BY created_at DESC',(record['run_id'],)):
            attempt=json.loads(old[0])
            if attempt.get('prior_prediction_count')!=record.get('prior_prediction_count'):break
            unchanged+=1
        if infrastructure and unchanged<=3:
            record.update(failure='Inference resource interruption; committed periods retained',next_attempt_at=time.time()+300*2**(unchanged-1))
            def recover(connection):
                connection.execute("UPDATE inference_runs SET state='waiting',updated_at=? WHERE run_id=?",(time.time(),record['run_id']))
                connection.execute("DELETE FROM settings WHERE key='workflow_hold' AND value='inference_liveness_uncertain'")
            save_record(db,record,'interrupted_inference_recoverable',mutate=recover)
            return
    try:
        result=json.loads((target/'segment_result.json').read_text())
        if code or not result['segment_complete'] or result['job_id']!=record['job_id'] or result['run_id']!=record['run_id']:
            raise RuntimeError('Inference completion record unverified')
        if result['operational_source_sha256']!=record['addon_sha256']:raise RuntimeError('Inference operational code mismatch')
        external=manifest(record['run_id'])
        if external!=result['prediction_manifest']:raise RuntimeError('Prediction manifest differs from verified external files')
        selected=domain_catalog(record['job']['domain'],base)[record['run_id']]
        if result['selected_weights_sha256']!=selected['sha256']:raise RuntimeError('Inference used different selected weights')
        record['result']=result
        full=set(external['files'])=={f'raw_{p}.csv.gz' for p in PERIODS}
        if not full and len(external['files'])<=record['prior_prediction_count']:
            raise RuntimeError('Inference made no durable period progress; investigate before another GPU job')
        def verified(connection):
            connection.execute("UPDATE inference_runs SET state=?,updated_at=? WHERE run_id=?",('complete_verified' if full else 'waiting',time.time(),record['run_id']))
            connection.execute("DELETE FROM settings WHERE key='workflow_hold' AND value='inference_liveness_uncertain'")
        save_record(db,record,'verified_inference_segment',mutate=verified)
        # Drop only this runner's verified download cache between jobs. Permanent
        # archive/local selected weights remain untouched.
        cache=Path('/mnt/cfpb-research/staging/selected_downloads')/(selected['sha256']+'.pt')
        if cache.exists() and not cache.is_symlink():cache.unlink()
    except Exception as exc:
        pause(db,record,type(exc).__name__+': '+str(exc)[:250])
