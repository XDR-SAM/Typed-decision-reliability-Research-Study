"""Transactional GPU training queue; full-study activation requires commissioning."""
import hashlib,json,os,re,sqlite3,time,uuid,shutil
from pathlib import Path
from api_roundtrip import cli
from checkpoint_store import CheckpointStore
from quota_monitor import require_window
from deployment_settings import ACCESS_DATASET, WORKER_REF

REF=WORKER_REF


def database(base):
    db=sqlite3.connect(base/'job_state.sqlite',timeout=30);db.row_factory=sqlite3.Row
    db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=FULL')
    db.execute('CREATE TABLE IF NOT EXISTS gpu_jobs (job_id TEXT PRIMARY KEY,run_id TEXT NOT NULL,state TEXT NOT NULL,'
               'version INTEGER,created_at REAL NOT NULL,updated_at REAL NOT NULL,record TEXT NOT NULL)')
    db.execute("CREATE UNIQUE INDEX IF NOT EXISTS one_active_kaggle_version ON gpu_jobs((1)) WHERE state IN ('submitting','submitted','running','collecting')")
    db.commit();return db


def notebook(base,job):
    client=(base/'code/checkpoint_client.py').read_text()
    addons={'checkpoint_client.py':client,'gpu_segment.py':(base/'code/gpu_segment.py').read_text()}
    if job.get('kind')=='inference':addons['gpu_inference.py']=(base/'code/gpu_inference.py').read_text()
    worker=(base/'code/kaggle_gpu_worker.py').read_text()
    hosts=(base/'secrets/transfer_known_hosts').read_text()
    source=('from pathlib import Path\nimport sys\n'
            "runtime=Path('/kaggle/temp/cfpb_entry');runtime.mkdir(parents=True,exist_ok=True)\n"
            "(runtime/'checkpoint_client.py').write_text("+repr(client)+')\n'
            'sys.path.insert(0,str(runtime))\n'
            'namespace={"__name__":"kaggle_gpu_worker"}\nexec('+repr(worker)+',namespace)\n'
            "namespace['main']("+repr(job)+','+repr(hosts)+','+repr(addons)+')\n')
    compile(source,'gpu_worker.ipynb','exec')
    folder=base/'submissions'/job['job_id'];folder.mkdir(parents=True,exist_ok=False)
    nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},
        'cells':[{'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':source}]}
    (folder/'worker.ipynb').write_text(json.dumps(nb))
    metadata={'id':REF,'title':'CFPB neural v1 unattended worker','code_file':'worker.ipynb','language':'python',
              'kernel_type':'notebook','is_private':True,'enable_gpu':True,'enable_internet':True,
              'dataset_sources':[ACCESS_DATASET],'competition_sources':[],
              'kernel_sources':[],'model_sources':[]}
    (folder/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2))
    return folder,hashlib.sha256(source.encode()).hexdigest(),addons


def save_record(db,record,state,mutate=None):
    previous=record.get('state')
    record['state']=state
    with db:
        db.execute('UPDATE gpu_jobs SET state=?,version=?,updated_at=?,record=? WHERE job_id=?',
                   (state,record.get('version'),time.time(),json.dumps(record),record['job_id']))
        if mutate:mutate(db)
    if previous!=state:
        stamp=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
        payload={'job_id':record['job_id'],'run_id':record['run_id'],'state':state,'version':record.get('version')}
        with db:
            cursor=db.execute('INSERT INTO events(timestamp,kind,payload) VALUES(?,?,?)',(stamp,'gpu_job_transition',json.dumps(payload)))
        base=Path(db.execute('PRAGMA database_list').fetchone()[2]).parent
        with (base/'execution_log.jsonl').open('a') as stream:
            stream.write(json.dumps({'event_id':cursor.lastrowid,'timestamp':stamp,'kind':'gpu_job_transition',**payload})+'\n')
            stream.flush();os.fsync(stream.fileno())


def pause_job(db,record,state,reason):
    record['failure']=reason
    def mutation(connection):
        connection.execute("UPDATE jobs SET state='paused' WHERE run_id=?",(record['run_id'],))
        connection.execute("INSERT OR REPLACE INTO settings VALUES('workflow_hold',?)",(reason,))
    save_record(db,record,state,mutate=mutation)


def submit(base,db):
    if shutil.disk_usage(base).free<1024**3:
        with db:db.execute("INSERT OR REPLACE INTO settings VALUES('workflow_hold','Controller root filesystem below 1 GiB reserve; no new GPU job')")
        return
    if json.loads((base/'transport_probe_run.json').read_text())['state']!='verified':return
    if db.execute("SELECT 1 FROM gpu_jobs WHERE state IN ('submitting','submitted','running','collecting')").fetchone():return
    mode_row=db.execute("SELECT value FROM settings WHERE key='execution_mode'").fetchone()
    if not mode_row or mode_row[0] not in ['commissioning','full_study']:return
    if db.execute("SELECT 1 FROM settings WHERE key='workflow_hold'").fetchone():return
    if mode_row[0]=='full_study':
        gate=db.execute("SELECT value FROM settings WHERE key='checkpoint_training_resume_verified'").fetchone()
        if not gate or gate[0]!='true':return
        row=db.execute("SELECT * FROM jobs WHERE state IN ('blocked','resumable','quota_wait') ORDER BY priority LIMIT 1").fetchone()
    else:row=db.execute('SELECT * FROM jobs WHERE priority=0').fetchone()
    if row is None:
        from inference_manager import submit as submit_inference
        submit_inference(base,db)
        return
    if row['state'] not in ['blocked','resumable','quota_wait']:return
    from selected_store import catalog,verify_selected
    selected=catalog(base)
    if row['run_id'] in selected:
        from selected_store import finalize
        finalize(base,row['run_id'],{})
        with db:db.execute("UPDATE jobs SET state='complete_verified' WHERE run_id=?",(row['run_id'],))
        return
    store=CheckpointStore()
    try:
        previous=store.latest(row['run_id'],verify=False)
        store.prune_superseded(row['run_id'],verify_payload=False)
        store.discard_abandoned_uploads(row['run_id'])
        generation_bytes=sum(r['bytes'] for r in previous['files'].values()) if previous else 8*1024**3
        if shutil.disk_usage(store.root).free<generation_bytes+5*1024**3:
            with db:db.execute("UPDATE jobs SET state='paused' WHERE run_id=?",(row['run_id'],))
            raise RuntimeError('Data volume cannot stage another full checkpoint while retaining previous generations')
    finally:store.close()
    if previous and previous['epoch']==3:
        prior=db.execute("SELECT record FROM gpu_jobs WHERE run_id=? AND state='verified_segment' ORDER BY created_at DESC LIMIT 1",(row['run_id'],)).fetchone()
        if prior and json.loads(prior[0]).get('result',{}).get('research_complete'):
            from selected_store import finalize
            finalize(base,row['run_id'],json.loads(prior[0])['result'])
            with db:db.execute("UPDATE jobs SET state='complete_verified' WHERE run_id=?",(row['run_id'],))
            return
    # First two real epochs establish external backup and actual training resumption.
    if mode_row[0]=='commissioning' and previous and previous['epoch']>=1:return
    latest_attempt=db.execute('SELECT record FROM gpu_jobs WHERE run_id=? ORDER BY created_at DESC LIMIT 1',(row['run_id'],)).fetchone()
    if latest_attempt and time.time()<json.loads(latest_attempt[0]).get('next_attempt_at',0):return
    try:quota=require_window(base,3.0,reserve=0.5)
    except RuntimeError:
        with db:db.execute("UPDATE jobs SET state='quota_wait' WHERE run_id=?",(row['run_id'],))
        return
    window=3.0 if mode_row[0]=='commissioning' else min(6.0,quota['remaining_hours']-.5)
    job=json.loads(row['specification']);job.update(job_id=uuid.uuid4().hex,segment_epoch_limit=1 if mode_row[0]=='commissioning' else 4,window_hours=window)
    environment_lock=base/'evidence/gpu_environment_lock.txt'
    if environment_lock.exists():job['initial_environment_lock']=environment_lock.read_text()
    folder,source_sha,addons=notebook(base,job)
    record={'job_id':job['job_id'],'run_id':job['run_id'],'job':job,'state':'submitting','version':None,
            'kernel_ref':REF,'source_sha256':source_sha,'quota_before_submission':quota,
            'prior_epoch':previous['epoch'] if previous else -1,'submitted_at':time.time(),
            'deadline_at':time.time()+window*3600+600,
            'addon_sha256':{n:hashlib.sha256(s.encode()).hexdigest() for n,s in addons.items()}}
    db.execute('BEGIN IMMEDIATE')
    try:
        if db.execute("SELECT 1 FROM jobs WHERE state IN ('submitting','submitted','running','collecting')").fetchone():
            db.rollback();return
        db.execute("UPDATE jobs SET state='submitting',attempts=attempts+1,updated_at=? WHERE run_id=?",(str(time.time()),job['run_id']))
        db.execute('INSERT INTO gpu_jobs VALUES(?,?,?,?,?,?,?)',(job['job_id'],job['run_id'],'submitting',None,time.time(),time.time(),json.dumps(record)))
        db.commit()
    except Exception:db.rollback();raise
    # Persisted intent precedes the only network mutation. Uncertain outcomes pause rather than duplicating a GPU job.
    code,output=cli(base,'kernels','push','-p',str(folder),'--timeout',str(int(window*3600)),'--accelerator','NvidiaTeslaT4')
    version=re.search(r'Kernel version (\d+) successfully pushed',output)
    record.update(submit_exit_code=code,submit_output=output,version=int(version[1]) if version else None)
    state='submitted' if code==0 and version else 'submission_uncertain_paused'
    def submitted(connection):
        connection.execute('UPDATE jobs SET state=?,kernel_ref=?,version=? WHERE run_id=?',
                      ('submitted' if state=='submitted' else 'paused',REF,record['version'],job['run_id']))
        if state!='submitted':
            connection.execute("INSERT OR REPLACE INTO settings VALUES('workflow_hold','Uncertain GPU submission; reconcile remote version before any new launch')")
    save_record(db,record,state,mutate=submitted)


def monitor(base,db,row):
    record=json.loads(row['record'])
    if record['job'].get('kind')=='inference':
        from inference_manager import monitor as monitor_inference
        monitor_inference(base,db,row)
        return
    if time.time()<record.get('next_status_at',0):return
    if row['state']=='submitting':
        pause_job(db,record,'submission_uncertain_paused','Controller interrupted during GPU submission; reconcile remote liveness')
        return
    ref=REF+'/'+str(record['version'])
    code,output=cli(base,'kernels','status',ref)
    record.update(last_status_at=time.time(),status_output=output)
    if code:
        record['status_failures']=record.get('status_failures',0)+1
        if record['status_failures']>=5:
            pause_job(db,record,'monitoring_paused','GPU liveness unverified after bounded status failures')
        else:
            record['next_status_at']=time.time()+min(1800,30*2**(record['status_failures']-1))
            save_record(db,record,row['state'])
        return
    record['status_failures']=0
    if 'COMPLETE' not in output.upper():
        terminal=any(x in output.upper() for x in ['ERROR','CANCEL_ACKNOWLEDGED','FAILED'])
        if terminal:
            terminal_failure(base,db,record)
        elif time.time()>record['deadline_at']:
            # Unknown remote liveness must block all further launches. Continue
            # status inspection until Kaggle itself confirms a terminal state.
            record['failure']='Remote deadline exceeded; no replacement job while liveness is uncertain'
            record['next_status_at']=time.time()+300
            save_record(db,record,'running')
            with db:db.execute("INSERT OR REPLACE INTO settings VALUES('workflow_hold','remote_liveness_uncertain')")
        else:
            save_record(db,record,'running')
            with db:db.execute("UPDATE jobs SET state='running' WHERE run_id=?",(row['run_id'],))
        return
    target=base/'evidence/gpu_jobs'/record['job_id'];target.mkdir(parents=True,exist_ok=True)
    code,output=cli(base,'kernels','output',ref,'-p',str(target),'--file-pattern',
                    '^(segment_result|runtime_progress|external_checkpoint_receipt)[.]json$')
    record.update(download_exit_code=code,download_output=output)
    try:
        if code:raise RuntimeError('GPU output download failed')
        result=json.loads((target/'segment_result.json').read_text())
        if result['job_id']!=record['job_id'] or result['run_id']!=record['run_id']:
            raise RuntimeError('GPU output belongs to a different submission')
        if not result['segment_complete'] or result['operational_source_sha256']!=record['addon_sha256']:
            raise RuntimeError('GPU segment did not pass its operational/source checks')
        store=CheckpointStore()
        try:manifest=store.latest(record['run_id'],verify=True)
        finally:store.close()
        if manifest!=result['checkpoint_manifest'] or (manifest['epoch']<=record['prior_epoch'] and not (manifest['epoch']==record['prior_epoch']==3 and result['research_complete'])):
            raise RuntimeError('GPU output does not match independently verified external checkpoint')
        environment=Path('/mnt/cfpb-research/store')/record['run_id']/manifest['generation']/'environment_freeze.txt'
        lock_path=base/'evidence/gpu_environment_lock.txt'
        if lock_path.exists():
            if hashlib.sha256(lock_path.read_bytes()).hexdigest()!=manifest['files']['environment_freeze.txt']['sha256']:
                raise RuntimeError('Captured training environment differs across frozen experiments')
        else:
            with lock_path.open('x') as f:f.write(environment.read_text());f.flush();os.fsync(f.fileno())
        record['result']=result
        def mark_verified(connection):
            connection.execute("DELETE FROM settings WHERE key='workflow_hold' AND value='remote_liveness_uncertain'")
            connection.execute("UPDATE jobs SET state='resumable',latest_verified_checkpoint=?,updated_at=? WHERE run_id=?",
                       (manifest['generation'],str(time.time()),record['run_id']))
            if result['checkpoint_training_resume_verified']:
                connection.execute("INSERT OR REPLACE INTO settings VALUES('checkpoint_training_resume_verified','true')")
        save_record(db,record,'verified_segment',mutate=mark_verified)
        if result['research_complete']:
            from selected_store import finalize
            selected=finalize(base,record['run_id'],result)
            record['permanent_artifact']=selected
            save_record(db,record,'verified_segment')
            with db:db.execute("UPDATE jobs SET state='complete_verified' WHERE run_id=?",(record['run_id'],))
    except Exception as exc:
        record['validation_error_type']=type(exc).__name__
        record['validation_error']=str(exc)[:250]
        pause_job(db,record,'validation_paused','GPU output validation: '+str(exc)[:250])


def tick(base):
    db=database(base)
    try:
        active=db.execute("SELECT * FROM gpu_jobs WHERE state IN ('submitting','submitted','running','collecting') ORDER BY created_at LIMIT 1").fetchone()
        try:
            if active:monitor(base,db,active)
            else:submit(base,db)
        except Exception as exc:
            # Disk/identity/corruption errors pause the workflow; they must not
            # make systemd retry a bad submission indefinitely.
            with db:db.execute("INSERT OR REPLACE INTO settings VALUES('workflow_hold',?)",
                               (type(exc).__name__+': '+str(exc)[:300],))
    finally:db.close()


def terminal_failure(base,db,record):
    target=base/'evidence/gpu_jobs'/record['job_id'];target.mkdir(parents=True,exist_ok=True)
    code,output=cli(base,'kernels','output',REF+'/'+str(record['version']),'-p',str(target),
                    '--file-pattern','^(segment_result|runtime_progress|external_checkpoint_receipt)[.]json$')
    record.update(failure_download_exit=code,failure_download_output=output)
    text=''
    for path in target.glob('*.log'):
        try:text+='\n'.join(x.get('data','') for x in json.loads(path.read_text()))
        except (ValueError,TypeError):text+=path.read_text()
    from quota_monitor import refresh
    from interruption_policy import classify
    quota=refresh(base,force=True);quota_probe=json.loads((base/'quota_probe_state.json').read_text())
    stage=None
    if (target/'segment_result.json').exists():stage=json.loads((target/'segment_result.json').read_text()).get('stage')
    infrastructure,evidence=classify(record,text,remaining_hours=quota.get('remaining_hours'),
             quota_fresh=not quota_probe.get('failures') and time.time()-quota.get('observed_at_unix',0)<120,stage=stage)
    record.update(interruption_evidence=evidence,quota_after_failure=quota)
    store=CheckpointStore()
    try:latest=store.latest(record['run_id'],verify=True)
    finally:store.close()
    unchanged=0
    for r in db.execute('SELECT record FROM gpu_jobs WHERE run_id=? ORDER BY created_at DESC',(record['run_id'],)):
        attempt=json.loads(r[0])
        if attempt.get('prior_epoch')!=record['prior_epoch']:break
        unchanged+=1
    if infrastructure and unchanged<=3:
        record.update(failure='Infrastructure interruption; latest verified epoch retained' if latest else 'Infrastructure interruption before first epoch; retry the same frozen initialization',
                      next_attempt_at=time.time()+min(3600,300*2**(unchanged-1)),recoverable_generation=latest['generation'] if latest else None)
        def recover(connection):
            connection.execute("UPDATE jobs SET state='quota_wait',latest_verified_checkpoint=? WHERE run_id=?",(latest['generation'] if latest else None,record['run_id']))
            connection.execute("DELETE FROM settings WHERE key='workflow_hold' AND value='remote_liveness_uncertain'")
        save_record(db,record,'interrupted_recoverable',mutate=recover)
    else:
        pause_job(db,record,'failed_paused','Terminal GPU error requires diagnosis; no automatic scientific restart')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--enable-commissioning',action='store_true');args=parser.parse_args()
    base=args.base.resolve()
    if args.enable_commissioning:
        db=database(base)
        with db:db.execute("INSERT OR REPLACE INTO settings VALUES('execution_mode','commissioning')")
        db.close()
    tick(base)
