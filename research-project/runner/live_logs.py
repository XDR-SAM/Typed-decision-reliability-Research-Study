"""Bounded snapshots of official Kaggle SSE logs; independent of a browser."""
import json,os,sqlite3,subprocess,time
from pathlib import Path
from api_roundtrip import write_json
from kaggle_probe import clean


def collect(base,force=False):
    db=sqlite3.connect(base/'job_state.sqlite')
    try:
        row=db.execute("SELECT job_id,version,record FROM gpu_jobs WHERE state IN ('submitted','running','collecting') LIMIT 1").fetchone()
    finally:db.close()
    if not row or not row[1]:return
    path=base/'live_log_state.json';prior=json.loads(path.read_text()) if path.exists() else {}
    if not force and prior.get('job_id')==row[0] and time.time()<prior.get('next_attempt_at',0):return
    env=os.environ.copy()
    for line in (base/'secrets/kaggle.env').read_text().splitlines():
        if line and not line.startswith('#'):
            name,value=line.split('=',1);env[name]=value.strip();os.environ[name]=value.strip()
    ref=json.loads(row[2])['kernel_ref']+'/'+str(row[1])
    command=[str(base/'runtime/bin/kaggle'),'kernels','logs',ref,'--follow']
    try:
        process=subprocess.run(command,capture_output=True,text=True,env=env,timeout=8)
        text=process.stdout+process.stderr
    except subprocess.TimeoutExpired as exc:
        def decode(value):return value.decode(errors='replace') if isinstance(value,bytes) else value or ''
        text=decode(exc.stdout)+decode(exc.stderr)
    text=clean(text)
    folder=base/'evidence/gpu_jobs'/row[0];folder.mkdir(parents=True,exist_ok=True)
    if text:(folder/'live.log').write_text(text[-8*1024**2:])
    progress=None
    for line in text.splitlines():
        if line.startswith('TRAIN_PROGRESS '):
            try:progress=json.loads(line.removeprefix('TRAIN_PROGRESS '))
            except ValueError:pass
    state={'job_id':row[0],'kernel_ref':ref,'checked_at_unix':time.time(),
           'next_attempt_at':time.time()+300,'log_bytes_received':len(text),'runtime_progress':progress}
    write_json(path,state)
    if progress or prior.get('job_id')!=row[0]:write_json(base/'active_runtime.json',state)
    return state
