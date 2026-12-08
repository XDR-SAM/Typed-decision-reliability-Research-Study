"""Kaggle-only bootstrap and one recoverable segment of the unchanged four-epoch study."""
import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

from checkpoint_client import CheckpointClient

COMMIT='9139ad83eddec206c0acc734c91a3e5d10c06993'
DATA_SHA='dec38eaaf9b409600e491d37ae4fdd9c5ac018aecc2da03b640eabe1afe5cad8'


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()


def main(job,known_hosts,addons):
    started=time.time()
    window_hours=float(job.get('window_hours',3.0))
    if not 3<=window_hours<=6:raise RuntimeError('Unsupported operational execution window')
    output=Path('/kaggle/working');output.mkdir(exist_ok=True)
    temp=Path('/kaggle/temp/cfpb_controller');temp.mkdir(parents=True,exist_ok=True)
    result={'run_id':job['run_id'],'job_id':job['job_id'],'protocol_id':'cfpb-neural-v1',
            'research_complete':False,'checkpoint_training_resume_verified':False,'started_at_unix':started}
    stage='hardware'
    try:
        names=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).splitlines()
        if names!=['Tesla T4','Tesla T4']:raise RuntimeError('Exactly two Tesla T4 GPUs required before setup/training')
        result['GPU_names']=names
        result['GPU_memory']=subprocess.check_output(['nvidia-smi','--query-gpu=memory.total','--format=csv,noheader'],text=True).splitlines()
        result['GPU_driver_versions']=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).splitlines()
        if shutil.disk_usage('/kaggle/temp').free<25*1024**3:raise RuntimeError('Insufficient Kaggle temporary disk for exact full checkpoints')
        stage='restricted_credentials'
        files=[p for p in Path('/kaggle/input').rglob('transfer_key.b64') if 'cfpb-checkpoint-access-v1' in p.parts]
        if len(files)!=1:raise RuntimeError('Expected one approved private credential dataset')
        key=temp/'transfer_key';key.write_bytes(base64.b64decode(files[0].read_bytes()));key.chmod(0o600)
        hosts=temp/'known_hosts';hosts.write_text(known_hosts)
        client=CheckpointClient(key,hosts)
        inference=job.get('kind')=='inference'
        selected_catalog=client.request({'operation':'domain_catalog','domain':job['domain'],'run_id':job['run_id']})['catalog'] if inference else None
        previous=None if inference else client.latest(job['run_id'])
        prior_epoch=previous['epoch'] if previous else -1
        result['restored_from_epoch']=prior_epoch
        stage='frozen_repository'
        repo=temp/'repository'
        def run(args,cwd=None,env=None):
            print('EXEC', ' '.join(map(str,args)),flush=True)
            subprocess.run(args,cwd=cwd,env=env,check=True)
        run(['git','clone','--filter=blob:none','https://github.com/XDR-SAM/Typed-decision-reliability-Research-Study.git',str(repo)])
        run(['git','checkout','--detach',COMMIT],repo)
        project=repo/'research-project'
        archive=temp/'neural-preparation-data.zip'
        urllib.request.urlretrieve('https://github.com/XDR-SAM/Typed-decision-reliability-Research-Study/releases/download/neural-protocol-2026-10-03/neural-preparation-data.zip',archive)
        if digest(archive)!=DATA_SHA:raise RuntimeError('Frozen data archive checksum mismatch')
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                if not (repo/member.filename).resolve().is_relative_to(repo.resolve()):raise RuntimeError('Unsafe archive member')
            z.extractall(repo)
        operational=temp/'operational';operational.mkdir()
        for name,source in addons.items():
            if name not in ['checkpoint_client.py','gpu_segment.py','gpu_inference.py']:raise RuntimeError('Unexpected operational module')
            (operational/name).write_text(source)
        result['operational_source_sha256']={name:hashlib.sha256(source.encode()).hexdigest() for name,source in addons.items()}
        stage='frozen_environment'
        if shutil.which('uv') is None:run([sys.executable,'-m','pip','install','uv==0.13.9'])
        uv=shutil.which('uv')
        run([uv,'python','install','3.11.16'])
        env_path=temp/'environment'
        run([uv,'venv','--seed','--python','3.11.16',str(env_path)])
        py=str(env_path/'bin/python')
        environment=os.environ.copy()
        environment.update(PIP_NO_CACHE_DIR='1',PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',
            HF_HOME=str(temp/'hf_cache'),PYTHONPATH=str(operational)+os.pathsep+str(project),
            CFPB_TRANSFER_KEY=str(key),CFPB_TRANSFER_HOSTS=str(hosts),
            CFPB_JOB_DEADLINE_UNIX=str(started+window_hours*3600-300),
            CFPB_SEGMENT_EPOCH_LIMIT=str(job['segment_epoch_limit']))
        run([py,'-m','pip','install','torch==2.5.1','--index-url','https://download.pytorch.org/whl/cu121'],env=environment)
        if previous or inference:
            requirements=temp/'resumed_environment.txt'
        if previous:
            identity=previous['resume_identity']
            expected=identity['experiment']
            for field in ['domain','model','seed','micro_batch']:
                if expected[field]!=job[field]:raise RuntimeError('Resume identity does not match fixed queued experiment')
            client.request({'operation':'get','run_id':job['run_id'],'generation':previous['generation'],
                            'name':'environment_freeze.txt'},destination=requirements)
            run([py,'-m','pip','install','-r',str(requirements)],project,environment)
        elif inference:
            client.request({'operation':'selected_get','run_id':job['run_id'],'name':'environment_freeze.txt'},destination=requirements)
            run([py,'-m','pip','install','-r',str(requirements)],project,environment)
        elif job.get('initial_environment_lock'):
            requirements=temp/'study_environment_lock.txt';requirements.write_text(job['initial_environment_lock'])
            run([py,'-m','pip','install','-r',str(requirements)],project,environment)
        run([py,'-m','pip','install','-r','requirements-neural.txt'],project,environment)
        run([py,'-c','from src.neural.environment import check_environment; from src.neural.protocol import verify_freeze; check_environment(); verify_freeze(); print("FROZEN_ENVIRONMENT_AND_DATA_VERIFIED")'],project,environment)
        folder=project/'outputs/neural'/job['domain']/job['model_key']/f"seed_{job['seed']}"
        folder.mkdir(parents=True,exist_ok=True)
        if inference:
            stage='domain_complete_inference'
            for run_id,selected in selected_catalog.items():
                domain,key_name,seed=run_id.split('__')
                destination=project/'outputs/neural'/domain/key_name/f'seed_{seed}';destination.mkdir(parents=True,exist_ok=True)
                for name in ['completion.json','initialization.json']:
                    client.request({'operation':'selected_get','run_id':run_id,'name':name},destination=destination/name)
            client.request({'operation':'selected_get','run_id':job['run_id'],'name':'best.pt'},destination=folder/'best.pt')
            job_path=temp/'inference_job.json';job_path.write_text(json.dumps({**job,'deadline_unix':started+3*3600-300}))
            run([py,'-m','gpu_inference','--job',str(job_path)],project,environment)
            result.update(json.loads((output/'inference_result.json').read_text()),segment_complete=True,stage='inference_segment_complete')
            return
        stage='verified_checkpoint_restore'
        if previous:client.restore(job['run_id'],folder,previous['resume_identity'])
        stage='training_segment'
        args=[py,'-m','torch.distributed.run','--standalone','--nproc_per_node=2','-m','gpu_segment',
              '--domain',job['domain'],'--model',job['model'],'--seed',str(job['seed']),
              '--micro-batch',str(job['micro_batch']),'--execute-training']
        if previous:args.append('--resume')
        with (output/'training.log').open('w') as log:
            process=subprocess.Popen(args,cwd=project,env=environment,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in process.stdout:print(line,end='',flush=True);log.write(line);log.flush()
            code=process.wait()
        result['training_exit_code']=code
        if code:raise RuntimeError('Training segment failed; inspect logs and external committed checkpoint before retry')
        stage='external_checkpoint_verification'
        latest=client.latest(job['run_id'])
        if not latest or (latest['epoch']<=prior_epoch and not latest['epoch']==prior_epoch==3):raise RuntimeError('No newly verified epoch completed')
        result.update(latest_epoch=latest['epoch'],generation=latest['generation'],
                      external_checkpoint_verified=True,checkpoint_manifest=latest,
                      research_complete=latest['epoch']==3)
        if latest['epoch']==3:
            stage='four_epoch_completion_validation'
            completion=json.loads((folder/'completion.json').read_text())
            check_file=temp/'selected_checkpoint_check.json'
            run([py,'-c',
                 'import torch,json; from pathlib import Path; from src.neural.protocol import historical_selection; '
                 f'p=Path({str(folder)!r}); h=json.loads((p/"selection_history.json").read_text()); '
                 'b=torch.load(p/"best.pt",map_location="cpu",weights_only=False); '
                 'assert [r["epoch"] for r in h]==[0,1,2,3]; assert b["epoch"]==historical_selection(h)["epoch"]; '
                 f'Path({str(check_file)!r}).write_text(json.dumps({{"best_checkpoint_epoch":b["epoch"]}}))'],project,environment)
            result.update(completion=completion,**json.loads(check_file.read_text()))
        reports=[]
        if previous:
            for rank in range(2):
                report=json.loads((folder/f'resume_load_rank_{rank}.json').read_text())
                if not report['required_states_loaded'] or report['loaded_epoch']!=prior_epoch or report['checkpoint_sha256']!=previous['files']['latest.pt']['sha256']:
                    raise RuntimeError('Checkpoint restoration proof differs from committed prior epoch')
                reports.append(report)
            result.update(checkpoint_training_resume_verified=latest['epoch']>prior_epoch,resume_reports=reports)
        receipt=folder/'external_checkpoint_receipt.json'
        if receipt.exists():shutil.copy2(receipt,output/'external_checkpoint_receipt.json')
        progress=folder/'runtime_progress.json'
        if progress.exists():shutil.copy2(progress,output/'runtime_progress.json')
        result.update(segment_complete=True,stage='recoverable_segment_complete')
    except Exception as exc:
        result.update(segment_complete=False,stage=stage,error_type=type(exc).__name__,
                      error='Operational/scientific gate failed; inspect sanitized training log before retry')
        raise
    finally:
        result['finished_at_unix']=time.time();result['elapsed_wall_hours']=(time.time()-started)/3600
        (output/'segment_result.json').write_text(json.dumps(result,indent=2)+'\n')
        print('CFPB_SEGMENT_STATUS',json.dumps({k:v for k,v in result.items() if k not in ['checkpoint_manifest','resume_reports']}),flush=True)
