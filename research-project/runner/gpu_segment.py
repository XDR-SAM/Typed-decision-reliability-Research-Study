"""Operational epoch backup wrapper. Frozen scientific source remains unchanged."""
import hashlib
import json
import os
import platform
import runpy
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

from checkpoint_client import CheckpointClient


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()


def main():
    from src.utils import ROOT
    from src.neural.protocol import verify_freeze,load_config
    from src.neural.environment import check_environment
    check_environment();verify_freeze()
    if torch.cuda.device_count()!=2 or any(torch.cuda.get_device_name(i)!='Tesla T4' for i in range(2)):
        raise RuntimeError('Exactly two Tesla T4 GPUs required; training refused')
    args=sys.argv[1:]
    def value(name):return args[args.index(name)+1]
    domain,model,seed=value('--domain'),value('--model'),int(value('--seed'))
    micro=int(value('--micro-batch'))
    key=load_config(model)['model_key'];run=f'{domain}__{key}__{seed}'
    out=ROOT/'outputs/neural'/domain/key/f'seed_{seed}'
    out.mkdir(parents=True,exist_ok=True)
    rank=int(os.environ['RANK'])
    client=CheckpointClient(os.environ['CFPB_TRANSFER_KEY'],os.environ['CFPB_TRANSFER_HOSTS'])
    import builtins,queue,threading
    original_print=builtins.print
    heartbeat_queue=queue.Queue(maxsize=1)
    def heartbeat_worker():
        while True:
            progress=heartbeat_queue.get()
            try:client.request({'operation':'heartbeat','run_id':run,'progress':progress})
            except Exception:pass  # Mandatory synchronous epoch backups remain authoritative.
    if rank==0:threading.Thread(target=heartbeat_worker,daemon=True).start()
    def measured_print(*values,**kw):
        original_print(*values,**kw)
        if rank==0 and len(values)>=2 and values[0]=='TRAIN_PROGRESS':
            try:heartbeat_queue.put_nowait(json.loads(values[1]))
            except (ValueError,queue.Full):pass
    builtins.print=measured_print
    original_save=torch.save;original_load=torch.load;original_barrier=dist.barrier
    stop_file=out/'operational_segment_stop.json'
    epochs_this_process=0
    segment_started=time.time();last_epoch_boundary=segment_started;epoch_durations=[]
    expected_previous=json.loads((out/'resume_identity.json').read_text()) if '--resume' in args else None
    base_experiment={'protocol_id':'cfpb-neural-v1','domain':domain,'model':model,'model_key':key,'seed':seed,
                     'micro_batch':micro,'effective_batch':64,'world_size':2,'epochs':4,
                     'protocol_freeze_sha256':sha(ROOT/'research/protocol_freeze.json')}
    restore_report={'resumed':False,'rank':rank,'required_states_loaded':False}
    restore_payload=None
    applied=set()

    def checked_load(path,*a,**kw):
        nonlocal restore_payload
        result=original_load(path,*a,**kw)
        if isinstance(path,(str,os.PathLike)) and Path(path).name=='latest.pt':
            required={'model','optimizer','scheduler','scaler','epoch','history','rng_by_rank'}
            if not required.issubset(result) or len(result['rng_by_rank'])!=2:
                raise RuntimeError('Incomplete resume checkpoint; do not restart the experiment')
            if expected_previous is not None:
                current={'experiment':base_experiment,
                         'initial_encoder_sha256':json.loads((out/'initialization.json').read_text())['encoder_sha256'],
                         'environment_freeze_sha256':sha(out/'environment_freeze.txt'),'python':platform.python_version()}
                if current!=expected_previous:raise RuntimeError('Resume environment identity changed before any optimizer update')
            restore_payload=result
            restore_report.update(resumed=True,loaded_epoch=result['epoch'],first_epoch=result['epoch']+1,
                                  required_states_loaded=False,checkpoint_sha256=sha(path),
                                  states=sorted(required),rng_rank_count=2)
            (out/f'resume_load_rank_{rank}.json').write_text(json.dumps(restore_report,indent=2)+'\n')
        return result

    def trace_state(owner,name,key):
        original=getattr(owner,name)
        def traced(*a,**kw):
            result=original(*a,**kw)
            if restore_payload is not None:
                expected=(restore_payload['rng_by_rank'][rank][key[4:]] if key.startswith('rng:') else restore_payload[key])
                # Methods receive self before their payload; free functions do not.
                if any(arg is expected for arg in a):applied.add(key)
                required={'model','optimizer','scheduler','scaler','rng:python','rng:numpy','rng:torch','rng:cuda'}
                if required.issubset(applied):
                    restore_report.update(required_states_loaded=True,applied_states=sorted(applied))
                    (out/f'resume_load_rank_{rank}.json').write_text(json.dumps(restore_report,indent=2)+'\n')
            return result
        setattr(owner,name,traced)
    import random,numpy as np
    trace_state(torch.nn.Module,'load_state_dict','model')
    trace_state(torch.optim.Optimizer,'load_state_dict','optimizer')
    trace_state(torch.optim.lr_scheduler.LRScheduler,'load_state_dict','scheduler')
    trace_state(torch.optim.lr_scheduler.LambdaLR,'load_state_dict','scheduler')
    trace_state(torch.amp.GradScaler,'load_state_dict','scaler')
    for owner,name,key in [(random,'setstate','python'),(np.random,'set_state','numpy'),
                           (torch,'set_rng_state','torch'),(torch.cuda,'set_rng_state','cuda')]:
        trace_state(owner,name,'rng:'+key)
    from torch.utils.data import DistributedSampler
    original_set_epoch=DistributedSampler.set_epoch
    def checked_epoch(sampler,epoch):
        if expected_previous is not None:
            required={'model','optimizer','scheduler','scaler','rng:python','rng:numpy','rng:torch','rng:cuda'}
            if not required.issubset(applied):raise RuntimeError('Frozen resume did not apply every required state before training')
            restore_report.update(required_states_loaded=True,applied_states=sorted(applied))
            (out/f'resume_load_rank_{rank}.json').write_text(json.dumps(restore_report,indent=2)+'\n')
        return original_set_epoch(sampler,epoch)
    DistributedSampler.set_epoch=checked_epoch

    def backed_up_save(obj,path,*a,**kw):
        nonlocal epochs_this_process,last_epoch_boundary
        if not isinstance(path,(str,os.PathLike)):
            return original_save(obj,path,*a,**kw)
        target=Path(path)
        if target.name not in ['latest.pt','best.pt']:
            return original_save(obj,path,*a,**kw)
        temporary=target.with_name(target.name+'.atomic')
        original_save(obj,temporary,*a,**kw)
        with temporary.open('rb') as f:os.fsync(f.fileno())
        os.replace(temporary,target)
        if target.name!='latest.pt':return
        required={'model','optimizer','scheduler','scaler','epoch','history','rng_by_rank'}
        if not required.issubset(obj) or len(obj['rng_by_rank'])!=2:raise RuntimeError('Incomplete epoch state; backup refused')
        epoch=obj['epoch']
        initialization=json.loads((out/'initialization.json').read_text())
        identity={'experiment':base_experiment,'initial_encoder_sha256':initialization['encoder_sha256'],
                  'environment_freeze_sha256':sha(out/'environment_freeze.txt'),'python':platform.python_version()}
        if expected_previous is not None and identity!=expected_previous:
            raise RuntimeError('Resume environment or frozen experiment identity changed; workflow paused')
        (out/'resume_identity.json').write_text(json.dumps(identity,sort_keys=True,indent=2)+'\n')
        generation=f'epoch_{epoch}_{sha(target)[:16]}'
        # Synchronous: the other rank remains at the frozen trainer's barrier.
        # The next epoch cannot start before this external commit is verified.
        manifest=client.upload_generation(run,generation,out,identity,epoch)
        epochs_this_process+=1
        epoch_durations.append(time.time()-last_epoch_boundary);last_epoch_boundary=time.time()
        receipt={'run_id':run,'epoch':epoch,'generation':generation,'external_verified':True,
                 'latest_sha256':manifest['files']['latest.pt']['sha256'],
                 'best_sha256':manifest['files']['best.pt']['sha256'],'resumed_from':restore_report,
                 'acknowledged_at_unix':time.time()}
        (out/'external_checkpoint_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print('EXTERNAL_EPOCH_CHECKPOINT_VERIFIED',json.dumps(receipt),flush=True)
        limit=int(os.environ.get('CFPB_SEGMENT_EPOCH_LIMIT','1'))
        another_epoch_safe=False
        if epochs_this_process<limit:
            try:
                control=client.request({'operation':'control','run_id':run})
                required=max(epoch_durations)*1.5+300
                another_epoch_safe=(time.time()+required<float(os.environ['CFPB_JOB_DEADLINE_UNIX'])
                                    and control['quota_fresh'] and control['remaining_hours']>=required/3600+.5)
            except Exception:pass  # Stop at the verified checkpoint if control is unavailable.
        if epoch<3 and not another_epoch_safe:
            with stop_file.open('w') as f:
                json.dump(receipt,f);f.flush();os.fsync(f.fileno())

    def checkpoint_barrier(*a,**kw):
        result=original_barrier(*a,**kw)
        if stop_file.exists():
            # Both ranks leave only after the same successful epoch-end barrier.
            dist.destroy_process_group()
            raise SystemExit(0)
        return result

    torch.save=backed_up_save;torch.load=checked_load;dist.barrier=checkpoint_barrier
    from src.neural import models
    original_build=models.build_adapter
    def checked_build(cfg,n_classes):
        net=original_build(cfg,n_classes)
        expected=('6d2fd6ecff2dd78141930bdb126f36f2a77e882ada6d7aab61f31bde5812426d'
                  if cfg['model_key']=='modernbert' else
                  '7ac385179d24b87045da78b8d6590cc408ecd9439ebb19f143292b1e97466cb0')
        if models.encoder_digest(net.encoder)!=expected:
            raise RuntimeError('Encoder initialization differs from verified frozen smoke record')
        return net
    models.build_adapter=checked_build
    sys.argv=['src.neural.execute_gpu']+args
    runpy.run_module('src.neural.execute_gpu',run_name='__main__')


if __name__=='__main__':main()
