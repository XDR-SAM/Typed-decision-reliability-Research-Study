"""Restricted SSH forced command. No shell, deletion, forwarding or arbitrary paths."""
import json
import os
import sys
import time
from checkpoint_store import CheckpointStore


def answer(value):
    sys.stdout.buffer.write((json.dumps(value)+'\n').encode());sys.stdout.buffer.flush()


def main():
    if os.environ.get('SSH_ORIGINAL_COMMAND','checkpoint-v1')!='checkpoint-v1':raise ValueError('Unsupported SSH command')
    raw=sys.stdin.buffer.readline(65537)
    if len(raw)>65536 or not raw.endswith(b'\n'):raise ValueError('Invalid request header')
    request=json.loads(raw)
    with_lock=CheckpointStore()
    try:
        op=request['operation'];run=request['run_id']
        if op=='control':
            from pathlib import Path
            with_lock.folder(run,'probe_0000000000000000')
            quota=json.loads(Path('/home/ubuntu/cfpb-laya-runner/quota_status.json').read_text())
            fresh=time.time()-quota.get('observed_at_unix',0)<=600
            answer({'ok':True,'quota_fresh':fresh,'remaining_hours':quota.get('remaining_hours') if fresh else None,
                    'observed_at_unix':quota.get('observed_at_unix')});return
        if op=='heartbeat':
            from checkpoint_store import atomic_json
            with_lock.folder(run,'probe_0000000000000000')
            progress=request['progress']
            if not isinstance(progress,dict) or len(json.dumps(progress))>12000:raise ValueError('Invalid progress record')
            atomic_json(with_lock.root/run/'runtime_heartbeat.json',{'received_at_unix':time.time(),'progress':progress})
            answer({'ok':True});return
        if op=='domain_catalog':
            from selected_store import domain_catalog
            answer({'ok':True,'catalog':domain_catalog(request['domain'])});return
        if op=='selected_get':
            from selected_store import selected_file
            path,record=selected_file(run,request['name'])
            answer({'ok':True,'bytes':record['bytes'],'sha256':record['sha256']})
            with path.open('rb') as f:
                for block in iter(lambda:f.read(8*1024**2),b''):sys.stdout.buffer.write(block)
            sys.stdout.buffer.flush();return
        if op=='prediction_manifest':
            from prediction_store import manifest
            answer({'ok':True,'manifest':manifest(run)});return
        if op=='prediction_put':
            from prediction_store import put
            answer({'ok':True,**put(run,request['name'],request['bytes'],request['sha256'],sys.stdin.buffer)});return
        # Validate identity even for read operations before constructing any path.
        generation=request.get('generation','probe_0000000000000000')
        with_lock.folder(run,generation)
        if op=='put':
            result=with_lock.put(run,generation,request['name'],request['bytes'],request['sha256'],sys.stdin.buffer)
            answer({'ok':True,**result})
        elif op=='commit':answer({'ok':True,**with_lock.commit(run,generation,request['manifest'])})
        elif op=='latest':answer({'ok':True,'manifest':with_lock.latest(run,verify=False)})
        elif op=='get':
            path,record=with_lock.get(run,generation,request['name']);answer({'ok':True,**record})
            with path.open('rb') as f:
                for block in iter(lambda:f.read(8*1024**2),b''):sys.stdout.buffer.write(block)
            sys.stdout.buffer.flush()
        else:raise ValueError('Unsupported storage operation')
    finally:with_lock.close()


if __name__=='__main__':
    try:main()
    except Exception as exc:
        # Paths contain no credentials. Never echo untrusted request content.
        answer({'ok':False,'error_type':type(exc).__name__,'message':str(exc)[:250]})
        sys.exit(1)
