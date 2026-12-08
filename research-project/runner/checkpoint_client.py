"""Streaming SSH client for the restricted checkpoint gateway; no shell commands."""
import hashlib
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path


class CheckpointClient:
    def __init__(self,key,known_hosts,host=None):
        if host is None:
            entries = [line.split() for line in Path(known_hosts).read_text().splitlines()
                       if line.strip() and not line.lstrip().startswith('#')]
            if len(entries) != 1 or len(entries[0]) < 3:
                raise ValueError('Use one explicitly pinned checkpoint entry in known_hosts')
            host = entries[0][0]
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.-]*', host):
            raise ValueError('Checkpoint host must be a single hostname or IPv4 address')
        self.command=['ssh','-T','-o','BatchMode=yes','-o','IdentitiesOnly=yes',
                      '-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=15',
                      '-o','ServerAliveInterval=30','-o','ServerAliveCountMax=3',
                      '-o','UserKnownHostsFile='+str(known_hosts),'-i',str(key),'ubuntu@'+host,'checkpoint-v1']

    def request(self,header,source=None,destination=None):
        for attempt in range(3):
            try:return self._request_once(header,source,destination)
            except RuntimeError as exc:
                # Hash/identity/storage rejection is permanent. Transport-only
                # replays are safe because uploads remain uncommitted and commit
                # replay is reconciled against an immutable manifest.
                if 'gateway paused request' in str(exc) or 'SHA256 mismatch' in str(exc) or attempt==2:raise
                time.sleep(2**attempt)

    def _request_once(self,header,source=None,destination=None):
        process=subprocess.Popen(self.command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        timer=threading.Timer(1800,process.kill);timer.start()
        try:
            process.stdin.write((json.dumps(header)+'\n').encode())
            if source:
                with Path(source).open('rb') as f:
                    for block in iter(lambda:f.read(8*1024**2),b''):process.stdin.write(block)
            process.stdin.close()
            raw=process.stdout.readline(65537)
            if len(raw)>65536 or not raw.endswith(b'\n'):raise RuntimeError('Checkpoint gateway returned no valid response')
            response=json.loads(raw)
            if not response.get('ok'):raise RuntimeError('Checkpoint gateway paused request: '+response.get('message','unknown error'))
            if destination:
                target=Path(destination);part=target.with_name(target.name+'.part')
                remaining=response['bytes'];h=hashlib.sha256()
                with part.open('wb') as f:
                    while remaining:
                        block=process.stdout.read(min(8*1024**2,remaining))
                        if not block:raise RuntimeError('Checkpoint restore interrupted; destination not committed')
                        remaining-=len(block);f.write(block);h.update(block)
                    f.flush();os.fsync(f.fileno())
                if h.hexdigest()!=response['sha256']:raise RuntimeError('Checkpoint restore SHA256 mismatch')
                os.replace(part,target)
            code=process.wait(timeout=30)
            if code:raise RuntimeError('Checkpoint SSH transport failed; no shell fallback permitted')
            return response
        except (BrokenPipeError,OSError,ValueError):
            raise RuntimeError('Checkpoint transport interrupted; pause and reconcile committed generation') from None
        finally:
            timer.cancel()
            if process.poll() is None:process.kill()
            process.wait()
            for stream in [process.stdout,process.stderr]:stream.close()

    def latest(self,run):return self.request({'operation':'latest','run_id':run})['manifest']

    def upload_generation(self,run,generation,folder,identity,epoch,fixture=False):
        folder=Path(folder)
        names=['latest.pt','best.pt','selection_history.json','initialization.json','environment_freeze.txt','resume_identity.json']
        files={}
        for name in names:
            path=folder/name;h=hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
            files[name]={'name':name,'bytes':path.stat().st_size,'sha256':h.hexdigest()}
        manifest={'run_id':run,'generation':generation,'protocol_id':'cfpb-neural-v1','epoch':epoch,
                  'resume_identity':identity,'files':files,'fixture_only':fixture}
        existing=self.latest(run)
        if existing and existing['generation']==generation:
            if existing!=manifest:raise RuntimeError('Conflicting replay of committed generation')
            return existing
        for name,record in files.items():
            self.request({'operation':'put','run_id':run,'generation':generation,**record},source=folder/name)
        try:
            self.request({'operation':'commit','run_id':run,'generation':generation,'manifest':manifest})
        except RuntimeError as exc:
            if 'gateway paused request' in str(exc) or 'SHA256 mismatch' in str(exc):raise
            reconciled=self.latest(run)
            if reconciled!=manifest:raise
        if self.latest(run)!=manifest:raise RuntimeError('Checkpoint commit acknowledgement disagrees with manifest')
        return manifest

    def restore(self,run,folder,expected_identity=None):
        manifest=self.latest(run)
        if manifest is None:return None
        if expected_identity is not None and manifest['resume_identity']!=expected_identity:
            raise RuntimeError('Checkpoint belongs to a different frozen experiment')
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        for name,record in manifest['files'].items():
            response=self.request({'operation':'get','run_id':run,'generation':manifest['generation'],'name':name},destination=folder/name)
            if response['bytes']!=record['bytes'] or response['sha256']!=record['sha256']:
                raise RuntimeError('Restored file differs from pinned committed manifest; training refused')
        return manifest
