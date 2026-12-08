"""Transactional epoch-generation store on the dedicated research filesystem."""
import fcntl
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from deployment_settings import BASE

ROOT = Path('/mnt/cfpb-research/store')
UUID_FILE = BASE/'config/research_volume_uuid'
UUID = os.environ.get('CFPB_RESEARCH_VOLUME_UUID') or (UUID_FILE.read_text().strip() if UUID_FILE.is_file() else '')
NAMES = {'latest.pt', 'best.pt', 'selection_history.json', 'initialization.json',
         'environment_freeze.txt', 'resume_identity.json', 'completion.json', 'runtime_progress.json'}
REQUIRED = {'latest.pt', 'best.pt', 'selection_history.json', 'initialization.json',
            'environment_freeze.txt', 'resume_identity.json'}
RESERVE = 5*1024**3


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):
            h.update(block)
    return h.hexdigest()


def fsync_dir(path):
    fd=os.open(path,os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def atomic_json(path, data):
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('w') as f:
        json.dump(data,f,sort_keys=True,indent=2);f.flush();os.fsync(f.fileno())
    os.replace(temporary,path);fsync_dir(path.parent)


class CheckpointStore:
    def __init__(self,root=ROOT,test_only=False):
        self.root=Path(root).resolve()
        if not test_only:
            if not re.fullmatch(r'[0-9a-fA-F-]{36}', UUID):
                raise RuntimeError('Set the dedicated filesystem UUID in config/research_volume_uuid')
            mounted=Path('/mnt/cfpb-research')
            if not os.path.ismount(mounted):raise RuntimeError('Research volume not mounted; refuse root-disk fallback')
            device=Path('/dev/disk/by-uuid')/UUID
            if not device.exists() or os.stat(device).st_rdev!=os.stat(mounted).st_dev:
                raise RuntimeError('Research filesystem identity mismatch')
            if self.root!=ROOT:raise RuntimeError('Unexpected checkpoint store root')
        self.root.mkdir(parents=True,exist_ok=True)
        self.lock=(self.root/'store.lock').open('a')
        fcntl.flock(self.lock,fcntl.LOCK_EX)

    def close(self):self.lock.close()

    def folder(self,run,generation):
        if not re.fullmatch(r'(debt_collection|credit_card)__(laya_ce|matched_head|modernbert|laya_rlcd)__(17|43|101)|transport_probe',run):
            raise ValueError('Invalid run identity')
        if not re.fullmatch(r'epoch_[0-3]_[a-f0-9]{16}|probe_[a-f0-9]{16}',generation):
            raise ValueError('Invalid generation identity')
        folder=self.root/run/generation
        folder.mkdir(parents=True,exist_ok=True)
        return folder

    def put(self,run,generation,name,size,expected,stream):
        if name not in NAMES or not isinstance(size,int) or not 0<size<8*1024**3:
            raise ValueError('Invalid checkpoint file')
        if not re.fullmatch('[a-f0-9]{64}',expected):raise ValueError('Invalid SHA256')
        folder=self.folder(run,generation)
        target=folder/name
        if (folder/'COMMITTED.json').exists():
            raise RuntimeError('Generation already committed; immutable files cannot be overwritten')
        if shutil.disk_usage(self.root).free<size+RESERVE:
            raise RuntimeError('Insufficient research-volume space; checkpoint upload refused')
        part=folder/(name+'.part')
        h=hashlib.sha256();remaining=size
        with part.open('wb') as f:
            while remaining:
                block=stream.read(min(8*1024**2,remaining))
                if not block:raise RuntimeError('Checkpoint upload interrupted; generation not committed')
                remaining-=len(block);h.update(block);f.write(block)
            f.flush();os.fsync(f.fileno())
        if h.hexdigest()!=expected:raise RuntimeError('Checkpoint upload SHA256 mismatch; generation not committed')
        os.replace(part,target);fsync_dir(folder)
        return {'name':name,'bytes':size,'sha256':expected}

    def commit(self,run,generation,manifest):
        folder=self.folder(run,generation)
        if manifest['run_id']!=run or manifest['generation']!=generation:
            raise ValueError('Manifest identity mismatch')
        if manifest['protocol_id']!='cfpb-neural-v1':raise ValueError('Protocol mismatch')
        names=set(manifest['files'])
        if not REQUIRED.issubset(names) or not names.issubset(NAMES):raise ValueError('Incomplete checkpoint generation')
        if run!='transport_probe':
            identity=json.loads((folder/'resume_identity.json').read_text())
            if identity!=manifest['resume_identity']:raise ValueError('Resume identity differs from committed metadata')
            previous=self.latest(run,verify=True)
            if previous and previous['resume_identity']!=identity:raise ValueError('Frozen experiment changed across checkpoint generations')
            epoch=manifest['epoch']
            if epoch not in range(4):raise ValueError('Invalid epoch')
            if previous and previous['generation']!=generation and epoch!=previous['epoch']+1:
                raise ValueError('Checkpoint epoch is not the next frozen epoch')
            if not previous and epoch!=0:raise ValueError('First checkpoint must be epoch zero')
            history=json.loads((folder/'selection_history.json').read_text())
            if [r['epoch'] for r in history]!=list(range(epoch+1)) or any(r['role']!='validation' for r in history):
                raise ValueError('Invalid historical validation history')
        for name,record in manifest['files'].items():
            p=folder/name
            if not p.is_file() or p.stat().st_size!=record['bytes'] or digest(p)!=record['sha256']:
                raise RuntimeError('Generation integrity check failed; pointer not advanced')
        committed=folder/'COMMITTED.json'
        if committed.exists():
            existing=json.loads(committed.read_text())
            if existing!=manifest:raise RuntimeError('Conflicting immutable commit')
        else:atomic_json(committed,manifest)
        pointer=self.root/run/'LATEST.json'
        prior=json.loads(pointer.read_text()) if pointer.exists() else None
        if prior and prior['generation']!=generation:
            atomic_json(self.root/run/'PREVIOUS.json',prior)
        atomic_json(pointer,{'run_id':run,'generation':generation,'manifest_sha256':digest(committed)})
        if run!='transport_probe':
            # Enforce the two-generation policy inside multi-epoch GPU jobs,
            # before acknowledging the new epoch and allowing another one.
            self.prune_superseded(run,verify_payload=False)
        return {'committed':True,'generation':generation,'manifest_sha256':digest(committed)}

    def latest(self,run,verify=True):
        # A corrupt latest pointer is a hard pause; do not silently select an older favorable model.
        pointer=self.root/run/'LATEST.json'
        if not pointer.exists():return None
        ref=json.loads(pointer.read_text());folder=self.folder(run,ref['generation'])
        manifest_path=folder/'COMMITTED.json'
        if digest(manifest_path)!=ref['manifest_sha256']:raise RuntimeError('Corrupt checkpoint manifest; workflow paused')
        manifest=json.loads(manifest_path.read_text())
        for name,record in manifest['files'].items():
            if (folder/name).stat().st_size!=record['bytes'] or (verify and digest(folder/name)!=record['sha256']):
                raise RuntimeError('Corrupt committed checkpoint file; workflow paused')
        return manifest

    def get(self,run,generation,name):
        folder=self.folder(run,generation)
        if name not in NAMES or not (folder/'COMMITTED.json').is_file():raise ValueError('Uncommitted checkpoint unavailable')
        manifest=json.loads((folder/'COMMITTED.json').read_text())
        refs=[json.loads(p.read_text()) for p in [self.root/run/'LATEST.json',self.root/run/'PREVIOUS.json'] if p.exists()]
        ref=next((r for r in refs if r['generation']==generation),None)
        if ref is None or digest(folder/'COMMITTED.json')!=ref['manifest_sha256']:
            raise RuntimeError('Checkpoint manifest is not a verified current/previous generation')
        record=manifest['files'][name]
        path=folder/name
        if path.stat().st_size!=record['bytes']:raise RuntimeError('Checkpoint size corrupt; download refused')
        # The receiving client hashes this single streamed read against both the
        # response and its independently retrieved immutable manifest before use.
        return path,record

    def prune_superseded(self,run,verify_payload=True):
        """Controller-only retention: keep current + previous verified generations.

        Never exposed as an operation of the restricted transfer key. Call only
        between GPU jobs. Only this runner's immutable committed generations are
        eligible; incomplete uploads remain for explicit reconciliation.
        """
        current=self.latest(run,verify=verify_payload)
        if not current:return []
        root=self.root/run
        keep={current['generation']}
        previous=root/'PREVIOUS.json'
        if previous.exists():
            pointer=json.loads(previous.read_text());keep.add(pointer['generation'])
            old=root/pointer['generation']/'COMMITTED.json'
            if digest(old)!=pointer['manifest_sha256']:raise RuntimeError('Previous manifest corrupt; retention refused')
            manifest=json.loads(old.read_text())
            for name,rec in manifest['files'].items():
                path=old.parent/name
                if path.stat().st_size!=rec['bytes'] or (verify_payload and digest(path)!=rec['sha256']):
                    raise RuntimeError('Previous checkpoint corrupt; retention refused')
        removed=[]
        for path in root.iterdir():
            if path.name in keep or not path.is_dir():continue
            if not re.fullmatch(r'epoch_[0-3]_[a-f0-9]{16}',path.name):continue
            if path.is_symlink() or path.resolve().parent!=root.resolve():raise RuntimeError('Unsafe retention target')
            committed=path/'COMMITTED.json'
            if not committed.is_file():continue
            record=json.loads(committed.read_text())
            if record['run_id']!=run or record['epoch']>=current['epoch']:raise RuntimeError('Unexpected generation; retention refused')
            allowed=set(NAMES)|{'COMMITTED.json'}
            if any(p.is_symlink() or not p.is_file() or p.name not in allowed for p in path.iterdir()):
                raise RuntimeError('Unexpected generated checkpoint content; retention refused')
            shutil.rmtree(path);removed.append(path.name)
        fsync_dir(root)
        return removed

    def discard_abandoned_uploads(self,run):
        """Called by the controller only after the prior remote job is terminal.

        Keep all committed generations. An uncommitted upload is never accepted
        as a scientific checkpoint. Delete only files generated by this store.
        """
        root=self.root/run
        if not root.exists():return []
        removed=[]
        allowed=set(NAMES)|{n+'.part' for n in NAMES}
        for path in root.iterdir():
            if not re.fullmatch(r'epoch_[0-3]_[a-f0-9]{16}',path.name) or not path.is_dir() or (path/'COMMITTED.json').exists():continue
            if path.is_symlink() or path.resolve().parent!=root.resolve():raise RuntimeError('Unsafe abandoned upload target')
            if any(p.is_symlink() or not p.is_file() or p.name not in allowed for p in path.iterdir()):raise RuntimeError('Unexpected abandoned upload content')
            shutil.rmtree(path);removed.append(path.name)
        fsync_dir(root);return removed
