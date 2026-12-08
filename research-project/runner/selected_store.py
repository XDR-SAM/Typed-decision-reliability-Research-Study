"""Finalize four-epoch runs and serve immutable selected weights for inference.

Full optimizer/RNG checkpoints are retained in two generations while a run is
unfinished. After verified four-epoch completion, selected weights and all small
reproducibility records become the permanent artifact; completed optimizer states
are released only after that permanent artifact passes full SHA256 verification.
"""
import json,os,re,shutil,time
from pathlib import Path
from archive_store import ArchiveStore,CAPACITY
from checkpoint_store import CheckpointStore,atomic_json,digest,fsync_dir,NAMES

BASE=Path('/home/ubuntu/cfpb-laya-runner')
SELECTED=Path('/mnt/cfpb-research/selected')
METADATA=['selection_history.json','initialization.json','environment_freeze.txt','resume_identity.json']


def catalog(base=BASE):
    path=Path(base)/'selected_runs.json'
    return json.loads(path.read_text()) if path.exists() else {}


def finalize(base,run,result):
    records=catalog(base)
    if run in records:
        verify_selected(base,records[run])
        store=CheckpointStore()
        try:release_completed(store,run,records[run])
        finally:store.close()
        return records[run]
    store=CheckpointStore()
    try:
        manifest=store.latest(run,verify=True)
        if not manifest or manifest['epoch']!=3 or not result.get('research_complete'):
            raise RuntimeError('Only a verified four-epoch run can be finalized')
        completion=result['completion']
        history=json.loads((store.root/run/manifest['generation']/'selection_history.json').read_text())
        if [r['epoch'] for r in history]!=[0,1,2,3] or any(r['role']!='validation' for r in history):
            raise RuntimeError('Four frozen historical validation epochs required')
        selection=sorted(history,key=lambda r:(-r['macro_f1'],r['nll'],r['epoch']))[0]
        if completion.get('complete') is not True or completion['selection']!=selection:
            raise RuntimeError('Frozen historical selection differs from completion record')
        if result['best_checkpoint_epoch']!=selection['epoch']:
            raise RuntimeError('Selected weight epoch differs from frozen selection')
        source=store.root/run/manifest['generation']
        destination=SELECTED/run;destination.mkdir(parents=True,exist_ok=True)
        for name in METADATA:
            target=destination/name
            if not target.exists():shutil.copyfile(source/name,target)
            if digest(target)!=manifest['files'][name]['sha256']:raise RuntimeError('Selected metadata checksum mismatch')
        atomic_json(destination/'completion.json',completion)
        atomic_json(destination/'checkpoint_manifest.json',manifest)
        best=source/'best.pt';record=dict(manifest['files']['best.pt'])
        archive=ArchiveStore(base)
        try:
            used=archive.db.execute('SELECT COALESCE(SUM(size),0) FROM archive_objects').fetchone()[0]
            existing=archive.db.execute('SELECT state FROM archive_objects WHERE sha256=? AND size=?',(record['sha256'],record['bytes'])).fetchone()
            if existing or used+record['bytes']<=CAPACITY:
                record.update(storage='oracle_archive',archive=archive.upload_verified(best,'best.pt'))
            else:
                target=destination/'best.pt'
                if not target.exists():os.link(best,target)
                if digest(target)!=record['sha256']:raise RuntimeError('Permanent selected weights corrupt')
                record.update(storage='research_volume',path=str(target),download_verified=True)
        finally:archive.db.close()
        record.update(run_id=run,completion=completion,metadata={
            n:{'path':str(destination/n),'bytes':(destination/n).stat().st_size,'sha256':digest(destination/n)}
            for n in METADATA+['completion.json','checkpoint_manifest.json']},
            resume_identity=manifest['resume_identity'],finalized_at_unix=time.time())
        verify_selected(base,record)
        records[run]=record;atomic_json(Path(base)/'selected_runs.json',records)
        atomic_json(destination/'permanent_artifact.json',record)
        # Durable catalog + permanent selected weights precede any release of
        # completed optimizer generations. No unfinished run reaches this path.
        release_completed(store,run,record)
        return record
    finally:store.close()


def release_completed(store,run,record):
    if not record['completion'].get('complete'):raise RuntimeError('Cannot release unfinished optimizer states')
    atomic_json(store.root/run/'COMPLETED.json',record)
    for generation in (store.root/run).iterdir():
        if not re.fullmatch(r'epoch_[0-3]_[a-f0-9]{16}',generation.name) or not generation.is_dir():continue
        if generation.is_symlink() or generation.resolve().parent!=(store.root/run).resolve():
            raise RuntimeError('Unsafe completed checkpoint target')
        allowed=set(NAMES)|{'COMMITTED.json'}
        if any(p.is_symlink() or not p.is_file() or p.name not in allowed for p in generation.iterdir()):
            raise RuntimeError('Unexpected completed-generation content; release refused')
        for name in ['latest.pt','best.pt']:
            p=generation/name
            if p.exists():p.unlink()
    fsync_dir(store.root/run)


def verify_selected(base,record,verify_weights=True):
    for name,r in record['metadata'].items():
        p=Path(r['path'])
        if p.resolve().parent!=SELECTED/record['run_id'] or p.stat().st_size!=r['bytes'] or digest(p)!=r['sha256']:
            raise RuntimeError('Selected run metadata corrupt')
    if record['storage']=='research_volume':
        p=Path(record['path'])
        if p.resolve()!=SELECTED/record['run_id']/'best.pt' or p.stat().st_size!=record['bytes'] or (verify_weights and digest(p)!=record['sha256']):
            raise RuntimeError('Selected weights corrupt')
    elif record['storage']!='oracle_archive' or not record['archive']['download_verified']:
        raise RuntimeError('Unverified selected-weight reference')


def domain_catalog(domain,base=BASE):
    from inventory import matrix
    expected=[r for r in matrix() if r['domain']==domain]
    records=catalog(base)
    if len(expected) not in [9,12] or any(r['run_id'] not in records for r in expected):
        raise RuntimeError('Every prespecified domain run must complete before inference')
    output={r['run_id']:records[r['run_id']] for r in expected}
    # Catalog/list operations validate immutable metadata and sizes. Full weight
    # SHA256 verification occurs at finalization and each actual model restore.
    for record in output.values():verify_selected(base,record,verify_weights=False)
    for seed in [17,43,101]:
        a=output[f'{domain}__laya_ce__{seed}']['resume_identity']['initial_encoder_sha256']
        b=output[f'{domain}__matched_head__{seed}']['resume_identity']['initial_encoder_sha256']
        if a!=b:raise RuntimeError('Laya and matched encoder initialization differs')
    return output


def selected_file(run,name,base=BASE):
    domain=run.split('__')[0];records=domain_catalog(domain,base)
    record=records[run]
    if name in METADATA+['completion.json','checkpoint_manifest.json']:
        r=record['metadata'][name];return Path(r['path']),r
    if name!='best.pt':raise ValueError('Only selected weights and fixed metadata may be retrieved')
    if record['storage']=='research_volume':
        verify_selected(base,record,verify_weights=True)
        return Path(record['path']),record
    cache=Path('/mnt/cfpb-research/staging/selected_downloads');cache.mkdir(parents=True,exist_ok=True)
    target=cache/(record['sha256']+'.pt')
    if shutil.disk_usage(cache).free<record['bytes']+5*1024**3:raise RuntimeError('Insufficient selected-weight restore reserve')
    archive=ArchiveStore(base)
    try:archive.download_verified(record['archive'],target)
    finally:archive.db.close()
    return target,record
