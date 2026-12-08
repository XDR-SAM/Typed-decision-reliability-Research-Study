"""Hash-verified immutable neural predictions; domain-completion gated."""
import hashlib,json,os,re,shutil
from pathlib import Path
from checkpoint_store import atomic_json,digest,fsync_dir
from selected_store import domain_catalog

ROOT=Path('/mnt/cfpb-research/predictions')
PERIODS=['validation','2024Q4','2025Q1','2025Q2','2025Q3','2025Q4','2026Q1','2026Q2']


def folder(run):
    if not re.fullmatch(r'(debt_collection|credit_card)__(laya_ce|matched_head|modernbert|laya_rlcd)__(17|43|101)',run):
        raise ValueError('Invalid prediction run')
    domain_catalog(run.split('__')[0])
    path=ROOT/run;path.mkdir(parents=True,exist_ok=True);return path


def manifest(run):
    path=folder(run)/'manifest.json'
    record=json.loads(path.read_text()) if path.exists() else {'run_id':run,'files':{}}
    for name,r in record['files'].items():
        p=path.parent/name
        if p.stat().st_size!=r['bytes'] or digest(p)!=r['sha256']:raise RuntimeError('Corrupt committed raw predictions')
    return record


def put(run,name,size,expected,stream):
    if name not in [f'raw_{p}.csv.gz' for p in PERIODS] or not isinstance(size,int) or not 0<size<512*1024**2:
        raise ValueError('Invalid prediction artifact')
    if not re.fullmatch('[a-f0-9]{64}',expected):raise ValueError('Invalid prediction checksum')
    root=folder(run);record=manifest(run)
    if name in record['files']:raise RuntimeError('Committed predictions cannot be overwritten')
    if shutil.disk_usage(root).free<size+5*1024**3:raise RuntimeError('Insufficient prediction storage reserve')
    target=root/name;part=root/(name+'.part');h=hashlib.sha256();remaining=size
    with part.open('wb') as f:
        while remaining:
            block=stream.read(min(8*1024**2,remaining))
            if not block:raise RuntimeError('Prediction upload interrupted; file not committed')
            remaining-=len(block);h.update(block);f.write(block)
        f.flush();os.fsync(f.fileno())
    if h.hexdigest()!=expected:raise RuntimeError('Prediction checksum mismatch; file not committed')
    os.replace(part,target);fsync_dir(root)
    record['files'][name]={'name':name,'bytes':size,'sha256':expected,'path':str(target)}
    atomic_json(root/'manifest.json',record)
    return record['files'][name]
