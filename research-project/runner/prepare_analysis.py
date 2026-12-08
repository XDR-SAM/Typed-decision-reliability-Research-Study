"""One-time non-destructive CPU runtime and frozen data preparation on ARM64."""
import hashlib,json,os,shutil,subprocess,sys,urllib.request,zipfile
from pathlib import Path

BASE=Path('/home/ubuntu/cfpb-laya-runner');ROOT=Path('/mnt/cfpb-research/analysis')
COMMIT='9139ad83eddec206c0acc734c91a3e5d10c06993'
DATA_SHA='dec38eaaf9b409600e491d37ae4fdd9c5ac018aecc2da03b640eabe1afe5cad8'


def run(args,cwd=None):subprocess.run(list(map(str,args)),cwd=cwd,check=True)


def main():
    if not os.path.ismount(ROOT.parent):raise RuntimeError('Research volume must be mounted')
    if shutil.disk_usage(BASE).free<2*1024**3 or shutil.disk_usage(ROOT.parent).free<10*1024**3:
        raise RuntimeError('Insufficient safe installation capacity')
    ROOT.mkdir(exist_ok=True);repo=ROOT/'repository'
    if not repo.exists():run(['git','clone','--filter=blob:none','https://github.com/XDR-SAM/Typed-decision-reliability-Research-Study.git',repo])
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
    if head!=COMMIT:
        changes=subprocess.check_output(['git','status','--porcelain'],cwd=repo,text=True)
        if changes:raise RuntimeError('Dedicated frozen CPU checkout has modifications; refusing checkout')
        run(['git','checkout','--detach',COMMIT],repo)
    project=repo/'research-project';archive=ROOT/'neural-preparation-data.zip'
    if not archive.exists():urllib.request.urlretrieve('https://github.com/XDR-SAM/Typed-decision-reliability-Research-Study/releases/download/neural-protocol-2026-10-03/neural-preparation-data.zip',archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=DATA_SHA:raise RuntimeError('CPU data archive checksum mismatch')
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            if not (repo/item.filename).resolve().is_relative_to(repo.resolve()):raise RuntimeError('Unsafe frozen archive entry')
        z.extractall(repo)
    environment=BASE/'analysis-runtime';uv=BASE/'venv/bin/uv'
    if not environment.exists():run([uv,'venv','--python',BASE/'runtime/bin/python',environment])
    names=['numpy','scipy','pandas','scikit-learn','PyYAML','datasketch','joblib','matplotlib','pytest']
    packages=[line.strip() for line in (project/'requirements-neural.txt').read_text().splitlines() if any(line.startswith(n+'==') for n in names)]
    packages.append('requests==2.34.2')
    run([uv,'pip','install','--python',environment/'bin/python',*packages])
    env=os.environ.copy();env.update(PYTHONPATH=str(project),OPENBLAS_NUM_THREADS='1',MPLBACKEND='Agg')
    subprocess.run([str(environment/'bin/python'),'-c','from src.neural.protocol import verify_freeze; verify_freeze(); import pandas,scipy,sklearn,matplotlib; print("CPU_FROZEN_DATA_AND_DEPENDENCIES_VERIFIED")'],cwd=project,env=env,check=True)
    freeze=subprocess.check_output([str(uv),'pip','freeze','--python',str(environment/'bin/python')],text=True)
    (BASE/'evidence/cpu_analysis_environment.txt').write_text(freeze)
    (BASE/'evidence/cpu_analysis_setup.json').write_text(json.dumps({'passed':True,'GPU_training_on_VPS':False,'project':str(project),'source_commit':COMMIT,'data_archive_sha256':DATA_SHA},indent=2)+'\n')


if __name__=='__main__':main()
