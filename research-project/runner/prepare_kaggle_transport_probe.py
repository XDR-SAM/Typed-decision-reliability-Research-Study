"""Save one private CPU commissioning notebook, without running it or consuming GPU quota."""
import json
import subprocess
import sys
from pathlib import Path
from api_roundtrip import cli
from deployment_settings import ACCESS_DATASET, CHECKPOINT_HOST, WORKER_REF

base=Path(sys.argv[1]).resolve()
source=(base/'code/checkpoint_client.py').read_text()
host_key=Path('/etc/ssh/ssh_host_ed25519_key.pub').read_text().strip()
if not CHECKPOINT_HOST:
    raise SystemExit('Set CFPB_CHECKPOINT_HOST to the public address of the checkpoint gateway')
known_hosts=CHECKPOINT_HOST+' '+host_key+'\n'
(base/'secrets/transfer_known_hosts').write_text(known_hosts)
body='''import json,os,hashlib,tempfile,base64
from pathlib import Path
folder=Path('/kaggle/temp/cfpb_transport');folder.mkdir(parents=True,exist_ok=True)
print('TRANSPORT_STAGE reading approved private credential dataset',flush=True)
credentials=[p for p in Path('/kaggle/input').rglob('transfer_key.b64') if 'cfpb-checkpoint-access-v1' in p.parts]
assert len(credentials)==1,'Expected exactly one private checkpoint credential dataset'
key=folder/'transfer_key';key.write_bytes(base64.b64decode(credentials[0].read_bytes()));key.chmod(0o600)
print('TRANSPORT_STAGE contacting restricted receiver',flush=True)
hosts=folder/'known_hosts';hosts.write_text(KNOWN_HOSTS)
exec(CLIENT_SOURCE,globals())
client=CheckpointClient(key,hosts)
fixture=folder/'fixture';fixture.mkdir(exist_ok=True)
identity={'purpose':'transport_only_no_model_training'}
files={'latest.pt':os.urandom(1024*1024),'best.pt':os.urandom(1024*1024),
       'selection_history.json':b'[]','initialization.json':b'{}','environment_freeze.txt':b'transport fixture only',
       'resume_identity.json':json.dumps(identity).encode()}
for name,data in files.items():(fixture/name).write_bytes(data)
generation='probe_'+hashlib.sha256(files['latest.pt']).hexdigest()[:16]
uploaded=client.upload_generation('transport_probe',generation,fixture,identity,0,fixture=True)
restored=client.restore('transport_probe',folder/'restored',identity)
assert restored==uploaded
for name,data in files.items():assert (folder/'restored'/name).read_bytes()==data
Path('/kaggle/working/transport_probe.json').write_text(json.dumps({'passed':True,'generation':generation,
  'files':uploaded['files'],'actual_model_training':False,'checkpoint_training_resume_verified':False},indent=2))
print('RESTRICTED_CHECKPOINT_TRANSPORT_VERIFIED')
'''
code='CLIENT_SOURCE='+repr(source)+'\nKNOWN_HOSTS='+repr(known_hosts)+'\n'+body
folder=base/'transport_probe_source';folder.mkdir(exist_ok=True)
notebook={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},
          'cells':[{'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':code.splitlines(True)}]}
(folder/'worker.ipynb').write_text(json.dumps(notebook))
ref=WORKER_REF
metadata={'id':ref,'title':'CFPB neural v1 unattended worker','code_file':'worker.ipynb','language':'python',
          'kernel_type':'notebook','is_private':True,'enable_gpu':False,'enable_internet':True,
          'dataset_sources':[ACCESS_DATASET],'competition_sources':[],'kernel_sources':[],'model_sources':[]}
(folder/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2))
record=base/'transport_probe_submission.json'
if record.exists():raise SystemExit('Existing submission record found; reconcile instead of creating a duplicate version.')
record.write_text(json.dumps({'kernel_ref':ref,'state':'saving_no_run','GPU':False},indent=2))
result,output=cli(base,'kernels','push','-p',str(folder),'--no-run')
record.write_text(json.dumps({'kernel_ref':ref,'state':'saved_no_run' if result==0 else 'uncertain_paused',
                             'GPU':False,'exit_code':result,'output':output},indent=2))
print(output)
if result:raise SystemExit(result)
