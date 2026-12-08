"""Create only the user-approved private Kaggle key dataset; never print key bytes."""
import base64,json,sys,time
from pathlib import Path
from api_roundtrip import cli,write_json
from deployment_settings import ACCESS_DATASET

base=Path(sys.argv[1]).resolve()
record=base/'private_access_dataset.json'
if record.exists():raise SystemExit('Creation intent already exists; reconcile the existing private dataset.')
folder=base/'secrets/private_kaggle_access';folder.mkdir(mode=0o700,exist_ok=True)
key=folder/'transfer_key.b64'
key.write_bytes(base64.b64encode((base/'secrets/kaggle_transfer_key').read_bytes()))
key.chmod(0o600)
ref=ACCESS_DATASET
(folder/'dataset-metadata.json').write_text(json.dumps({'id':ref,'title':'CFPB checkpoint access v1',
    'licenses':[{'name':'other'}],'description':'Private restricted research checkpoint-transfer credential. Not research data. Do not publish.'},indent=2))
write_json(record,{'state':'creating_private','dataset_ref':ref,'authorized_visibility':'private','created_at':time.time()})
# Official CLI creates privately by default. Never pass --public or --keep-tabular.
code,output=cli(base,'datasets','create','-p',str(folder),'-q')
state={'state':'created_privacy_verification_pending' if code==0 else 'creation_uncertain_paused',
       'dataset_ref':ref,'authorized_visibility':'private','exit_code':code,'output':output,'created_at':time.time()}
write_json(record,state)
print(json.dumps(state,indent=2))
if code:raise SystemExit(code)
