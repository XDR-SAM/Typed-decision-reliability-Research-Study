"""Verify the credential dataset's access policy without downloading its secret."""
import json,os,sys
from pathlib import Path
from api_roundtrip import write_json
from deployment_settings import KAGGLE_OWNER

base=Path(sys.argv[1]).resolve()
for line in (base/'secrets/kaggle.env').read_text().splitlines():
    if line and not line.startswith('#'):
        name,value=line.split('=',1);os.environ[name]=value.strip()
from kaggle.api.kaggle_api_extended import KaggleApi
api=KaggleApi();api.authenticate()
from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
request=ApiGetDatasetRequest();request.owner_slug=KAGGLE_OWNER;request.dataset_slug='cfpb-checkpoint-access-v1'
with api.build_kaggle_client() as kaggle:
    data=kaggle.datasets.dataset_api_client.get_dataset(request)
raw=data.to_dict() if hasattr(data,'to_dict') else vars(data)
private=raw.get('isPrivate',raw.get('is_private'))
if private is None and hasattr(data,'isPrivate'):private=data.isPrivate
if private is None and hasattr(data,'is_private'):private=data.is_private
record=base/'private_access_dataset.json';state=json.loads(record.read_text())
if private is not True:
    state.update(state='privacy_unverified_paused',returned_fields=list(raw))
    write_json(record,state)
    print(json.dumps({'private_verified':False,'returned_fields':list(raw)},indent=2))
    raise SystemExit('Credential dataset privacy not verified; do not attach it to any notebook.')
state.update(state='verified_private',private_verified=True)
write_json(record,state)
print('Credential dataset verified private through the authenticated Kaggle API. Secret content was not retrieved or printed.')
