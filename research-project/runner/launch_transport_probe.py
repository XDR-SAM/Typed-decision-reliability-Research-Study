"""Submit the first actual CPU transport test once, after secret attachment."""
import json,re,sys,time
from pathlib import Path
from api_roundtrip import cli,write_json

base=Path(sys.argv[1]).resolve()
record=base/'transport_probe_run.json'
attempt=1
if record.exists():
    prior=json.loads(record.read_text())
    if '--after-fix' not in sys.argv or prior['state']!='failed_paused':
        raise SystemExit('Existing transport-test intent found; reconcile, never resubmit blindly.')
    attempt=prior.get('attempt',1)+1
    if attempt>3:raise SystemExit('Transport commissioning retry budget exhausted')
    (base/f"evidence/transport_probe_v{prior['version']}_state.json").write_text(json.dumps(prior,indent=2)+'\n')
# Rebuild the saved notebook with the current transport client, retaining the same kernel ID.
exec((base/'code/prepare_kaggle_transport_probe.py').read_text().split("record=base/'transport_probe_submission.json'")[0])
state={'kernel_ref':ref,'state':'submitting','submitted_at':time.time(),'GPU':False,'version':None,
       'next_attempt':0,'failures':0,'attempt':attempt,'credential_source':'user_approved_private_dataset'}
write_json(record,state)
code,output=cli(base,'kernels','push','-p',str(folder),'--timeout','600')
version=re.search(r'Kernel version (\d+)',output)
state.update(state='submitted' if code==0 else 'submission_uncertain_paused',output=output,
             version=int(version[1]) if version else None,exit_code=code)
write_json(record,state)
print(json.dumps(state,indent=2))
