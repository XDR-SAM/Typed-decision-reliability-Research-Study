"""Service-side monitoring of the CPU-only external checkpoint transport test."""
import json,time
from api_roundtrip import cli,write_json
from checkpoint_store import CheckpointStore


def monitor(base):
    record=base/'transport_probe_run.json'
    if not record.exists():return
    state=json.loads(record.read_text())
    if state['state'] in ['verified','failed_paused','submission_uncertain_paused','submitting']:return
    if time.time()<state['next_attempt']:return
    if time.time()-state['submitted_at']>1800:
        state.update(state='failed_paused',failure='Transport commissioning exceeded 30-minute deadline');write_json(record,state);return
    code,output=cli(base,'kernels','status',state['kernel_ref'])
    state.update(last_status_at=time.time(),status_output=output)
    if code:
        state['failures']+=1
        state.update(state='failed_paused' if state['failures']>=5 else 'submitted',next_attempt=time.time()+30*2**state['failures'])
    elif 'COMPLETE' in output.upper():
        target=base/'evidence/transport_probe_output';target.mkdir(parents=True,exist_ok=True)
        ref=state['kernel_ref']+'/'+str(state['version'])
        code,output=cli(base,'kernels','output',ref,'-p',str(target),'--file-pattern','^transport_probe[.]json$')
        state.update(download_output=output,download_exit_code=code)
        proof=target/'transport_probe.json'
        try:
            result=json.loads(proof.read_text())
            store=CheckpointStore()
            try:manifest=store.latest('transport_probe',verify=True)
            finally:store.close()
            valid=(code==0 and result['passed'] is True and result['actual_model_training'] is False and
                   result['generation']==manifest['generation'] and result['files']==manifest['files'])
        except Exception as exc:
            valid=False;state['validation_error_type']=type(exc).__name__
        state.update(state='verified' if valid else 'failed_paused',actual_training_resume_verified=False)
        if valid:state.pop('validation_error_type',None)
    elif any(word in output.upper() for word in ['ERROR','CANCEL','FAILED']):state.update(state='failed_paused')
    else:state.update(state='running',next_attempt=time.time()+60)
    write_json(record,state)
