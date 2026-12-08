"""Authoritative account-wide accelerator quota, refreshed independently on the VPS."""
import json,time
from datetime import datetime,timezone
from api_roundtrip import cli,write_json


def refresh(base,force=False):
    path=base/'quota_status.json'
    previous=json.loads(path.read_text()) if path.exists() else {}
    state_path=base/'quota_probe_state.json'
    state=json.loads(state_path.read_text()) if state_path.exists() else {'failures':0,'next_attempt':0}
    credential_mtime=(base/'secrets/kaggle.env').stat().st_mtime
    if state.get('paused') and state.get('credential_mtime')==credential_mtime:
        if state.get('permanent') or time.time()<state.get('auto_recheck_at',float('inf')):return previous
        # Transient network/API failure: five bounded attempts, then a six-hour
        # quiet period. Keep GPU submissions paused while checking for recovery.
        state={'failures':0,'next_attempt':0,'credential_mtime':credential_mtime}
    if not force and time.time()<state.get('next_attempt',0):return previous
    code,output=cli(base,'quota','--format','json')
    try:
        if code:raise ValueError('Quota command failed')
        rows=json.loads(output);gpu=next(r for r in rows if r['resource']=='GPU')
        remaining=float(gpu['remaining'].removesuffix('h'));total=float(gpu['total'].removesuffix('h'))
        used=float(gpu['used'].removesuffix('h'));reset=datetime.fromisoformat(gpu['refreshAt'])
        if reset.tzinfo is None or not 0<=remaining<=total or reset.timestamp()<=time.time():
            raise ValueError('Quota response has inconsistent values')
        stamp=datetime.now(timezone.utc).isoformat()
        result={'remaining_hours':remaining,'used_hours':used,'total_hours':total,'reset_at_utc':reset.isoformat(),
                'observed_at_utc':stamp,'observed_at_unix':time.time(),'source':'authenticated_VPS_kaggle_quota_API',
                'observation_note':'fresh account-wide Kaggle accelerator API response',
                'automated_balance_endpoint_verified':True,'weekly_reset_exact_schedule_verified':True,
                'safe_to_authorize_gpu_submission':False,
                'note':'Quota readiness alone does not authorize a GPU job; storage/transport/resume gates still apply.'}
        write_json(path,result)
        state={'failures':0,'next_attempt':time.time()+300,'credential_mtime':credential_mtime,'paused':False}
    except Exception:
        failures=state.get('failures',0)+1
        permanent=any(x in output.lower() for x in ['401','403','unauthorized','invalid token'])
        state={'failures':failures,'next_attempt':time.time()+min(3600,60*2**(failures-1)),
               'credential_mtime':credential_mtime,'paused':permanent or failures>=5,
               'permanent':permanent,'auto_recheck_at':time.time()+6*3600,
               'last_error':'Quota API unavailable or invalid; no fresh launch authorization'}
        result=previous
    write_json(state_path,state)
    return result


def require_window(base,hours,reserve=0.5):
    quota=refresh(base,force=True)
    state=json.loads((base/'quota_probe_state.json').read_text())
    if state.get('failures',0):raise RuntimeError('Quota refresh failed; stale values cannot authorize a new GPU job')
    if time.time()-quota.get('observed_at_unix',0)>120:raise RuntimeError('No fresh authoritative GPU quota')
    if quota['remaining_hours']<hours+reserve:raise RuntimeError('Insufficient GPU quota for safe job window; wait for refreshed quota')
    return quota


if __name__=='__main__':
    import sys
    from pathlib import Path
    print(json.dumps(refresh(Path(sys.argv[1]).resolve(),force=True),indent=2))
