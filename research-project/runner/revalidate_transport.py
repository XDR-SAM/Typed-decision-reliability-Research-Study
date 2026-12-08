"""Revalidate an already-completed CPU test after fixing service filesystem checks."""
import json,sys
from pathlib import Path
from api_roundtrip import write_json
from monitor_transport import monitor

base=Path(sys.argv[1]).resolve();record=base/'transport_probe_run.json'
state=json.loads(record.read_text())
if state['version']!=3 or state.get('download_exit_code')!=0:raise SystemExit('Unexpected test state; no automatic retry')
proof=json.loads((base/'evidence/transport_probe_output/transport_probe.json').read_text())
if proof['passed'] is not True:raise SystemExit('Transport test did not pass')
state.update(state='submitted',next_attempt=0)
write_json(record,state);monitor(base)
print(json.dumps(json.loads(record.read_text()),indent=2))
