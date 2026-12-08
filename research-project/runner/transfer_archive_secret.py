"""Move the UI-created credential through SSH stdin without printing its value."""
import json
import subprocess
from pathlib import Path
from deployment_settings import CHECKPOINT_HOST

p = Path(__file__).resolve().parents[2]/'.controller-secrets/oracle_archive.json'
secret = json.loads(p.read_text())
assert secret['prefix'] == 'cfpb-neural-v1/' and secret['object_listing'] is False
assert secret['expires_at_utc'] == '2027-05-18T16:00:00Z'
if not CHECKPOINT_HOST:
    raise SystemExit('Set CFPB_CHECKPOINT_HOST before transferring credentials')
command = ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
           '-i', str(Path.home()/'.ssh/id_ed25519'), f'ubuntu@{CHECKPOINT_HOST}',
           'umask 077; test ! -e ~/cfpb-laya-runner/secrets/oracle_archive.json && '
           'cat > ~/cfpb-laya-runner/secrets/oracle_archive.json && '
           'chmod 600 ~/cfpb-laya-runner/secrets/oracle_archive.json']
result = subprocess.run(command, input=json.dumps(secret).encode(), capture_output=True)
if result.returncode:
    raise SystemExit('Protected SSH credential transfer failed; credential retained locally for recovery. No secret output emitted.')
p.unlink()
print('Archive credential transferred to VPS mode-0600 file; temporary local transfer file removed.')
