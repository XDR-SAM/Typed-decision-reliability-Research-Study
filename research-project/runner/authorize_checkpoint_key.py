"""Append only the dedicated forced-command key, preserving all existing logins."""
import os
from pathlib import Path

base=Path('/home/ubuntu/cfpb-laya-runner')
public=(base/'secrets/kaggle_transfer_key.pub').read_text().strip()
if not public.endswith('cfpb-research-gateway-20261118'):raise RuntimeError('Unexpected key identity')
line='restrict,command="/home/ubuntu/cfpb-laya-runner/runtime/bin/python /home/ubuntu/cfpb-laya-runner/code/checkpoint_gateway.py" '+public
authorized=Path.home()/'.ssh/authorized_keys'
old=authorized.read_text()
existing=[x for x in old.splitlines() if 'cfpb-research-gateway-20261118' in x]
if existing and existing!=[line]:raise RuntimeError('Conflicting research key; existing logins unchanged')
if not existing:
    (base/'secrets/authorized_keys_before_research.txt').write_text(old)
    with authorized.open('a') as stream:
        if old and not old.endswith('\n'):stream.write('\n')
        stream.write(line+'\n');stream.flush();os.fsync(stream.fileno())
authorized.chmod(0o600)
print('Dedicated forced-command key authorized. Existing key lines preserved. Shell/PTY/forwarding unavailable for this key.')
