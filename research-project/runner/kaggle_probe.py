"""Read-only Kaggle recovery audit. Never print credentials or raw exceptions."""
import contextlib
import io
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from deployment_settings import HISTORICAL_NOTEBOOK, KAGGLE_OWNER


def clean(value):
    text = str(value)
    for name, secret in os.environ.items():
        if any(word in name for word in ('TOKEN', 'SECRET', 'PASSWORD', 'KEY')) and len(secret) > 8:
            text = text.replace(secret, '[REDACTED]')
    return re.sub(r'KGAT_[A-Za-z0-9_-]+', '[REDACTED]', text)


def main():
    base = Path(sys.argv[1]).resolve()
    base.mkdir(parents=True, exist_ok=True)
    env_file = base / 'secrets/kaggle.env'
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if line and not line.startswith('#'):
                key, value = line.split('=', 1)
                os.environ[key] = value.strip()
    commands = {
        'kernels': ['kernels', 'list', '--user', KAGGLE_OWNER, '--page-size', '100', '--csv'],
        'status': ['kernels', 'status', HISTORICAL_NOTEBOOK],
        'files': ['kernels', 'files', HISTORICAL_NOTEBOOK],
        'version_1_files': ['kernels', 'files', HISTORICAL_NOTEBOOK+'/1'],
        'version_2_files': ['kernels', 'files', HISTORICAL_NOTEBOOK+'/2'],
        'pull': ['kernels', 'pull', HISTORICAL_NOTEBOOK,
                 '-p', str(base/'recovery/notebook'), '--metadata'],
        'push_help': ['kernels', 'push', '--help'],
        'output_help': ['kernels', 'output', '--help'],
    }
    result = {'checked_at_utc': datetime.now(timezone.utc).isoformat(), 'commands': {}}
    cli = str(Path(sys.executable).with_name('kaggle'))
    for name, args in commands.items():
        try:
            p = subprocess.run([cli, *args], capture_output=True, text=True, timeout=90)
            output = clean(p.stdout + p.stderr)
            # Error traces are kept sanitized in the audit; console uses a short summary.
            result['commands'][name] = {'exit_code': p.returncode, 'output': output}
            print(name, 'OK' if p.returncode == 0 else 'FAILED', output[-4000:] if p.returncode == 0 else output[-500:])
        except Exception as exc:
            result['commands'][name] = {'error': clean(exc)}
            print(name, 'FAILED', type(exc).__name__)
        if name == 'kernels' and result['commands'][name].get('exit_code') != 0:
            result['authentication'] = 'failed_or_unverified'
            break
    else:
        result['authentication'] = 'verified_by_authenticated_kernel_access'
    (base/'kaggle_audit.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
