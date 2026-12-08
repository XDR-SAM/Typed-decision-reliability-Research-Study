"""Kill only the dedicated controller; verify automatic recovery and durable queue."""
import hashlib
import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path


def systemctl(*args):
    return subprocess.check_output(['systemctl', *args], text=True).strip()


def snapshot(base):
    with sqlite3.connect(base/'job_state.sqlite') as db:
        rows = db.execute('SELECT run_id,priority,specification '
                          'FROM jobs ORDER BY priority').fetchall()
        integrity = db.execute('PRAGMA integrity_check').fetchone()[0]
        gpu_rows=db.execute('SELECT job_id,run_id,version FROM gpu_jobs ORDER BY created_at').fetchall()
    return {'queue_sha256': hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
            'job_count': len(rows), 'database_integrity': integrity,'recorded_gpu_versions':gpu_rows}


base = Path(sys.argv[1]).resolve()
service = 'cfpb-research-controller.service'
before = snapshot(base)
before_pid = int(systemctl('show', service, '-p', 'MainPID', '--value'))
assert before_pid > 0
subprocess.run(['sudo', '-n', 'systemctl', 'kill', '--kill-who=main', '--signal=SIGKILL', service], check=True)
deadline = time.monotonic()+55
while time.monotonic() < deadline:
    time.sleep(1)
    pid = int(systemctl('show', service, '-p', 'MainPID', '--value'))
    if pid and pid != before_pid and systemctl('is-active', service) == 'active':
        break
else:
    raise RuntimeError('Dedicated service failed to restart within 55 seconds')
after = snapshot(base)
assert before['queue_sha256']==after['queue_sha256']
assert all(row in after['recorded_gpu_versions'] for row in before['recorded_gpu_versions'])
assert len(after['recorded_gpu_versions'])==len({row[0] for row in after['recorded_gpu_versions']})
assert after['job_count'] == 21 and after['database_integrity'] == 'ok'
result = {'passed': True, 'test': 'SIGKILL dedicated controller main process; automatic systemd restart',
          'old_pid': before_pid, 'new_pid': pid, 'before': before, 'after': after,
          'enabled_at_boot': systemctl('is-enabled', service),
          'automatic_restarts': int(systemctl('show', service, '-p', 'NRestarts', '--value')),
          'tested_at_unix': time.time(), 'GPU_workflow_verified': False}
(base/'evidence/restart_verification.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result, indent=2))
