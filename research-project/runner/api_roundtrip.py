"""Bounded, CPU-only API commissioning probe; never runs the research trainer."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from kaggle_probe import clean
from deployment_settings import KAGGLE_OWNER


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def cli(base, *arguments):
    env = os.environ.copy()
    for line in (base/'secrets/kaggle.env').read_text().splitlines():
        if line and not line.startswith('#'):
            key, value = line.split('=', 1)
            env[key] = value.strip()
            os.environ[key] = value.strip()
    try:
        result = subprocess.run([str(Path(sys.executable).with_name('kaggle')), *arguments],
                                capture_output=True, text=True, env=env, timeout=90)
        return result.returncode, clean(result.stdout+result.stderr)
    except Exception as exc:
        return -1, clean(str(exc))


def submit(base):
    state_path = base/'commissioning_probe.json'
    if state_path.exists():
        raise RuntimeError('Probe already recorded. Reconcile it; never blindly resubmit.')
    folder = base/'commissioning_source'
    folder.mkdir(exist_ok=True)
    ref = f'{KAGGLE_OWNER}/cfpb-controller-api-probe-20261118'
    payload = {'probe': 'cfpb-controller-20261118', 'gpu': False,
               'research_training_executed': False, 'message': 'Background submission and output retrieval only.'}
    content = json.dumps(payload, sort_keys=True)+'\n'
    source = "from pathlib import Path\nPath('/kaggle/working/controller_probe.json').write_text("+repr(content)+")\nprint('CFPB_CONTROLLER_API_PROBE_OK')\n"
    (folder/'probe.py').write_text(source)
    (folder/'kernel-metadata.json').write_text(json.dumps({
        'id': ref, 'title': 'CFPB controller API probe 20261118', 'code_file': 'probe.py',
        'language': 'python', 'kernel_type': 'script', 'is_private': True,
        'enable_gpu': False, 'enable_internet': False, 'dataset_sources': [],
        'competition_sources': [], 'kernel_sources': [], 'model_sources': []}, indent=2))
    state = {'kernel_ref': ref, 'state': 'submitting', 'submitted_at': time.time(), 'failures': 0,
             'next_attempt': 0, 'expected_sha256': hashlib.sha256(content.encode()).hexdigest(),
             'expected_source_sha256': hashlib.sha256(source.encode()).hexdigest(), 'accelerator': 'CPU',
             'scientific_run': False, 'version': None}
    # Persist intent before network I/O. A crash here requires reconciliation, never a second push.
    write_json(state_path, state)
    code, output = cli(base, 'kernels', 'push', '-p', str(folder), '--timeout', '120')
    version_match = re.search(r'Kernel version (\d+)', output)
    state.update(state='submitted' if code == 0 else 'submission_uncertain_paused',
                 submit_output=output, submit_exit_code=code,
                 version=int(version_match[1]) if version_match else None)
    write_json(state_path, state)
    print(json.dumps(state, indent=2))


def monitor(base):
    state_path = base/'commissioning_probe.json'
    if not state_path.exists():
        return
    state = json.loads(state_path.read_text())
    if state['state'] in ['verified', 'failed_paused', 'submission_uncertain_paused', 'submitting']:
        return
    if time.time() < state['next_attempt']:
        return
    if time.time()-state['submitted_at'] > 1800:
        state.update(state='failed_paused', failure='CPU API probe exceeded 30 minute deadline')
        write_json(state_path, state)
        return
    code, output = cli(base, 'kernels', 'status', state['kernel_ref'])
    state.update(last_status_at=time.time(), status_output=output)
    if code:
        state['failures'] += 1
        state.update(state='failed_paused' if state['failures'] >= 5 else 'submitted',
                     next_attempt=time.time()+min(600, 30*2**(state['failures']-1)))
    elif 'COMPLETE' in output.upper():
        target = base/'evidence/api_probe_output'
        target.mkdir(parents=True, exist_ok=True)
        code, output = cli(base, 'kernels', 'output', state['kernel_ref'], '-p', str(target),
                           '--file-pattern', '^controller_probe[.]json$')
        artifact = target/'controller_probe.json'
        actual = hashlib.sha256(artifact.read_bytes()).hexdigest() if artifact.exists() else None
        state.update(download_exit_code=code, download_output=output, actual_sha256=actual,
                     state='verified' if code == 0 and actual == state['expected_sha256'] else 'failed_paused')
    elif any(word in output.upper() for word in ['ERROR', 'CANCEL', 'FAILED']):
        state.update(state='failed_paused')
    else:
        state.update(state='running', next_attempt=time.time()+60)
    write_json(state_path, state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    if args.submit:
        submit(args.base.resolve())
    else:
        monitor(args.base.resolve())
