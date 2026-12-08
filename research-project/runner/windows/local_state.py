"""Small durable-file helpers shared by the PC workers and dashboard."""

import hashlib
import json
import os
from pathlib import Path
import time


SOURCE = Path(__file__).resolve().parent
PROJECT = SOURCE.parents[1]
ROOT = PROJECT/'research/execution/runtime/local-rtx2060'
REFERENCE = 'debt_collection__laya_ce__17'
BUNDLE = ROOT/'paper-results'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_status(path):
    try:
        value = read_json(path)
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def write_json(path, value):
    temporary = path.with_name(path.name+'.part')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    for attempt in range(5):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05 * (attempt+1))


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def sync_file(path):
    with path.open('r+b') as stream:
        os.fsync(stream.fileno())


def keep_damaged(path):
    path.replace(path.with_name(f'{path.name}.damaged-{time.time_ns()}'))


def run_output(run, root=ROOT):
    domain, model, seed = run.split('__')
    return root/'outputs/neural'/domain/model/f'seed_{seed}'
