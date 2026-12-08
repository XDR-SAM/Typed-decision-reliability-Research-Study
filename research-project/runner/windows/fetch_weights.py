"""Read-only, byte-resumable copies of the study's verified weights to this PC."""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time


from local_state import ROOT, REFERENCE, keep_damaged, read_json, read_status, sha256, write_json


SAVE_BYTES = 16 * 1024**2
REMOTE = r"""
import json, shutil, sys
from pathlib import Path
from urllib.parse import quote, urlsplit
import requests

run, start = sys.argv[1], int(sys.argv[2])
base = Path.home()/'cfpb-laya-runner'
item = json.loads((base/'selected_runs.json').read_text())[run]
if not 0 <= start < item['bytes']:
    raise SystemExit('Invalid checkpoint offset')
if item['storage'] == 'research_volume':
    path = Path('/mnt/cfpb-research/selected')/run/'best.pt'
    if path.is_symlink() or str(path) != item['path'] or path.stat().st_size != item['bytes']:
        raise SystemExit('VPS checkpoint differs from catalog')
    with path.open('rb') as stream:
        stream.seek(start)
        shutil.copyfileobj(stream, sys.stdout.buffer, 1024**2)
else:
    cfg = json.loads((base/'secrets/oracle_archive.json').read_text())
    url = urlsplit(cfg['par_url'])
    ref = item['archive']['object_key']
    if url.scheme != 'https' or not url.hostname.endswith('.oraclecloud.com') or not ref.startswith('cfpb-neural-v1/sha256/'):
        raise SystemExit('Invalid recorded archive reference')
    headers = {'Range': f'bytes={start}-'} if start else {}
    try:
        with requests.get(cfg['par_url']+quote(ref, safe='/'), headers=headers, timeout=(20, 120), allow_redirects=False, stream=True) as response:
            if start:
                expected = f'bytes {start}-{item["bytes"]-1}/{item["bytes"]}'
                if response.status_code != 206 or response.headers.get('Content-Range') != expected:
                    raise RuntimeError('Archive range could not be verified')
            elif response.status_code != 200:
                raise RuntimeError(f'Archive returned HTTP {response.status_code}')
            for block in response.iter_content(1024**2):
                sys.stdout.buffer.write(block)
    except requests.RequestException:
        raise SystemExit('Oracle checkpoint transfer interrupted') from None
"""
METADATA = r"""
import base64, json
from pathlib import Path

base = Path.home()/'cfpb-laya-runner'
catalog = json.loads((base/'selected_runs.json').read_text())
root = Path('/mnt/cfpb-research/selected')
results = {}
for run, record in catalog.items():
    results[run] = {}
    for name, item in record['metadata'].items():
        path = root/run/name
        if path != Path(item['path']) or path.is_symlink() or path.stat().st_size != item['bytes']:
            raise SystemExit(f'Selected metadata differs from catalog: {run}/{name}')
        results[run][name] = base64.b64encode(path.read_bytes()).decode()
print(json.dumps(results))
"""


def vps_command(script, arguments=''):
    source = base64.b64encode(script.encode()).decode()
    config = read_json(ROOT/'transfer-config.json')
    target = config['ssh_target']
    if not re.fullmatch(r'[A-Za-z0-9_.-]+@[A-Za-z0-9.-]+', target):
        raise ValueError('Set ssh_target to user@host in transfer-config.json')
    key = Path(os.path.expandvars(config['identity_file'])).expanduser()
    command = f'''~/cfpb-laya-runner/runtime/bin/python -B -c 'import base64;exec(base64.b64decode("{source}"))' {arguments}'''
    return ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
            '-o', 'ConnectTimeout=10', '-i', str(key), target, command]


def transfer_metadata(catalog):
    files = json.loads(subprocess.check_output(vps_command(METADATA), timeout=120))
    for run, record in catalog.items():
        folder = ROOT/'metadata'/run
        folder.mkdir(parents=True, exist_ok=True)
        for name, info in record['metadata'].items():
            content = base64.b64decode(files[run][name], validate=True)
            if len(content) != info['bytes'] or hashlib.sha256(content).hexdigest() != info['sha256']:
                raise RuntimeError(f'Training metadata integrity mismatch: {run}/{name}')
            target = folder/name
            temporary = target.with_suffix(target.suffix+'.part')
            temporary.write_bytes(content)
            temporary.replace(target)
    print(f'VERIFIED METADATA FOR {len(catalog)} TRAINED RUNS', flush=True)


def transfer(run, record):
    if not re.fullmatch(r'[a-z0-9_]+', run):
        raise ValueError('Invalid run identifier')
    target = ROOT/'weights'/run/'best.pt'
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.stat().st_size == record['bytes'] and sha256(target) == record['sha256']:
            print(f'VERIFIED EXISTING {run}', flush=True)
            return
        keep_damaged(target)
        print(f'RECOVERING DAMAGED WEIGHT {run}', flush=True)
    partial = target.with_suffix('.pt.part')
    receipt = target.with_suffix('.download.json')
    for checksum_attempt in range(2):
        offset = resume_offset(partial, receipt, record)
        for attempt in range(5):
            if offset == record['bytes']:
                break
            offset = download(run, record, partial, receipt, offset)
            if offset < record['bytes'] and attempt < 4:
                time.sleep(10 * (attempt+1))
        if offset != record['bytes']:
            raise RuntimeError(f'Incomplete download for {run}. The saved offset is ready for retry.')
        if sha256(partial) == record['sha256']:
            partial.replace(target)
            receipt.unlink(missing_ok=True)
            print(f'VERIFIED {run} {record["bytes"]} bytes', flush=True)
            return
        keep_damaged(partial)
        receipt.unlink(missing_ok=True)
        if checksum_attempt == 0:
            print(f'CHECKSUM MISMATCH {run}; downloading this weight again', flush=True)
    raise RuntimeError(f'Repeated checksum mismatch for {run}.')


def resume_offset(partial, receipt, record):
    if not partial.exists():
        return 0
    saved = read_status(receipt)
    size = partial.stat().st_size
    if not receipt.exists():
        # Preserve an older transfer that started before byte receipts existed.
        offset = min(size, record['bytes'])
    elif saved.get('sha256') == record['sha256'] and isinstance(saved.get('bytes'), int):
        offset = max(0, min(size, saved['bytes'], record['bytes']))
    else:
        offset = 0
    with partial.open('r+b') as stream:
        stream.truncate(offset)
        save_offset(stream, receipt, record, offset)
    return offset


def save_offset(stream, receipt, record, total):
    stream.flush()
    os.fsync(stream.fileno())
    write_json(receipt, {'bytes': total, 'sha256': record['sha256']})


def download(run, record, partial, receipt, offset):
    print(f'DOWNLOADING {run} {offset}/{record["bytes"]} bytes from {record["storage"]}', flush=True)
    start = time.monotonic()
    total = offset
    next_save = offset + SAVE_BYTES
    next_log = offset + 64*1024**2
    with partial.open('ab') as stream:
        save_offset(stream, receipt, record, offset)
        with subprocess.Popen(vps_command(REMOTE, f'{run} {offset}'),
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE) as process:
            for block in iter(lambda: process.stdout.read(256*1024), b''):
                if total + len(block) > record['bytes']:
                    process.kill()
                    raise RuntimeError(f'Unexpected excess data for {run}')
                stream.write(block)
                total += len(block)
                if total >= next_save:
                    save_offset(stream, receipt, record, total)
                    next_save = total + SAVE_BYTES
                if total >= next_log:
                    print(f'PROGRESS {run} {total}/{record["bytes"]}', flush=True)
                    next_log += 64*1024**2
        save_offset(stream, receipt, record, total)
    print(f'TRANSFERRED {run} {total-offset} bytes in {time.monotonic()-start:.1f}s', flush=True)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='append', help='Download only this run; repeat as needed')
    parser.add_argument('--metadata-only', action='store_true')
    args = parser.parse_args()
    catalog = json.loads((ROOT/'selected_runs.json').read_text())
    if args.metadata_only:
        transfer_metadata(catalog)
        return
    ordered = [REFERENCE, *sorted(n for n in catalog if n != REFERENCE)]
    for run in args.run or ordered:
        transfer(run, catalog[run])


if __name__ == '__main__':
    main()
