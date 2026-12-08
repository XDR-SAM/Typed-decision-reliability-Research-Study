"""Bounded, prefix-only Oracle archive. Secret URLs never appear in logs/manifests."""
import base64
import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

import requests

CAPACITY = 18*1024**3  # Below the account's observed 20-GiB free limit.


def digests(path):
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            sha.update(block)
            md5.update(block)
    return sha.hexdigest(), base64.b64encode(md5.digest()).decode()


class ArchiveStore:
    def __init__(self, base):
        self.base = Path(base)
        cfg = json.loads((self.base/'secrets/oracle_archive.json').read_text())
        self.url = cfg['par_url']
        self.prefix = cfg['prefix']
        split = urlsplit(self.url)
        if split.scheme != 'https' or not (split.hostname or '').endswith('.oraclecloud.com'):
            raise RuntimeError('Invalid archive host; no credentials transmitted')
        if self.prefix != 'cfpb-neural-v1/' or cfg['object_listing']:
            raise RuntimeError('Unexpected archive authorization scope')
        # Oracle prefix PAR URLs end at /o/; the object name still needs its prefix.
        if not split.path.endswith('/o/'):
            raise RuntimeError('Unexpected archive URL layout; stop before transmission')
        path = split.path.split('/')
        if len(path) != 9 or path[1] != 'p' or path[3] != 'n' or path[5] != 'b':
            raise RuntimeError('Expected an Oracle bucket PAR')
        self.bucket_uri = f'oci://{unquote(path[4])}/{unquote(path[6])}'
        self.db = sqlite3.connect(self.base/'archive_state.sqlite', timeout=30)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('CREATE TABLE IF NOT EXISTS archive_objects '
                        '(object_key TEXT PRIMARY KEY, sha256 TEXT NOT NULL, size INTEGER NOT NULL, '
                        'state TEXT NOT NULL, updated_at REAL NOT NULL)')
        self.db.commit()

    def _url(self, key):
        if not key.startswith(self.prefix) or '..' in key.split('/'):
            raise RuntimeError('Archive key outside approved prefix')
        return self.url+quote(key, safe='/')

    def _request(self, method, key, source=None, headers=None):
        # Only GET and PUT are approved; listing and deletion are not implemented.
        if method not in ['GET', 'PUT']:
            raise RuntimeError('Unsupported archive operation')
        for attempt in range(3):
            stream = Path(source).open('rb') if source else None
            try:
                response = requests.request(method, self._url(key), data=stream, headers=headers,
                                            timeout=(15, 180), allow_redirects=False, stream=True)
            except requests.RequestException:
                response = None
            finally:
                if stream:
                    stream.close()
            if response is not None and response.status_code in [200, 201, 204]:
                return response
            code = response.status_code if response is not None else None
            if response is not None:
                response.close()
            if code is not None and code < 500 and code != 429:
                raise RuntimeError(f'Archive request rejected with HTTP {code}; pause workflow')
            if attempt < 2:
                time.sleep(2**attempt)
        raise RuntimeError('Archive request failed after three bounded attempts; pause workflow')

    def upload_verified(self, source, label='best.pt'):
        source = Path(source)
        sha, md5 = digests(source)
        size = source.stat().st_size
        if label not in ['best.pt', 'probe.bin', 'manifest.json']:
            raise ValueError('Invalid archive label')
        key = f'{self.prefix}sha256/{sha}/{label}'
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            row = self.db.execute('SELECT sha256,size,state FROM archive_objects WHERE object_key=?', (key,)).fetchone()
            if row and (row[0] != sha or row[1] != size):
                raise RuntimeError('Archive identity collision; pause workflow')
            if row and row[2] == 'corrupt':
                raise RuntimeError('Previously corrupted archive object requires investigation')
            used = self.db.execute('SELECT COALESCE(SUM(size),0) FROM archive_objects').fetchone()[0]
            if not row and used+size > CAPACITY:
                raise RuntimeError('Research archive 18-GiB cap reached; keep selected weights on data volume')
            self.db.execute('INSERT OR IGNORE INTO archive_objects VALUES(?,?,?,?,?)',
                            (key, sha, size, 'reserved', time.time()))
        if not row or row[2] != 'verified':
            response = self._request('PUT', key, source, {'Content-Length': str(size), 'Content-MD5': md5,
                                                        'opc-meta-sha256': sha, 'Content-Type': 'application/octet-stream'})
            response.close()
        # An upload is never marked verified solely from a successful HTTP status.
        response = self._request('GET', key)
        actual, count = hashlib.sha256(), 0
        try:
            for block in response.iter_content(8*1024**2):
                count += len(block)
                if count > size:
                    break
                actual.update(block)
        except requests.RequestException:
            raise RuntimeError('Archive verification download interrupted; object remains unverified') from None
        finally:
            response.close()
        state = 'verified' if count == size and actual.hexdigest() == sha else 'corrupt'
        with self.db:
            self.db.execute('UPDATE archive_objects SET state=?,updated_at=? WHERE object_key=?',
                            (state, time.time(), key))
        if state != 'verified':
            raise RuntimeError('Archive SHA256 mismatch; pause workflow')
        return {'uri': f'{self.bucket_uri}/{key}',
                'object_key': key, 'bytes': size, 'sha256': sha, 'download_verified': True}

    def download_verified(self, record, destination):
        destination = Path(destination)
        temporary = destination.with_name(destination.name+'.part')
        if destination.exists():
            if destination.stat().st_size == record['bytes'] and digests(destination)[0] == record['sha256']:
                return destination
            raise RuntimeError('Existing destination disagrees with archive manifest; refusing overwrite')
        response = self._request('GET', record['object_key'])
        h, count = hashlib.sha256(), 0
        try:
            with temporary.open('wb') as stream:
                for block in response.iter_content(8*1024**2):
                    count += len(block)
                    if count > record['bytes']:
                        raise RuntimeError('Archive size exceeds manifest; pause workflow')
                    h.update(block)
                    stream.write(block)
                stream.flush()
                os.fsync(stream.fileno())
        except requests.RequestException:
            raise RuntimeError('Archive restore interrupted; partial destination is not committed') from None
        finally:
            response.close()
        if count != record['bytes'] or h.hexdigest() != record['sha256']:
            raise RuntimeError('Archive restore checksum mismatch; destination not committed')
        os.replace(temporary, destination)
        return destination


if __name__ == '__main__':
    import sys
    base = Path(sys.argv[1]).resolve()
    root = Path('/mnt/cfpb-research/tests')
    source = root/'archive_probe.bin'
    if not source.exists():
        with source.open('xb') as stream:
            stream.write(os.urandom(2*1024*1024)); stream.flush(); os.fsync(stream.fileno())
    store = ArchiveStore(base)
    record = store.upload_verified(source, 'probe.bin')
    restored = store.download_verified(record, root/'archive_probe_restored.bin')
    assert digests(source)[0] == digests(restored)[0]
    result = {'passed': True, 'operation': 'Oracle scoped PUT, full GET verification and restore',
              'artifact': record, 'object_listing_used': False, 'root_disk_used_for_large_assets': False,
              'actual_training_resume_verified': False, 'verified_at_unix': time.time()}
    (base/'evidence/archive_roundtrip.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
