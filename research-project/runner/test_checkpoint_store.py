"""Test power-loss boundaries, corrupt uploads, identity guards and prior generations."""
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from checkpoint_store import CheckpointStore,REQUIRED


class CheckpointSafetyTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.store=CheckpointStore(Path(self.temp.name),test_only=True)
    def tearDown(self):
        self.store.close();self.temp.cleanup()
    def generation(self,suffix):
        gen='probe_'+suffix*16
        files={}
        for name in REQUIRED:
            data=(name+suffix).encode()
            files[name]=self.store.put('transport_probe',gen,name,len(data),hashlib.sha256(data).hexdigest(),io.BytesIO(data))
        return gen,{'run_id':'transport_probe','generation':gen,'protocol_id':'cfpb-neural-v1','epoch':0,
                    'resume_identity':{'probe_only':True},'files':files}
    def test_truncated_upload_does_not_replace_committed_epoch(self):
        gen,m=self.generation('a');self.store.commit('transport_probe',gen,m)
        data=b'complete checkpoint'
        with self.assertRaises(RuntimeError):
            self.store.put('transport_probe','probe_'+'b'*16,'latest.pt',len(data),hashlib.sha256(data).hexdigest(),io.BytesIO(b'partial'))
        self.assertEqual(self.store.latest('transport_probe')['generation'],gen)
    def test_bad_hash_cannot_commit(self):
        with self.assertRaises(RuntimeError):
            self.store.put('transport_probe','probe_'+'c'*16,'latest.pt',3,'0'*64,io.BytesIO(b'abc'))
        self.assertIsNone(self.store.latest('transport_probe'))
    def test_previous_generation_remains_after_new_commit(self):
        a,ma=self.generation('a');self.store.commit('transport_probe',a,ma)
        b,mb=self.generation('b');self.store.commit('transport_probe',b,mb)
        prior=json.loads((self.store.root/'transport_probe/PREVIOUS.json').read_text())
        self.assertEqual(prior['generation'],a)
        self.assertEqual(self.store.latest('transport_probe')['generation'],b)
        self.assertTrue((self.store.root/'transport_probe'/a/'latest.pt').is_file())
    def test_corruption_pauses_instead_of_silently_restarting_training(self):
        gen,m=self.generation('d');self.store.commit('transport_probe',gen,m)
        (self.store.root/'transport_probe'/gen/'latest.pt').write_bytes(b'corrupt')
        with self.assertRaises(RuntimeError):self.store.latest('transport_probe')
    def test_paths_and_uncommitted_downloads_are_rejected(self):
        with self.assertRaises(ValueError):self.store.folder('../code','probe_'+'a'*16)
        with self.assertRaises(ValueError):self.store.get('transport_probe','probe_'+'e'*16,'latest.pt')
    def test_committed_files_cannot_be_overwritten(self):
        gen,m=self.generation('f');self.store.commit('transport_probe',gen,m)
        with self.assertRaises(RuntimeError):
            self.store.put('transport_probe',gen,'best.pt',3,hashlib.sha256(b'abc').hexdigest(),io.BytesIO(b'abc'))


if __name__=='__main__':unittest.main()
