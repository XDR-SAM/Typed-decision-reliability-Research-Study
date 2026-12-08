"""Permanent-artifact release boundaries, using small synthetic file fixtures."""
import hashlib,io,json,sqlite3,tempfile,unittest
from pathlib import Path
from unittest.mock import patch,MagicMock
from types import SimpleNamespace
from checkpoint_store import CheckpointStore,REQUIRED
import selected_store

RUN='debt_collection__laya_ce__17'


class SelectedArtifactSafetyTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.base=Path(self.tmp.name);(self.base/'secrets').mkdir()
        self.root=self.base/'store';self.selected=self.base/'selected';self.selected.mkdir()
        self.identity={'experiment':{'protocol_id':'cfpb-neural-v1'},'initial_encoder_sha256':'synthetic_test_only'}
        self.history=[]
        self.path_patch=patch('selected_store.SELECTED',self.selected);self.path_patch.start()
        self.store_patch=patch('selected_store.CheckpointStore',side_effect=lambda:CheckpointStore(self.root,test_only=True));self.store_patch.start()
        archive=MagicMock();archive.db.execute.side_effect=lambda sql,*args:SimpleNamespace(fetchone=lambda:[0] if 'SUM(size)' in sql else None)
        self.archive_patch=patch('selected_store.ArchiveStore',return_value=archive);self.archive_patch.start()
        self.capacity=patch('selected_store.CAPACITY',0);self.capacity.start()
    def tearDown(self):
        for p in [self.capacity,self.archive_patch,self.store_patch,self.path_patch]:p.stop()
        self.tmp.cleanup()
    def epoch(self,epoch):
        self.history.append({'epoch':epoch,'role':'validation','macro_f1':epoch/10,'nll':1.0})
        store=CheckpointStore(self.root,test_only=True);gen=f'epoch_{epoch}_'+str(epoch)*16
        data={'latest.pt':f'synthetic resume state {epoch}'.encode(),'best.pt':f'synthetic selected state {epoch}'.encode(),
              'selection_history.json':json.dumps(self.history).encode(),'resume_identity.json':json.dumps(self.identity).encode(),
              'initialization.json':b'{"encoder_sha256":"synthetic_test_only"}','environment_freeze.txt':b'test_only==1\n'}
        files={n:store.put(RUN,gen,n,len(v),hashlib.sha256(v).hexdigest(),io.BytesIO(v)) for n,v in data.items()}
        manifest={'run_id':RUN,'generation':gen,'protocol_id':'cfpb-neural-v1','epoch':epoch,'resume_identity':self.identity,'files':files}
        store.commit(RUN,gen,manifest);store.close();return manifest
    def test_unfinished_run_never_releases_resumable_states(self):
        manifest=self.epoch(0)
        with self.assertRaises(RuntimeError):selected_store.finalize(self.base,RUN,{'research_complete':False})
        self.assertTrue((self.root/RUN/manifest['generation']/'latest.pt').exists())
    def test_four_epoch_release_requires_permanent_verified_selected_weights(self):
        for e in range(4):manifest=self.epoch(e)
        result={'research_complete':True,'completion':{'complete':True,'selection':self.history[-1]},'best_checkpoint_epoch':3}
        record=selected_store.finalize(self.base,RUN,result)
        self.assertEqual(record['storage'],'research_volume');self.assertTrue(Path(record['path']).is_file())
        self.assertFalse((self.root/RUN/manifest['generation']/'latest.pt').exists())
        self.assertTrue((self.root/RUN/manifest['generation']/'COMMITTED.json').exists())
        self.assertEqual(selected_store.finalize(self.base,RUN,{}),record)
    def test_wrong_historical_selection_keeps_all_full_states(self):
        for e in range(4):manifest=self.epoch(e)
        with self.assertRaises(RuntimeError):selected_store.finalize(self.base,RUN,{'research_complete':True,
                'completion':{'complete':True,'selection':self.history[0]},'best_checkpoint_epoch':0})
        self.assertTrue((self.root/RUN/manifest['generation']/'latest.pt').exists())
    def test_retention_keeps_two_verified_generations(self):
        manifests=[self.epoch(e) for e in range(3)]
        store=CheckpointStore(self.root,test_only=True)
        removed=store.prune_superseded(RUN);store.close()
        self.assertEqual(removed,[])  # Third commit already applied automatic retention.
        self.assertFalse((self.root/RUN/manifests[0]['generation']).exists())
        self.assertTrue((self.root/RUN/manifests[1]['generation']/'latest.pt').exists())
        self.assertTrue((self.root/RUN/manifests[2]['generation']/'latest.pt').exists())


if __name__=='__main__':unittest.main()
