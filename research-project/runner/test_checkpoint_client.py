"""End-to-end restore identity and bounded transport retry behavior."""
import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from checkpoint_client import CheckpointClient


class CheckpointClientSafetyTests(unittest.TestCase):
    def test_restore_response_must_match_independently_pinned_manifest(self):
        client=CheckpointClient('fixture-key','fixture-hosts',host='checkpoint.example.test')
        manifest={'generation':'epoch_0_'+'a'*16,'resume_identity':{'fixture':True},
                  'files':{'latest.pt':{'bytes':3,'sha256':'a'*64}}}
        with tempfile.TemporaryDirectory() as folder,patch.object(client,'latest',return_value=manifest),patch.object(client,'request',return_value={'bytes':3,'sha256':'b'*64}):
            with self.assertRaises(RuntimeError):client.restore('debt_collection__laya_ce__17',Path(folder),{'fixture':True})

    def test_permanent_integrity_rejection_is_not_retried(self):
        client=CheckpointClient('fixture-key','fixture-hosts',host='checkpoint.example.test')
        with patch.object(client,'_request_once',side_effect=RuntimeError('Checkpoint gateway paused request: checksum mismatch')) as request,patch('checkpoint_client.time.sleep'):
            with self.assertRaises(RuntimeError):client.request({'operation':'commit'})
            self.assertEqual(request.call_count,1)

    def test_transport_failure_has_three_bounded_attempts(self):
        client=CheckpointClient('fixture-key','fixture-hosts',host='checkpoint.example.test')
        with patch.object(client,'_request_once',side_effect=RuntimeError('Transport interrupted')) as request,patch('checkpoint_client.time.sleep') as sleep:
            with self.assertRaises(RuntimeError):client.request({'operation':'get'})
            self.assertEqual(request.call_count,3);self.assertEqual(sleep.call_count,2)


if __name__=='__main__':unittest.main()
