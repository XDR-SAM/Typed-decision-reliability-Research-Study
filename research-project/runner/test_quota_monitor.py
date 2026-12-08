"""Real quota response parsing and recovery gates, with simulated API responses."""
import json,os,tempfile,unittest
from datetime import datetime,timedelta,timezone
from pathlib import Path
from unittest.mock import patch
from quota_monitor import refresh,require_window


class QuotaSafetyTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.base=Path(self.tmp.name);(self.base/'secrets').mkdir()
        (self.base/'secrets/kaggle.env').write_text('fixture_only=true\n')
    def tearDown(self):self.tmp.cleanup()
    def response(self,remaining):
        return (0,json.dumps([{'resource':'GPU','remaining':str(remaining)+'h','used':str(30-remaining)+'h','total':'30h',
              'refreshAt':(datetime.now(timezone.utc)+timedelta(days=7)).isoformat()}]))
    def test_exhausted_then_replenished_quota_resumes_without_new_credentials(self):
        with patch('quota_monitor.cli',return_value=self.response(0)):
            with self.assertRaises(RuntimeError):require_window(self.base,3)
        with patch('quota_monitor.cli',return_value=self.response(30)):
            self.assertEqual(require_window(self.base,3)['remaining_hours'],30)
    def test_failed_refresh_cannot_authorize_using_previously_sufficient_quota(self):
        with patch('quota_monitor.cli',return_value=self.response(30)):refresh(self.base,force=True)
        with patch('quota_monitor.cli',return_value=(-1,'network unavailable')):
            with self.assertRaises(RuntimeError):require_window(self.base,3)
    def test_permanent_auth_failure_pauses_until_credential_changes(self):
        with patch('quota_monitor.cli',return_value=(1,'HTTP 401 unauthorized')):refresh(self.base,force=True)
        with patch('quota_monitor.cli',return_value=self.response(30)) as call:
            refresh(self.base,force=True);call.assert_not_called()
            p=self.base/'secrets/kaggle.env';os.utime(p,(p.stat().st_mtime+2,p.stat().st_mtime+2))
            self.assertEqual(require_window(self.base,3)['remaining_hours'],30)


if __name__=='__main__':unittest.main()
