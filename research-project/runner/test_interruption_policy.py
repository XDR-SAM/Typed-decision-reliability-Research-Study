"""Missing unfinished outputs cannot prevent supported quota/timeout recovery."""
import unittest
from interruption_policy import classify


class InterruptionPolicyTests(unittest.TestCase):
    def setUp(self):self.record={'submitted_at':100,'job':{'window_hours':3}}
    def test_quota_exhaustion_and_issued_timeout_recover_without_saved_outputs(self):
        self.assertTrue(classify(self.record,'',remaining_hours=0,quota_fresh=True,now=200)[0])
        self.assertTrue(classify(self.record,'',now=100+3*3600)[0])
        self.assertFalse(classify(self.record,'',remaining_hours=0,quota_fresh=False,now=200)[0])
    def test_scientific_errors_and_pretraining_gates_pause_even_near_timeout(self):
        self.assertFalse(classify(self.record,'Nonfinite training loss',now=20000)[0])
        self.assertFalse(classify(self.record,'SHA256 mismatch',remaining_hours=0,quota_fresh=True,now=20000)[0])
        self.assertFalse(classify(self.record,'',now=20000,stage='frozen_environment')[0])


if __name__=='__main__':unittest.main()
