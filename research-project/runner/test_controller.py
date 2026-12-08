"""Safety-critical state invariants, executable on the ARM64 Linux controller."""
import json
import multiprocessing
import os
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path

from controller import open_database, report,accept_after_resume,probe_auth
from inventory import matrix


def crash_in_transaction(base):
    db = open_database(Path(base))
    db.execute("UPDATE jobs SET state='submitting' WHERE priority=0")
    os._exit(17)  # Leave the transaction uncommitted, as a killed controller would.


class ControllerSafetyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        (self.base/'final_research_bundle').mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def test_crash_rolls_back_submission_intent_and_keeps_fixed_queue(self):
        db = open_database(self.base)
        original = list(db.execute('SELECT run_id,specification FROM jobs ORDER BY priority'))
        db.close()
        proc = multiprocessing.Process(target=crash_in_transaction, args=(str(self.base),))
        proc.start()
        proc.join(15)
        self.assertEqual(proc.exitcode, 17)
        db = open_database(self.base)
        self.assertEqual([tuple(r) for r in db.execute('SELECT run_id,specification FROM jobs ORDER BY priority')],
                         [tuple(r) for r in original])
        self.assertEqual(db.execute("SELECT COUNT(*) FROM jobs WHERE state!='blocked'").fetchone()[0], 0)
        self.assertEqual(db.execute('PRAGMA integrity_check').fetchone()[0], 'ok')
        db.close()

    def test_database_forbids_two_live_gpu_jobs(self):
        db = open_database(self.base)
        with db:
            db.execute("UPDATE jobs SET state='submitted' WHERE priority=0")
        with self.assertRaises(sqlite3.IntegrityError):
            with db:
                db.execute("UPDATE jobs SET state='running' WHERE priority=1")
        db.close()

    def test_uncommissioned_workflow_cannot_be_reported_as_ready(self):
        db = open_database(self.base)
        state = report(db, self.base)
        self.assertFalse(state['safe_to_shut_down_for_unattended_research'])
        self.assertEqual(state['workflow_state'], 'paused')
        self.assertEqual(state['total'], 21)
        self.assertIsNone(state['latest_successful_checkpoint'])
        db.close()

    def test_no_completed_runs_invented_and_no_credit_rlcd_added(self):
        runs = list(matrix())
        self.assertEqual(len({r['run_id'] for r in runs}), 21)
        self.assertEqual(sum(r['domain'] == 'debt_collection' for r in runs), 12)
        self.assertEqual(sum(r['domain'] == 'credit_card' for r in runs), 9)
        self.assertTrue(all(r['seed'] in [17, 43, 101] and r['epochs'] == 4 for r in runs))

    def test_auto_acceptance_cannot_run_before_actual_training_resume_proof(self):
        db=open_database(self.base)
        with db:db.execute("INSERT INTO settings VALUES('execution_mode','commissioning')")
        with patch('controller.subprocess.run') as run:
            accept_after_resume(db,self.base);run.assert_not_called()
        db.close()

    def test_auto_acceptance_has_one_recorded_attempt_and_no_unbounded_restart(self):
        db=open_database(self.base)
        with db:
            db.execute("INSERT INTO settings VALUES('execution_mode','commissioning')")
            db.execute("INSERT INTO settings VALUES('checkpoint_training_resume_verified','true')")
        with patch('controller.subprocess.run',return_value=SimpleNamespace(returncode=0,stdout='',stderr='')) as run:
            accept_after_resume(db,self.base);accept_after_resume(db,self.base)
            self.assertEqual(run.call_count,1)
        db.close()

    def test_repeated_interrupted_acceptance_pauses_after_three_attempts(self):
        db=open_database(self.base)
        with db:
            for key,value in [('execution_mode','commissioning'),('checkpoint_training_resume_verified','true'),('auto_acceptance_attempt_count','3')]:
                db.execute('INSERT INTO settings VALUES(?,?)',(key,value))
        with patch('controller.subprocess.run') as run:
            accept_after_resume(db,self.base);run.assert_not_called()
        self.assertIsNotNone(db.execute("SELECT value FROM settings WHERE key='workflow_hold'").fetchone())
        db.close()

    def authentication_fixture(self,detail):
        secret=self.base/'secrets/kaggle.env';secret.parent.mkdir();secret.write_text('fixture_only=true\n')
        db=open_database(self.base)
        with db:
            db.execute("INSERT INTO settings VALUES('auth_credential_mtime',?)",(str(secret.stat().st_mtime_ns),))
            db.execute('INSERT INTO probes VALUES(?,?,?,?,?,?)',('kaggle_auth','paused',5,0,'test',detail))
        return db

    def test_transient_auth_probe_can_recover_after_its_quiet_period(self):
        db=self.authentication_fixture('Network unavailable')
        with patch('controller.subprocess.run',return_value=SimpleNamespace(returncode=0,stdout='COMPLETE',stderr='')) as run:
            probe_auth(db,self.base);self.assertEqual(run.call_count,1)
        self.assertEqual(db.execute("SELECT state FROM probes WHERE name='kaggle_auth'").fetchone()[0],'verified');db.close()

    def test_permanent_auth_probe_does_not_retry_unchanged_credentials(self):
        db=self.authentication_fixture('HTTP 401 unauthorized')
        with patch('controller.subprocess.run') as run:probe_auth(db,self.base);run.assert_not_called()
        db.close()


if __name__ == '__main__':
    unittest.main()
