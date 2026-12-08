"""Safety-critical no-duplicate submission, quota waiting and pause gates."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch,MagicMock
from types import SimpleNamespace
from controller import open_database
from gpu_manager import database,submit,monitor,save_record


class QueueSafetyTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.base=Path(self.tmp.name)
        open_database(self.base).close();self.db=database(self.base)
        (self.base/'transport_probe_run.json').write_text('{"state":"verified"}')
        (self.base/'code').mkdir();(self.base/'secrets').mkdir()
        for name in ['checkpoint_client.py','gpu_segment.py','kaggle_gpu_worker.py']:(self.base/'code'/name).write_text('pass\n')
        (self.base/'secrets/transfer_known_hosts').write_text('pinned-host')
        self.db.execute("INSERT OR REPLACE INTO settings VALUES('execution_mode','commissioning')");self.db.commit()
        self.store=MagicMock();self.store.latest.return_value=None
        self.disk=patch('gpu_manager.shutil.disk_usage',return_value=SimpleNamespace(free=100*1024**3));self.disk.start()
    def tearDown(self):self.disk.stop();self.db.close();self.tmp.cleanup()
    def mocks(self,cli_result=(0,'Kernel version 77 successfully pushed')):
        return [patch('gpu_manager.CheckpointStore',return_value=self.store),
                patch('gpu_manager.require_window',return_value={'remaining_hours':10}),
                patch('gpu_manager.cli',return_value=cli_result)]
    def test_recorded_active_submission_cannot_be_submitted_twice(self):
        a,b,c=self.mocks()
        with a,b,c as call:
            submit(self.base,self.db);submit(self.base,self.db)
            self.assertEqual(call.call_count,1)
        self.assertEqual(self.db.execute('SELECT count(*) FROM gpu_jobs').fetchone()[0],1)
    def test_uncertain_submission_pauses_without_network_retry(self):
        a,b,c=self.mocks((-1,'Connection interrupted'))
        with a,b,c as call:
            submit(self.base,self.db);submit(self.base,self.db)
            self.assertEqual(call.call_count,1)
        self.assertEqual(self.db.execute('SELECT state FROM jobs WHERE priority=0').fetchone()[0],'paused')
        self.assertIsNotNone(self.db.execute("SELECT value FROM settings WHERE key='workflow_hold'").fetchone())
    def test_crash_during_submission_holds_every_later_experiment(self):
        a,b,c=self.mocks()
        with a,b,c:submit(self.base,self.db)
        row=self.db.execute('SELECT * FROM gpu_jobs').fetchone()
        with self.db:self.db.execute("UPDATE gpu_jobs SET state='submitting' WHERE job_id=?",(row['job_id'],))
        row=self.db.execute('SELECT * FROM gpu_jobs').fetchone()
        with patch('gpu_manager.cli') as call:monitor(self.base,self.db,row);call.assert_not_called()
        self.assertIsNotNone(self.db.execute("SELECT value FROM settings WHERE key='workflow_hold'").fetchone())
    def test_quota_exhaustion_waits_then_uses_fresh_replenished_balance(self):
        a,b,c=self.mocks()
        with a,c as call:
            with patch('gpu_manager.require_window',side_effect=RuntimeError('Insufficient quota')):
                submit(self.base,self.db)
            self.assertEqual(call.call_count,0)
            self.assertEqual(self.db.execute('SELECT state FROM jobs WHERE priority=0').fetchone()[0],'quota_wait')
            with b:submit(self.base,self.db)
            self.assertEqual(call.call_count,1)
    def test_full_matrix_cannot_activate_before_actual_training_resume_proof(self):
        self.db.execute("UPDATE settings SET value='full_study' WHERE key='execution_mode'");self.db.commit()
        with patch('gpu_manager.cli') as call:submit(self.base,self.db);call.assert_not_called()
    def test_commissioning_stops_after_two_real_epochs(self):
        self.store.latest.return_value={'epoch':1,'files':{}}
        a,b,c=self.mocks()
        with a,b,c as call:submit(self.base,self.db);call.assert_not_called()
    def test_workflow_hold_blocks_new_gpu_jobs(self):
        self.db.execute("INSERT INTO settings VALUES('workflow_hold','integrity investigation')");self.db.commit()
        with patch('gpu_manager.cli') as call:submit(self.base,self.db);call.assert_not_called()

    def test_terminal_job_and_experiment_state_commit_as_one_transaction(self):
        a,b,c=self.mocks()
        with a,b,c:submit(self.base,self.db)
        row=self.db.execute('SELECT * FROM gpu_jobs').fetchone();record=json.loads(row['record'])
        def interrupted(connection):
            connection.execute("UPDATE jobs SET state='resumable' WHERE priority=0")
            raise RuntimeError('Simulated crash before transaction commit')
        with self.assertRaises(RuntimeError):save_record(self.db,record,'verified_segment',mutate=interrupted)
        self.assertEqual(self.db.execute('SELECT state FROM gpu_jobs').fetchone()[0],'submitted')
        self.assertEqual(self.db.execute('SELECT state FROM jobs WHERE priority=0').fetchone()[0],'submitted')

    def test_full_mode_batches_epochs_within_fresh_quota_without_changing_experiment(self):
        with self.db:
            self.db.execute("UPDATE settings SET value='full_study' WHERE key='execution_mode'")
            self.db.execute("INSERT INTO settings VALUES('checkpoint_training_resume_verified','true')")
        original=self.db.execute('SELECT specification FROM jobs WHERE priority=0').fetchone()[0]
        a,b,c=self.mocks()
        with a,b,c:submit(self.base,self.db)
        record=json.loads(self.db.execute('SELECT record FROM gpu_jobs').fetchone()[0])
        self.assertEqual(record['job']['window_hours'],6)
        self.assertEqual(record['job']['segment_epoch_limit'],4)
        self.assertEqual(self.db.execute('SELECT specification FROM jobs WHERE priority=0').fetchone()[0],original)

    def test_root_disk_shortage_holds_new_jobs_before_network_mutation(self):
        with patch('gpu_manager.shutil.disk_usage',return_value=SimpleNamespace(free=512*1024**2)),patch('gpu_manager.cli') as call:
            submit(self.base,self.db);call.assert_not_called()
        self.assertIsNotNone(self.db.execute("SELECT value FROM settings WHERE key='workflow_hold'").fetchone())


if __name__=='__main__':unittest.main()
