"""Capacity planning must fit whole checkpoints, not fractional objects."""
import unittest
from storage_budget import plan,GIB


class StorageBudgetTests(unittest.TestCase):
    def test_measured_study_fits_with_both_reserves_and_three_generations(self):
        result=plan(1685267350,6738978060,51964748499)
        self.assertTrue(result['passed']);self.assertEqual(result['mandatory_free_reserve_bytes'],5*GIB)
        self.assertEqual(result['raw_predictions_and_analysis_reserve_bytes'],4*GIB)
        self.assertGreater(result['headroom_bytes'],3*GIB)
    def test_archive_capacity_only_counts_whole_selected_files(self):
        result=plan(1685267350,6738978060,51964748499)
        self.assertLessEqual(result['archive_whole_file_bytes'],18*GIB-4*1024**2)
        self.assertGreater(result['archive_whole_file_bytes']+result['selected_file_upper_bytes'],18*GIB-4*1024**2)


if __name__=='__main__':unittest.main()
