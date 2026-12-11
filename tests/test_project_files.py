
from pathlib import Path
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class TestHeartDiseaseXAIProject(unittest.TestCase):

    def test_processed_datasets_exist(self):
        self.assertTrue(
            (ROOT / "data/processed/dataset1_clean.csv").is_file()
        )
        self.assertTrue(
            (ROOT / "data/processed/dataset2_clean.csv").is_file()
        )

    def test_dataset1_structure(self):
        path = ROOT / "data/processed/dataset1_clean.csv"
        df = pd.read_csv(path)

        self.assertEqual(df.shape, (918, 12))
        self.assertIn("target", df.columns)
        self.assertEqual(df.isna().sum().sum(), 0)

    def test_saved_models_exist(self):
        model_dir = ROOT / "models"
        self.assertTrue(
            (model_dir / "dataset1_tuned_svm_pipeline.joblib").is_file()
        )
        self.assertTrue(
            (model_dir / "dataset2_lr13_pipeline.joblib").is_file()
        )

    def test_previous_results_exist(self):
        self.assertTrue(
            (ROOT / "results/models/dataset1_deduplicated_fair_comparison.csv").is_file()
        )
        self.assertTrue(
            (ROOT / "results/xai/dataset1_deduplicated_extra_trees_pfi.csv").is_file()
        )
        self.assertTrue(
            (ROOT / "results/xai/dataset1_deduplicated_extra_trees_counterfactuals.csv").is_file()
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
