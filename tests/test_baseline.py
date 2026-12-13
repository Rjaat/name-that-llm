import tempfile
import unittest
from pathlib import Path

import pandas as pd

import run_baseline as baseline


class BaselineTest(unittest.TestCase):
    def test_end_to_end_schema(self):
        train, test = baseline.synthetic_data()
        baseline.validate_frames(train, test)
        metrics = baseline.grouped_cv(train, folds=2)
        self.assertGreaterEqual(metrics["mean_balanced_accuracy"], 0.95)
        submission = baseline.fit_predict(train, test)
        baseline.validate_submission(submission, test)
        self.assertEqual(list(submission.columns), ["id", "model"])
        self.assertEqual(len(submission), len(test))

    def test_rejects_invalid_label(self):
        train, test = baseline.synthetic_data()
        train.loc[0, "model"] = "not-a-model"
        with self.assertRaisesRegex(ValueError, "unknown training labels"):
            baseline.validate_frames(train, test)

    def test_parquet_round_trip(self):
        train, test = baseline.synthetic_data()
        submission = baseline.fit_predict(train, test)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "submission.parquet"
            submission.to_parquet(path, index=False)
            restored = pd.read_parquet(path)
        pd.testing.assert_frame_equal(submission, restored)

    def test_all_feature_variants(self):
        train, test = baseline.synthetic_data()
        for variant in ("balanced", "char-only", "char-style", "char-heavy", "word-heavy"):
            with self.subTest(variant=variant):
                submission = baseline.fit_predict(train, test, variant)
                baseline.validate_submission(submission, test)


if __name__ == "__main__":
    unittest.main()
