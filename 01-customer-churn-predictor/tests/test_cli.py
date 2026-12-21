"""End-to-end CLI tests for churn_predictor."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from churn_predictor.cli import main


class TestCLI(unittest.TestCase):
    def test_cli_generate_train_and_predict_workflow(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            dataset_csv = tmp / "churn.csv"
            artifact = tmp / "artifacts" / "model.joblib"
            rep_json = tmp / "reports" / "eval.json"
            rep_md = tmp / "reports" / "eval.md"
            preds_csv = tmp / "predictions.csv"

            gen_out = io.StringIO()
            with contextlib.redirect_stdout(gen_out):
                code = main(["generate-sample", "--output", str(dataset_csv), "--rows", "180", "--seed", "7"])
            self.assertEqual(code, 0)
            self.assertTrue(dataset_csv.exists())

            train_out = io.StringIO()
            with contextlib.redirect_stdout(train_out):
                code = main(
                    [
                        "train",
                        "--data",
                        str(dataset_csv),
                        "--model",
                        "logistic_regression",
                        "--artifact-out",
                        str(artifact),
                        "--report-json",
                        str(rep_json),
                        "--report-md",
                        str(rep_md),
                        "--cv-folds",
                        "3",
                    ]
                )
            self.assertEqual(code, 0)
            summary = json.loads(train_out.getvalue())
            self.assertEqual(summary["model_name"], "logistic_regression")
            self.assertTrue(artifact.exists())

            pred_out = io.StringIO()
            with contextlib.redirect_stdout(pred_out):
                code = main(
                    [
                        "predict",
                        "--artifact",
                        str(artifact),
                        "--input-csv",
                        str(dataset_csv),
                        "--output-csv",
                        str(preds_csv),
                    ]
                )
            self.assertEqual(code, 0)
            scored = pd.read_csv(preds_csv)
            self.assertEqual(len(scored), 180)
            self.assertIn("churn_probability", scored.columns)
            self.assertIn("risk_tier", scored.columns)


if __name__ == "__main__":
    unittest.main()
