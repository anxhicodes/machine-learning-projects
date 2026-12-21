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
                        "--optimize-threshold",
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
            self.assertIn("brier_score", summary["holdout_metrics"])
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

    def test_cli_compare_models_workflow(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            dataset_csv = tmp / "churn.csv"
            best_artifact = tmp / "artifacts" / "best.joblib"
            comp_json = tmp / "reports" / "compare.json"
            comp_md = tmp / "reports" / "compare.md"

            code = main(["generate-sample", "--output", str(dataset_csv), "--rows", "200", "--seed", "13"])
            self.assertEqual(code, 0)

            comp_out = io.StringIO()
            with contextlib.redirect_stdout(comp_out):
                code = main(
                    [
                        "compare",
                        "--data",
                        str(dataset_csv),
                        "--models",
                        "logistic_regression",
                        "random_forest",
                        "hist_gradient_boosting",
                        "--selection-metric",
                        "roc_auc",
                        "--optimize-threshold",
                        "--threshold-objective",
                        "cost_benefit",
                        "--artifact-out",
                        str(best_artifact),
                        "--report-json",
                        str(comp_json),
                        "--report-md",
                        str(comp_md),
                        "--cv-folds",
                        "3",
                    ]
                )
            self.assertEqual(code, 0)
            payload = json.loads(comp_out.getvalue())
            self.assertIn(payload["best_model"], {"logistic_regression", "random_forest", "hist_gradient_boosting"})
            self.assertEqual(len(payload["benchmark"]), 3)
            self.assertTrue(best_artifact.exists())
            self.assertTrue(comp_json.exists())
            self.assertTrue(comp_md.exists())
            self.assertIn("Customer Churn Multi-Model Benchmark Report", comp_md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
