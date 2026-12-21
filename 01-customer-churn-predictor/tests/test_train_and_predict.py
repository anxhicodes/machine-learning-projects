"""Integration tests for model training, benchmarking, calibration, threshold tuning, and inference."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from churn_predictor.config import SUPPORTED_MODELS, TrainingConfig
from churn_predictor.data import generate_synthetic_churn_dataset
from churn_predictor.evaluate import compute_calibration_summary, optimize_decision_threshold
from churn_predictor.predict import ChurnPredictor, classify_risk_tier
from churn_predictor.train import compare_models, train_and_evaluate


class TestTrainAndPredict(unittest.TestCase):
    def test_train_evaluate_persist_and_score_all_supported_models(self) -> None:
        df = generate_synthetic_churn_dataset(n_samples=240, seed=42)

        for model_name in SUPPORTED_MODELS:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                artifact = tmp / f"{model_name}.joblib"
                json_rep = tmp / f"{model_name}.json"
                md_rep = tmp / f"{model_name}.md"

                result = train_and_evaluate(
                    df,
                    config=TrainingConfig(
                        model_name=model_name,
                        cv_folds=3,
                        random_state=42,
                        optimize_threshold=True,
                        threshold_objective="f1",
                    ),
                    artifact_path=artifact,
                    report_json_path=json_rep,
                    report_md_path=md_rep,
                )
                self.assertGreater(result.metrics.roc_auc, 0.70)
                self.assertGreater(result.cross_validation["roc_auc"]["mean"], 0.70)
                self.assertGreaterEqual(result.metrics.brier_score, 0.0)
                self.assertLessEqual(result.metrics.brier_score, 0.30)
                self.assertGreaterEqual(result.metrics.calibration_ece, 0.0)
                self.assertTrue(0.10 <= result.decision_threshold <= 0.90)
                self.assertTrue(artifact.exists())
                self.assertTrue(json_rep.exists())
                self.assertTrue(md_rep.exists())

                report_data = json.loads(json_rep.read_text(encoding="utf-8"))
                self.assertEqual(report_data["model_name"], model_name)
                self.assertIn("calibration", report_data)
                self.assertIn("threshold_optimization", report_data)
                self.assertGreater(len(report_data["top_features"]), 0)

                md_text = md_rep.read_text(encoding="utf-8")
                self.assertIn("Probability Calibration Reliability", md_text)
                self.assertIn("Brier Score", md_text)

                predictor = ChurnPredictor.from_artifact(artifact)
                self.assertAlmostEqual(predictor.decision_threshold, result.decision_threshold, places=4)
                high_risk = predictor.predict_record(
                    {
                        "customer_id": "CUST-HIGH",
                        "tenure_months": 2,
                        "monthly_charges": 105.0,
                        "total_charges": 210.0,
                        "support_tickets_90d": 5,
                        "avg_weekly_usage_hours": 2.0,
                        "late_payments_12m": 3,
                        "contract_type": "month_to_month",
                        "payment_method": "electronic_check",
                        "subscription_tier": "premium",
                        "has_tech_support": "no",
                    }
                )
                self.assertEqual(high_risk["customer_id"], "CUST-HIGH")
                self.assertGreaterEqual(high_risk["churn_probability"], 0.5)
                self.assertIn(high_risk["risk_tier"], {"medium", "high"})

    def test_calibration_summary_and_threshold_optimization(self) -> None:
        y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        y_prob = np.array([0.05, 0.12, 0.22, 0.35, 0.42, 0.48, 0.61, 0.78, 0.88, 0.94])

        cal = compute_calibration_summary(y_true, y_prob, n_bins=5)
        self.assertLess(cal["brier_score"], 0.10)
        self.assertEqual(len(cal["bins"]), 5)

        opt_f1 = optimize_decision_threshold(y_true, y_prob, objective="f1")
        self.assertGreaterEqual(opt_f1.optimal_score, opt_f1.baseline_score)

        opt_cost = optimize_decision_threshold(
            y_true,
            y_prob,
            objective="cost_benefit",
            offer_cost=20.0,
            churn_loss=300.0,
        )
        self.assertGreaterEqual(opt_cost.optimal_score, opt_cost.baseline_score)

    def test_compare_models_ranks_and_persists_best_bundle(self) -> None:
        df = generate_synthetic_churn_dataset(n_samples=240, seed=19)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            artifact = tmp / "best.joblib"
            comp_json = tmp / "comparison.json"
            comp_md = tmp / "comparison.md"

            comparison = compare_models(
                df,
                models=("logistic_regression", "random_forest", "hist_gradient_boosting"),
                config=TrainingConfig(
                    cv_folds=3,
                    random_state=19,
                    optimize_threshold=True,
                    threshold_objective="cost_benefit",
                ),
                selection_metric="roc_auc",
                artifact_path=artifact,
                report_json_path=comp_json,
                report_md_path=comp_md,
            )
            self.assertIn(comparison.best_model, {"logistic_regression", "random_forest", "hist_gradient_boosting"})
            self.assertEqual(len(comparison.results), 3)
            self.assertTrue(artifact.exists())
            self.assertTrue(comp_json.exists())
            self.assertTrue(comp_md.exists())

            payload = json.loads(comp_json.read_text(encoding="utf-8"))
            self.assertEqual(payload["best_model"], comparison.best_model)
            self.assertEqual(len(payload["models"]), 3)
            self.assertIn("Model Benchmark Table", comp_md.read_text(encoding="utf-8"))

            predictor = ChurnPredictor.from_artifact(artifact)
            self.assertEqual(predictor.model_name, comparison.best_model)

    def test_classify_risk_tier_boundaries(self) -> None:
        self.assertEqual(classify_risk_tier(0.15), "low")
        self.assertEqual(classify_risk_tier(0.45), "medium")
        self.assertEqual(classify_risk_tier(0.82), "high")


if __name__ == "__main__":
    unittest.main()
