"""Integration tests for model training, cross-validation, reporting, and inference."""

import json
from pathlib import Path
import tempfile
import unittest

from churn_predictor.config import TrainingConfig
from churn_predictor.data import generate_synthetic_churn_dataset
from churn_predictor.predict import ChurnPredictor, classify_risk_tier
from churn_predictor.train import train_and_evaluate


class TestTrainAndPredict(unittest.TestCase):
    def test_train_evaluate_persist_and_score_both_models(self) -> None:
        df = generate_synthetic_churn_dataset(n_samples=240, seed=42)

        for model_name in ("logistic_regression", "random_forest"):
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                artifact = tmp / f"{model_name}.joblib"
                json_rep = tmp / f"{model_name}.json"
                md_rep = tmp / f"{model_name}.md"

                result = train_and_evaluate(
                    df,
                    config=TrainingConfig(model_name=model_name, cv_folds=3, random_state=42),
                    artifact_path=artifact,
                    report_json_path=json_rep,
                    report_md_path=md_rep,
                )
                self.assertGreater(result.metrics.roc_auc, 0.70)
                self.assertGreater(result.cross_validation["roc_auc"]["mean"], 0.70)
                self.assertTrue(artifact.exists())
                self.assertTrue(json_rep.exists())
                self.assertTrue(md_rep.exists())

                report_data = json.loads(json_rep.read_text(encoding="utf-8"))
                self.assertEqual(report_data["model_name"], model_name)
                self.assertGreater(len(report_data["top_features"]), 0)

                predictor = ChurnPredictor.from_artifact(artifact)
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

    def test_classify_risk_tier_boundaries(self) -> None:
        self.assertEqual(classify_risk_tier(0.15), "low")
        self.assertEqual(classify_risk_tier(0.45), "medium")
        self.assertEqual(classify_risk_tier(0.82), "high")


if __name__ == "__main__":
    unittest.main()
