"""Model evaluation metrics, feature importance extraction, and reporting."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


@dataclass(frozen=True)
class EvaluationMetrics:
    """Holdout test-set classification and ranking metrics."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float
    true_negatives: int
    false_positives: int
    false_negatives: int
    true_positives: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize evaluation metrics as a JSON-ready dictionary."""
        return {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "roc_auc": self.roc_auc,
            "pr_auc": self.pr_auc,
            "confusion_matrix": {
                "tn": self.true_negatives,
                "fp": self.false_positives,
                "fn": self.false_negatives,
                "tp": self.true_positives,
            },
        }


def compute_holdout_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float = 0.5,
) -> EvaluationMetrics:
    """Compute binary classification metrics and confusion matrix on holdout predictions."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return EvaluationMetrics(
        accuracy=round(float(accuracy_score(y_true, y_pred)), 4),
        precision=round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        recall=round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        f1=round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        roc_auc=round(float(roc_auc_score(y_true, y_prob)), 4),
        pr_auc=round(float(average_precision_score(y_true, y_prob)), 4),
        true_negatives=int(tn),
        false_positives=int(fp),
        false_negatives=int(fn),
        true_positives=int(tp),
    )


def extract_top_features(pipeline: Pipeline, *, top_n: int = 10) -> list[dict[str, Any]]:
    """Extract top influential features from linear coefficients or tree importances."""
    preprocessor = pipeline.named_steps["preprocessor"]
    column_transformer = preprocessor.named_steps["column_transformer"]
    classifier = pipeline.named_steps["classifier"]

    feature_names = list(column_transformer.get_feature_names_out())
    if hasattr(classifier, "feature_importances_"):
        raw_scores = np.asarray(classifier.feature_importances_, dtype=float)
        importance = raw_scores
    elif hasattr(classifier, "coef_"):
        raw_scores = np.asarray(classifier.coef_[0], dtype=float)
        importance = np.abs(raw_scores)
    else:
        return []

    ranked = sorted(
        zip(feature_names, raw_scores, importance),
        key=lambda item: item[2],
        reverse=True,
    )[:top_n]
    return [
        {
            "feature": str(name),
            "importance": round(float(imp), 4),
            "signed_weight": round(float(raw), 4),
        }
        for name, raw, imp in ranked
    ]


def render_evaluation_markdown(report_payload: dict[str, Any]) -> str:
    """Render a concise Markdown model evaluation report."""
    holdout = report_payload["holdout_metrics"]
    cm = holdout["confusion_matrix"]
    cv = report_payload["cross_validation"]
    lines = [
        "# Customer Churn Model Evaluation Report",
        "",
        f"- **Model**: `{report_payload['model_name']}`",
        f"- **Rows**: `{report_payload['total_rows']}` (Train: `{report_payload['train_rows']}`, Test: `{report_payload['test_rows']}`)",
        f"- **Positive Churn Rate**: `{report_payload['positive_rate']:.2%}`",
        f"- **Decision Threshold**: `{report_payload['decision_threshold']}`",
        "",
        "## Stratified Cross-Validation",
        "",
        "| Metric | Mean | Std |",
        "| :--- | ---: | ---: |",
    ]
    for metric_name, stats in cv.items():
        lines.append(f"| `{metric_name}` | {stats['mean']:.4f} | {stats['std']:.4f} |")

    lines.extend(
        [
            "",
            "## Holdout Test Metrics",
            "",
            "| Metric | Value |",
            "| :--- | ---: |",
            f"| Accuracy | {holdout['accuracy']:.4f} |",
            f"| Precision | {holdout['precision']:.4f} |",
            f"| Recall | {holdout['recall']:.4f} |",
            f"| F1 Score | {holdout['f1']:.4f} |",
            f"| ROC-AUC | {holdout['roc_auc']:.4f} |",
            f"| PR-AUC | {holdout['pr_auc']:.4f} |",
            "",
            "## Holdout Confusion Matrix",
            "",
            f"- True Negatives (Retained): `{cm['tn']}`",
            f"- False Positives: `{cm['fp']}`",
            f"- False Negatives: `{cm['fn']}`",
            f"- True Positives (Churned): `{cm['tp']}`",
            "",
            "## Top Predictive Features",
            "",
            "| Feature | Importance | Signed Weight |",
            "| :--- | ---: | ---: |",
        ]
    )
    for feat in report_payload["top_features"]:
        lines.append(
            f"| `{feat['feature']}` | {feat['importance']:.4f} | {feat['signed_weight']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def write_evaluation_reports(
    report_payload: dict[str, Any],
    *,
    json_path: str | Path,
    markdown_path: str | Path | None = None,
) -> None:
    """Persist structured JSON and optional Markdown evaluation reports."""
    json_target = Path(json_path)
    json_target.parent.mkdir(parents=True, exist_ok=True)
    json_target.write_text(json.dumps(report_payload, indent=2) + "\n", encoding="utf-8")

    if markdown_path is not None:
        md_target = Path(markdown_path)
        md_target.parent.mkdir(parents=True, exist_ok=True)
        md_target.write_text(render_evaluation_markdown(report_payload), encoding="utf-8")
