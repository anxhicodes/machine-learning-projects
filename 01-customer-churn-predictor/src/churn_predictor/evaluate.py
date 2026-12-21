"""Model evaluation metrics, calibration analysis, threshold tuning, and reporting."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from .config import THRESHOLD_OBJECTIVES


@dataclass(frozen=True)
class EvaluationMetrics:
    """Holdout test-set classification, calibration, and business-value metrics."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float
    brier_score: float
    log_loss_value: float
    calibration_ece: float
    net_savings: float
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
            "brier_score": self.brier_score,
            "log_loss": self.log_loss_value,
            "calibration_ece": self.calibration_ece,
            "net_savings": self.net_savings,
            "confusion_matrix": {
                "tn": self.true_negatives,
                "fp": self.false_positives,
                "fn": self.false_negatives,
                "tp": self.true_positives,
            },
        }


@dataclass(frozen=True)
class ThresholdOptimizationResult:
    """Outcome of sweeping probability thresholds on out-of-fold predictions."""

    objective: str
    optimal_threshold: float
    optimal_score: float
    baseline_threshold: float
    baseline_score: float
    offer_cost: float
    churn_loss: float
    candidate_summary: list[dict[str, float]]

    def to_dict(self) -> dict[str, Any]:
        """Serialize threshold optimization details as JSON-ready dictionary."""
        return {
            "objective": self.objective,
            "optimal_threshold": self.optimal_threshold,
            "optimal_score": self.optimal_score,
            "baseline_threshold": self.baseline_threshold,
            "baseline_score": self.baseline_score,
            "offer_cost": self.offer_cost,
            "churn_loss": self.churn_loss,
            "candidate_summary": self.candidate_summary,
        }


def compute_net_savings(
    tp: int,
    fp: int,
    *,
    offer_cost: float = 25.0,
    churn_loss: float = 250.0,
) -> float:
    """Compute net retention savings relative to taking no retention action."""
    if offer_cost < 0:
        raise ValueError("offer_cost must be non-negative.")
    if churn_loss <= offer_cost:
        raise ValueError("churn_loss must exceed offer_cost for positive retention ROI.")
    return round(float(tp * (churn_loss - offer_cost) - fp * offer_cost), 2)


def compute_calibration_summary(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bins: int = 5,
) -> dict[str, Any]:
    """Compute Brier score, log loss, Expected Calibration Error (ECE), and bin table."""
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")

    probs = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    targets = np.asarray(y_true, dtype=int)
    brier = round(float(brier_score_loss(targets, probs)), 4)
    logloss = round(float(log_loss(targets, probs, labels=[0, 1])), 4)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins_data: list[dict[str, Any]] = []
    ece = 0.0
    total = len(targets)

    for idx in range(n_bins):
        low = float(edges[idx])
        high = float(edges[idx + 1])
        if idx == n_bins - 1:
            mask = (probs >= low) & (probs <= high)
        else:
            mask = (probs >= low) & (probs < high)
        count = int(np.sum(mask))
        if count == 0:
            bins_data.append(
                {
                    "bin_range": f"{low:.2f}-{high:.2f}",
                    "count": 0,
                    "mean_predicted_prob": None,
                    "observed_churn_rate": None,
                }
            )
            continue
        mean_pred = float(np.mean(probs[mask]))
        obs_rate = float(np.mean(targets[mask]))
        ece += (count / max(total, 1)) * abs(mean_pred - obs_rate)
        bins_data.append(
            {
                "bin_range": f"{low:.2f}-{high:.2f}",
                "count": count,
                "mean_predicted_prob": round(mean_pred, 4),
                "observed_churn_rate": round(obs_rate, 4),
            }
        )

    return {
        "brier_score": brier,
        "log_loss": logloss,
        "expected_calibration_error": round(float(ece), 4),
        "n_bins": n_bins,
        "bins": bins_data,
    }


def compute_holdout_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float = 0.5,
    offer_cost: float = 25.0,
    churn_loss: float = 250.0,
    calibration_bins: int = 5,
) -> EvaluationMetrics:
    """Compute binary classification, calibration, and retention savings metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    calibration = compute_calibration_summary(y_true, y_prob, n_bins=calibration_bins)
    net_savings = compute_net_savings(
        int(tp),
        int(fp),
        offer_cost=offer_cost,
        churn_loss=churn_loss,
    )
    return EvaluationMetrics(
        accuracy=round(float(accuracy_score(y_true, y_pred)), 4),
        precision=round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        recall=round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        f1=round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        roc_auc=round(float(roc_auc_score(y_true, y_prob)), 4),
        pr_auc=round(float(average_precision_score(y_true, y_prob)), 4),
        brier_score=calibration["brier_score"],
        log_loss_value=calibration["log_loss"],
        calibration_ece=calibration["expected_calibration_error"],
        net_savings=net_savings,
        true_negatives=int(tn),
        false_positives=int(fp),
        false_negatives=int(fn),
        true_positives=int(tp),
    )


def _score_threshold_candidate(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    *,
    offer_cost: float,
    churn_loss: float,
) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    specificity = float(tn / max(tn + fp, 1))
    youden = recall + specificity - 1.0
    net_savings = compute_net_savings(
        int(tp),
        int(fp),
        offer_cost=offer_cost,
        churn_loss=churn_loss,
    )
    return {
        "threshold": round(float(threshold), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "youden": round(youden, 4),
        "net_savings": net_savings,
    }


def optimize_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    objective: str = "f1",
    offer_cost: float = 25.0,
    churn_loss: float = 250.0,
    grid_steps: int = 37,
) -> ThresholdOptimizationResult:
    """Select an optimal decision threshold from predicted probabilities."""
    if objective not in THRESHOLD_OBJECTIVES:
        raise ValueError(f"Unsupported threshold objective '{objective}'. Choose from: {THRESHOLD_OBJECTIVES}")
    if offer_cost < 0:
        raise ValueError("offer_cost must be non-negative.")
    if churn_loss <= offer_cost:
        raise ValueError("churn_loss must exceed offer_cost.")

    score_key = "net_savings" if objective == "cost_benefit" else objective
    candidates = [round(float(t), 4) for t in np.linspace(0.10, 0.90, grid_steps)]
    if 0.5 not in candidates:
        candidates.append(0.5)
        candidates.sort()

    evaluated = [
        _score_threshold_candidate(
            y_true,
            y_prob,
            threshold,
            offer_cost=offer_cost,
            churn_loss=churn_loss,
        )
        for threshold in candidates
    ]

    best = max(
        evaluated,
        key=lambda row: (
            row[score_key],
            row["f1"],
            -abs(row["threshold"] - 0.5),
        ),
    )
    baseline = next(row for row in evaluated if row["threshold"] == 0.5)
    top_candidates = sorted(
        evaluated,
        key=lambda row: (row[score_key], row["f1"]),
        reverse=True,
    )[:5]

    return ThresholdOptimizationResult(
        objective=objective,
        optimal_threshold=best["threshold"],
        optimal_score=best[score_key],
        baseline_threshold=0.5,
        baseline_score=baseline[score_key],
        offer_cost=float(offer_cost),
        churn_loss=float(churn_loss),
        candidate_summary=top_candidates,
    )


def extract_top_features(
    pipeline: Pipeline,
    *,
    X_eval: pd.DataFrame | None = None,
    y_eval: np.ndarray | None = None,
    top_n: int = 10,
    random_state: int = 42,
) -> list[dict[str, Any]]:
    """Extract top influential features from model weights, tree importances, or permutation fallback."""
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
    elif X_eval is not None and y_eval is not None and len(X_eval) > 0:
        perm = permutation_importance(
            pipeline,
            X_eval,
            y_eval,
            n_repeats=5,
            scoring="roc_auc",
            random_state=random_state,
        )
        raw_names = list(X_eval.columns)
        ranked_perm = sorted(
            zip(raw_names, perm.importances_mean),
            key=lambda item: abs(item[1]),
            reverse=True,
        )[:top_n]
        return [
            {
                "feature": f"perm__{name}",
                "importance": round(float(abs(score)), 4),
                "signed_weight": round(float(score), 4),
            }
            for name, score in ranked_perm
        ]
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
            "## Holdout Test Metrics & Calibration",
            "",
            "| Metric | Value |",
            "| :--- | ---: |",
            f"| Accuracy | {holdout['accuracy']:.4f} |",
            f"| Precision | {holdout['precision']:.4f} |",
            f"| Recall | {holdout['recall']:.4f} |",
            f"| F1 Score | {holdout['f1']:.4f} |",
            f"| ROC-AUC | {holdout['roc_auc']:.4f} |",
            f"| PR-AUC | {holdout['pr_auc']:.4f} |",
            f"| Brier Score | {holdout['brier_score']:.4f} |",
            f"| Log Loss | {holdout['log_loss']:.4f} |",
            f"| Calibration ECE | {holdout['calibration_ece']:.4f} |",
            f"| Net Retention Savings | ${holdout['net_savings']:.2f} |",
            "",
            "## Holdout Confusion Matrix",
            "",
            f"- True Negatives (Retained): `{cm['tn']}`",
            f"- False Positives: `{cm['fp']}`",
            f"- False Negatives: `{cm['fn']}`",
            f"- True Positives (Churned): `{cm['tp']}`",
        ]
    )

    if "threshold_optimization" in report_payload:
        opt = report_payload["threshold_optimization"]
        lines.extend(
            [
                "",
                "## Threshold Optimization (Out-of-Fold CV)",
                "",
                f"- **Objective**: `{opt['objective']}`",
                f"- **Optimal Threshold**: `{opt['optimal_threshold']}` (score: `{opt['optimal_score']}` vs baseline `{opt['baseline_score']}` at `0.5`)",
                f"- **Retention Economics**: offer cost `${opt['offer_cost']:.2f}`, churn loss `${opt['churn_loss']:.2f}`",
            ]
        )

    if "calibration" in report_payload:
        lines.extend(
            [
                "",
                "## Probability Calibration Reliability",
                "",
                "| Probability Bin | Count | Mean Predicted | Observed Churn Rate |",
                "| :--- | ---: | ---: | ---: |",
            ]
        )
        for row in report_payload["calibration"]["bins"]:
            pred_str = f"{row['mean_predicted_prob']:.4f}" if row["mean_predicted_prob"] is not None else "n/a"
            obs_str = f"{row['observed_churn_rate']:.4f}" if row["observed_churn_rate"] is not None else "n/a"
            lines.append(f"| `{row['bin_range']}` | {row['count']} | {pred_str} | {obs_str} |")

    lines.extend(
        [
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


def render_comparison_markdown(comparison_payload: dict[str, Any]) -> str:
    """Render a multi-model benchmark comparison report in Markdown."""
    lines = [
        "# Customer Churn Multi-Model Benchmark Report",
        "",
        f"- **Best Model**: `{comparison_payload['best_model']}` (selected by `{comparison_payload['selection_metric']}`)",
        f"- **Rows**: `{comparison_payload['total_rows']}` (Train: `{comparison_payload['train_rows']}`, Test: `{comparison_payload['test_rows']}`)",
        f"- **Threshold Optimization**: `{comparison_payload['optimize_threshold']}` (`{comparison_payload['threshold_objective']}`)",
        "",
        "## Model Benchmark Table",
        "",
        "| Model | CV ROC-AUC | Holdout ROC-AUC | PR-AUC | F1 | Brier | ECE | Threshold | Net Savings |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for entry in comparison_payload["models"]:
        holdout = entry["holdout_metrics"]
        cv_auc = entry["cross_validation"]["roc_auc"]["mean"]
        marker = " (selected)" if entry["model_name"] == comparison_payload["best_model"] else ""
        lines.append(
            f"| `{entry['model_name']}`{marker} | {cv_auc:.4f} | {holdout['roc_auc']:.4f} | "
            f"{holdout['pr_auc']:.4f} | {holdout['f1']:.4f} | {holdout['brier_score']:.4f} | "
            f"{holdout['calibration_ece']:.4f} | {entry['decision_threshold']:.4f} | "
            f"${holdout['net_savings']:.2f} |"
        )

    best_entry = next(
        row for row in comparison_payload["models"] if row["model_name"] == comparison_payload["best_model"]
    )
    lines.extend(
        [
            "",
            f"## Best Model Top Predictive Features (`{comparison_payload['best_model']}`)",
            "",
            "| Feature | Importance | Signed Weight |",
            "| :--- | ---: | ---: |",
        ]
    )
    for feat in best_entry["top_features"]:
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


def write_comparison_reports(
    comparison_payload: dict[str, Any],
    *,
    json_path: str | Path,
    markdown_path: str | Path | None = None,
) -> None:
    """Persist structured JSON and optional Markdown multi-model comparison reports."""
    json_target = Path(json_path)
    json_target.parent.mkdir(parents=True, exist_ok=True)
    json_target.write_text(json.dumps(comparison_payload, indent=2) + "\n", encoding="utf-8")

    if markdown_path is not None:
        md_target = Path(markdown_path)
        md_target.parent.mkdir(parents=True, exist_ok=True)
        md_target.write_text(render_comparison_markdown(comparison_payload), encoding="utf-8")
