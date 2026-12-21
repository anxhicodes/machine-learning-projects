"""Training, stratified cross-validation, multi-model benchmarking, and artifact persistence."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from .config import (
    DEFAULT_BENCHMARK_MODELS,
    REQUIRED_FEATURE_COLUMNS,
    SELECTION_METRICS,
    SUPPORTED_MODELS,
    TARGET_COLUMN,
    TrainingConfig,
)
from .evaluate import (
    EvaluationMetrics,
    ThresholdOptimizationResult,
    compute_calibration_summary,
    compute_holdout_metrics,
    extract_top_features,
    optimize_decision_threshold,
    write_comparison_reports,
    write_evaluation_reports,
)
from .features import build_preprocessor


@dataclass(frozen=True)
class TrainingResult:
    """Artifacts and metrics produced by an end-to-end training run."""

    model_name: str
    pipeline: Pipeline
    metrics: EvaluationMetrics
    cross_validation: dict[str, dict[str, float]]
    calibration: dict[str, Any]
    top_features: list[dict[str, Any]]
    decision_threshold: float
    threshold_optimization: ThresholdOptimizationResult | None
    report_payload: dict[str, Any]
    artifact_path: str | None = None


@dataclass(frozen=True)
class ComparisonResult:
    """Aggregated benchmark results and winning model artifact across candidate algorithms."""

    best_model: str
    selection_metric: str
    best_result: TrainingResult
    results: list[TrainingResult]
    comparison_payload: dict[str, Any]
    artifact_path: str | None = None


def build_classifier(model_name: str, *, random_state: int = 42) -> Any:
    """Instantiate a supported scikit-learn classifier."""
    if model_name == "logistic_regression":
        return LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=150,
            max_depth=8,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=random_state,
        )
    if model_name == "gradient_boosting":
        return GradientBoostingClassifier(
            n_estimators=100,
            max_depth=2,
            min_samples_leaf=5,
            subsample=0.85,
            learning_rate=0.05,
            random_state=random_state,
        )
    if model_name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            max_iter=100,
            max_depth=4,
            min_samples_leaf=10,
            l2_regularization=1.0,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=random_state,
        )
    raise ValueError(f"Unsupported model '{model_name}'. Choose from: {SUPPORTED_MODELS}")


def build_model_pipeline(model_name: str, *, random_state: int = 42) -> Pipeline:
    """Compose feature engineering, preprocessing, and classifier into a single Pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", build_classifier(model_name, random_state=random_state)),
        ]
    )


def _save_model_bundle(
    result: TrainingResult,
    *,
    artifact_path: str | Path,
) -> str:
    """Persist trained pipeline and metadata as a versioned joblib bundle."""
    target = Path(artifact_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "schema_version": 2,
        "model_name": result.model_name,
        "decision_threshold": result.decision_threshold,
        "required_features": list(REQUIRED_FEATURE_COLUMNS),
        "trained_at": result.report_payload["generated_at"],
        "metrics": result.metrics.to_dict(),
        "calibration": result.calibration,
        "pipeline": result.pipeline,
    }
    joblib.dump(bundle, target)
    return str(target)


def _evaluate_model_on_split(
    *,
    model_name: str,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    total_rows: int,
    positive_rate: float,
    cv: StratifiedKFold,
    effective_folds: int,
    cfg: TrainingConfig,
) -> TrainingResult:
    """Run stratified CV, optional OOF threshold optimization, final fit, and holdout evaluation."""
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model '{model_name}'. Choose from: {SUPPORTED_MODELS}")

    cv_pipeline = build_model_pipeline(model_name, random_state=cfg.random_state)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    cv_raw = cross_validate(cv_pipeline, X_train, y_train, cv=cv, scoring=scoring)
    cv_summary = {
        metric: {
            "mean": round(float(np.mean(cv_raw[f"test_{metric}"])), 4),
            "std": round(float(np.std(cv_raw[f"test_{metric}"])), 4),
        }
        for metric in scoring
    }

    oof_probs = cross_val_predict(
        build_model_pipeline(model_name, random_state=cfg.random_state),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
    )[:, 1]
    threshold_opt = optimize_decision_threshold(
        y_train,
        oof_probs,
        objective=cfg.threshold_objective,
        offer_cost=cfg.offer_cost,
        churn_loss=cfg.churn_loss,
    )
    effective_threshold = (
        threshold_opt.optimal_threshold if cfg.optimize_threshold else cfg.decision_threshold
    )

    final_pipeline = build_model_pipeline(model_name, random_state=cfg.random_state)
    final_pipeline.fit(X_train, y_train)

    y_prob = final_pipeline.predict_proba(X_test)[:, 1]
    holdout_metrics = compute_holdout_metrics(
        y_test,
        y_prob,
        threshold=effective_threshold,
        offer_cost=cfg.offer_cost,
        churn_loss=cfg.churn_loss,
    )
    calibration = compute_calibration_summary(y_test, y_prob, n_bins=5)
    top_features = extract_top_features(
        final_pipeline,
        X_eval=X_test,
        y_eval=y_test,
        top_n=10,
        random_state=cfg.random_state,
    )

    report_payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_name": model_name,
        "total_rows": total_rows,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_rate": positive_rate,
        "cv_folds": effective_folds,
        "decision_threshold": effective_threshold,
        "threshold_optimized": cfg.optimize_threshold,
        "cross_validation": cv_summary,
        "holdout_metrics": holdout_metrics.to_dict(),
        "calibration": calibration,
        "threshold_optimization": threshold_opt.to_dict(),
        "top_features": top_features,
    }

    return TrainingResult(
        model_name=model_name,
        pipeline=final_pipeline,
        metrics=holdout_metrics,
        cross_validation=cv_summary,
        calibration=calibration,
        top_features=top_features,
        decision_threshold=effective_threshold,
        threshold_optimization=threshold_opt,
        report_payload=report_payload,
        artifact_path=None,
    )


def _prepare_split(
    df: pd.DataFrame,
    cfg: TrainingConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, StratifiedKFold, int, float]:
    """Create deterministic stratified train/test split and StratifiedKFold splitter."""
    X = df[list(REQUIRED_FEATURE_COLUMNS)].copy()
    y = df[TARGET_COLUMN].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg.test_size,
        stratify=y,
        random_state=cfg.random_state,
    )
    min_class_count = int(min(np.bincount(y_train)))
    effective_folds = max(2, min(cfg.cv_folds, min_class_count))
    cv = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=cfg.random_state)
    positive_rate = round(float(np.mean(y)), 4)
    return X_train, X_test, y_train, y_test, cv, effective_folds, positive_rate


def train_and_evaluate(
    df: pd.DataFrame,
    *,
    config: TrainingConfig | None = None,
    artifact_path: str | Path | None = None,
    report_json_path: str | Path | None = None,
    report_md_path: str | Path | None = None,
) -> TrainingResult:
    """Split dataset, run stratified CV on train fold, fit final model, and evaluate holdout."""
    cfg = config or TrainingConfig()
    X_train, X_test, y_train, y_test, cv, effective_folds, positive_rate = _prepare_split(df, cfg)

    result = _evaluate_model_on_split(
        model_name=cfg.model_name,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        total_rows=int(len(df)),
        positive_rate=positive_rate,
        cv=cv,
        effective_folds=effective_folds,
        cfg=cfg,
    )

    saved_artifact: str | None = None
    if artifact_path is not None:
        saved_artifact = _save_model_bundle(result, artifact_path=artifact_path)
        result = replace(result, artifact_path=saved_artifact)

    if report_json_path is not None:
        write_evaluation_reports(
            result.report_payload,
            json_path=report_json_path,
            markdown_path=report_md_path,
        )

    return result


def _selection_sort_key(result: TrainingResult, selection_metric: str) -> tuple[float, float, float]:
    """Return comparison sort key where higher tuple always ranks better."""
    metrics_dict = result.metrics.to_dict()
    primary = float(metrics_dict[selection_metric])
    if selection_metric == "brier_score":
        primary = -primary
    return (primary, result.metrics.roc_auc, -result.metrics.brier_score)


def compare_models(
    df: pd.DataFrame,
    *,
    models: Sequence[str] = DEFAULT_BENCHMARK_MODELS,
    config: TrainingConfig | None = None,
    selection_metric: str = "roc_auc",
    artifact_path: str | Path | None = None,
    report_json_path: str | Path | None = None,
    report_md_path: str | Path | None = None,
) -> ComparisonResult:
    """Benchmark multiple candidate models on a shared split and persist the winning bundle."""
    if not models:
        raise ValueError("Provide at least one model name to compare.")
    if selection_metric not in SELECTION_METRICS:
        raise ValueError(
            f"Unsupported selection_metric '{selection_metric}'. Choose from: {SELECTION_METRICS}"
        )

    unique_models = list(dict.fromkeys(models))
    for model_name in unique_models:
        if model_name not in SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model '{model_name}'. Choose from: {SUPPORTED_MODELS}")

    cfg = config or TrainingConfig()
    X_train, X_test, y_train, y_test, cv, effective_folds, positive_rate = _prepare_split(df, cfg)

    results = [
        _evaluate_model_on_split(
            model_name=model_name,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            total_rows=int(len(df)),
            positive_rate=positive_rate,
            cv=cv,
            effective_folds=effective_folds,
            cfg=cfg,
        )
        for model_name in unique_models
    ]

    ranked = sorted(results, key=lambda r: _selection_sort_key(r, selection_metric), reverse=True)
    best_result = ranked[0]

    saved_artifact: str | None = None
    if artifact_path is not None:
        saved_artifact = _save_model_bundle(best_result, artifact_path=artifact_path)
        best_result = replace(best_result, artifact_path=saved_artifact)

    comparison_payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "best_model": best_result.model_name,
        "selection_metric": selection_metric,
        "total_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_rate": positive_rate,
        "cv_folds": effective_folds,
        "optimize_threshold": cfg.optimize_threshold,
        "threshold_objective": cfg.threshold_objective,
        "models": [
            {
                "model_name": res.model_name,
                "decision_threshold": res.decision_threshold,
                "cross_validation": res.cross_validation,
                "holdout_metrics": res.metrics.to_dict(),
                "calibration": res.calibration,
                "threshold_optimization": (
                    res.threshold_optimization.to_dict() if res.threshold_optimization else None
                ),
                "top_features": res.top_features,
            }
            for res in ranked
        ],
    }

    if report_json_path is not None:
        write_comparison_reports(
            comparison_payload,
            json_path=report_json_path,
            markdown_path=report_md_path,
        )

    return ComparisonResult(
        best_model=best_result.model_name,
        selection_metric=selection_metric,
        best_result=best_result,
        results=ranked,
        comparison_payload=comparison_payload,
        artifact_path=saved_artifact,
    )
