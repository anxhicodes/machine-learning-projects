"""Training, stratified cross-validation, and model artifact persistence."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from .config import REQUIRED_FEATURE_COLUMNS, SUPPORTED_MODELS, TARGET_COLUMN, TrainingConfig
from .evaluate import (
    EvaluationMetrics,
    compute_holdout_metrics,
    extract_top_features,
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
    top_features: list[dict[str, Any]]
    report_payload: dict[str, Any]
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
    raise ValueError(f"Unsupported model '{model_name}'. Choose from: {SUPPORTED_MODELS}")


def build_model_pipeline(model_name: str, *, random_state: int = 42) -> Pipeline:
    """Compose feature engineering, preprocessing, and classifier into a single Pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", build_classifier(model_name, random_state=random_state)),
        ]
    )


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
    if cfg.model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model '{cfg.model_name}'. Choose from: {SUPPORTED_MODELS}")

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

    cv_pipeline = build_model_pipeline(cfg.model_name, random_state=cfg.random_state)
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

    final_pipeline = build_model_pipeline(cfg.model_name, random_state=cfg.random_state)
    final_pipeline.fit(X_train, y_train)

    y_prob = final_pipeline.predict_proba(X_test)[:, 1]
    holdout_metrics = compute_holdout_metrics(
        y_test,
        y_prob,
        threshold=cfg.decision_threshold,
    )
    top_features = extract_top_features(final_pipeline, top_n=10)

    report_payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_name": cfg.model_name,
        "total_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_rate": round(float(np.mean(y)), 4),
        "cv_folds": effective_folds,
        "decision_threshold": cfg.decision_threshold,
        "cross_validation": cv_summary,
        "holdout_metrics": holdout_metrics.to_dict(),
        "top_features": top_features,
    }

    saved_artifact: str | None = None
    if artifact_path is not None:
        target = Path(artifact_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "schema_version": 1,
            "model_name": cfg.model_name,
            "decision_threshold": cfg.decision_threshold,
            "required_features": list(REQUIRED_FEATURE_COLUMNS),
            "trained_at": report_payload["generated_at"],
            "metrics": holdout_metrics.to_dict(),
            "pipeline": final_pipeline,
        }
        joblib.dump(bundle, target)
        saved_artifact = str(target)

    if report_json_path is not None:
        write_evaluation_reports(
            report_payload,
            json_path=report_json_path,
            markdown_path=report_md_path,
        )

    return TrainingResult(
        model_name=cfg.model_name,
        pipeline=final_pipeline,
        metrics=holdout_metrics,
        cross_validation=cv_summary,
        top_features=top_features,
        report_payload=report_payload,
        artifact_path=saved_artifact,
    )
