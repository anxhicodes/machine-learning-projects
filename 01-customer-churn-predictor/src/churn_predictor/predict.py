"""Reproducible batch and single-record inference for trained churn models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from .config import ID_COLUMN, REQUIRED_FEATURE_COLUMNS
from .data import validate_feature_dataframe


def classify_risk_tier(probability: float) -> str:
    """Map predicted churn probability into an actionable retention risk tier."""
    if probability >= 0.70:
        return "high"
    if probability >= 0.40:
        return "medium"
    return "low"


class ChurnPredictor:
    """Loads a saved churn artifact bundle and scores validated customer records."""

    def __init__(self, bundle: dict[str, Any]) -> None:
        if "pipeline" not in bundle:
            raise ValueError("Invalid model artifact: missing 'pipeline' key.")
        self.pipeline = bundle["pipeline"]
        self.model_name = str(bundle.get("model_name", "unknown"))
        self.decision_threshold = float(bundle.get("decision_threshold", 0.5))
        self.required_features = tuple(bundle.get("required_features", REQUIRED_FEATURE_COLUMNS))
        self.schema_version = int(bundle.get("schema_version", 1))
        self.trained_at = bundle.get("trained_at")
        self.metrics_summary = dict(bundle.get("metrics", {}))
        self.calibration_summary = dict(bundle.get("calibration", {}))

    @property
    def metadata(self) -> dict[str, Any]:
        """Return JSON-serializable metadata describing the loaded model artifact."""
        return {
            "schema_version": self.schema_version,
            "model_name": self.model_name,
            "decision_threshold": self.decision_threshold,
            "required_features": list(self.required_features),
            "trained_at": self.trained_at,
            "metrics": self.metrics_summary,
        }

    @classmethod
    def from_artifact(cls, artifact_path: str | Path) -> ChurnPredictor:
        """Load a serialized joblib churn bundle from disk."""
        path = Path(artifact_path)
        if not path.exists():
            raise FileNotFoundError(f"Model artifact not found: {path}")
        bundle = joblib.load(path)
        if not isinstance(bundle, dict):
            raise ValueError("Invalid model artifact format; expected dictionary bundle.")
        return cls(bundle)

    def predict_dataframe(
        self,
        df: pd.DataFrame,
        *,
        threshold: float | None = None,
    ) -> pd.DataFrame:
        """Score a DataFrame of customer features and return probabilities and risk tiers."""
        effective_threshold = self.decision_threshold if threshold is None else float(threshold)
        if not (0.0 <= effective_threshold <= 1.0):
            raise ValueError("Decision threshold must be between 0.0 and 1.0.")
        validated = validate_feature_dataframe(df)
        features = validated[list(self.required_features)]
        probs = self.pipeline.predict_proba(features)[:, 1]

        output = pd.DataFrame(index=validated.index)
        if ID_COLUMN in df.columns:
            output[ID_COLUMN] = df[ID_COLUMN].astype(str)
        output["churn_probability"] = [round(float(p), 4) for p in probs]
        output["predicted_churn"] = [int(p >= effective_threshold) for p in probs]
        output["risk_tier"] = [classify_risk_tier(float(p)) for p in probs]
        return output

    def predict_record(
        self,
        record: dict[str, Any],
        *,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """Score a single customer feature dictionary."""
        frame = pd.DataFrame([record])
        scored = self.predict_dataframe(frame, threshold=threshold)
        return scored.iloc[0].to_dict()

    def predict_csv(
        self,
        input_csv: str | Path,
        *,
        output_csv: str | Path | None = None,
        threshold: float | None = None,
    ) -> pd.DataFrame:
        """Score a CSV batch of customers and optionally write predictions to CSV."""
        df = pd.read_csv(input_csv)
        scored = self.predict_dataframe(df, threshold=threshold)
        if output_csv is not None:
            target = Path(output_csv)
            target.parent.mkdir(parents=True, exist_ok=True)
            scored.to_csv(target, index=False)
        return scored
