"""Leak-free scikit-learn feature engineering and ColumnTransformer preprocessing."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import ALL_NUMERIC_FEATURES, RAW_CATEGORICAL_FEATURES, REQUIRED_FEATURE_COLUMNS


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Derives domain-specific customer behavior and risk features without data leakage."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> ChurnFeatureEngineer:
        """Stateless transformer fitting signature required by scikit-learn pipelines."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Compute engineered churn signals on a copy of the feature DataFrame."""
        df = X.copy()
        tenure_safe = np.maximum(pd.to_numeric(df["tenure_months"], errors="coerce").fillna(0.0), 1.0)
        monthly = pd.to_numeric(df["monthly_charges"], errors="coerce").fillna(0.0)
        total = pd.to_numeric(df["total_charges"], errors="coerce").fillna(0.0)
        tickets = pd.to_numeric(df["support_tickets_90d"], errors="coerce").fillna(0.0)
        usage = pd.to_numeric(df["avg_weekly_usage_hours"], errors="coerce").fillna(0.0)
        late = pd.to_numeric(df["late_payments_12m"], errors="coerce").fillna(0.0)

        avg_spend = total / tenure_safe
        charge_delta_ratio = np.where(avg_spend > 0.0, monthly / np.maximum(avg_spend, 1.0), 1.0)
        tickets_per_month = tickets / tenure_safe
        is_short_tenure = (pd.to_numeric(df["tenure_months"], errors="coerce").fillna(0.0) <= 6.0).astype(float)

        payment_series = df["payment_method"].astype("string").str.strip().str.lower().fillna("")
        autopay_flag = payment_series.isin(["credit_card", "bank_transfer"]).astype(float)
        engagement_risk = (tickets + 1.5 * late) / np.maximum(usage, 1.0)

        df["avg_monthly_spend"] = np.round(avg_spend, 4)
        df["charge_delta_ratio"] = np.round(charge_delta_ratio, 4)
        df["tickets_per_tenure_month"] = np.round(tickets_per_month, 4)
        df["is_short_tenure"] = is_short_tenure
        df["autopay_flag"] = autopay_flag
        df["engagement_risk_score"] = np.round(engagement_risk, 4)
        return df

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Expose output column names for downstream inspection."""
        base = list(input_features) if input_features is not None else list(REQUIRED_FEATURE_COLUMNS)
        engineered = [
            "avg_monthly_spend",
            "charge_delta_ratio",
            "tickets_per_tenure_month",
            "is_short_tenure",
            "autopay_flag",
            "engagement_risk_score",
        ]
        for col in engineered:
            if col not in base:
                base.append(col)
        return np.array(base, dtype=object)


def build_preprocessor() -> Pipeline:
    """Build full leak-free feature engineering and encoding preprocessing pipeline."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, list(ALL_NUMERIC_FEATURES)),
            ("cat", categorical_pipeline, list(RAW_CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("feature_engineer", ChurnFeatureEngineer()),
            ("column_transformer", column_transformer),
        ]
    )
