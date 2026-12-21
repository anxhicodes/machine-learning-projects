"""Configuration constants and dataclasses for customer churn modeling."""

from __future__ import annotations

from dataclasses import dataclass

TARGET_COLUMN = "churn"
ID_COLUMN = "customer_id"

RAW_NUMERIC_FEATURES: tuple[str, ...] = (
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "support_tickets_90d",
    "avg_weekly_usage_hours",
    "late_payments_12m",
)

RAW_CATEGORICAL_FEATURES: tuple[str, ...] = (
    "contract_type",
    "payment_method",
    "subscription_tier",
    "has_tech_support",
)

REQUIRED_FEATURE_COLUMNS: tuple[str, ...] = RAW_NUMERIC_FEATURES + RAW_CATEGORICAL_FEATURES

ENGINEERED_NUMERIC_FEATURES: tuple[str, ...] = (
    "avg_monthly_spend",
    "charge_delta_ratio",
    "tickets_per_tenure_month",
    "is_short_tenure",
    "autopay_flag",
    "engagement_risk_score",
)

ALL_NUMERIC_FEATURES: tuple[str, ...] = RAW_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES

SUPPORTED_MODELS: tuple[str, ...] = ("logistic_regression", "random_forest")


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters and split configuration for reproducible churn training."""

    model_name: str = "random_forest"
    test_size: float = 0.2
    cv_folds: int = 5
    random_state: int = 42
    decision_threshold: float = 0.5
