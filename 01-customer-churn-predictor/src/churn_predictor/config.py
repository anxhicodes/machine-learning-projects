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

SUPPORTED_MODELS: tuple[str, ...] = (
    "logistic_regression",
    "random_forest",
    "gradient_boosting",
    "hist_gradient_boosting",
)

DEFAULT_BENCHMARK_MODELS: tuple[str, ...] = (
    "logistic_regression",
    "random_forest",
    "hist_gradient_boosting",
)

THRESHOLD_OBJECTIVES: tuple[str, ...] = ("f1", "cost_benefit", "youden")
SELECTION_METRICS: tuple[str, ...] = ("roc_auc", "pr_auc", "f1", "brier_score", "net_savings")


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters and split configuration for reproducible churn training."""

    model_name: str = "random_forest"
    test_size: float = 0.2
    cv_folds: int = 5
    random_state: int = 42
    decision_threshold: float = 0.5
    optimize_threshold: bool = False
    threshold_objective: str = "f1"
    offer_cost: float = 25.0
    churn_loss: float = 250.0
