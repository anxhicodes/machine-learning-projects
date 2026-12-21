"""Dataset loading, schema validation, and deterministic sample data generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    ID_COLUMN,
    RAW_CATEGORICAL_FEATURES,
    RAW_NUMERIC_FEATURES,
    REQUIRED_FEATURE_COLUMNS,
    TARGET_COLUMN,
)


class SchemaValidationError(ValueError):
    """Raised when an input churn dataset violates expected schema or domain bounds."""


_TRUTHY_LABELS = {"1", "true", "yes", "y", "churn", "churned"}
_FALSY_LABELS = {"0", "false", "no", "n", "retained", "active"}


def normalize_target_series(series: pd.Series) -> pd.Series:
    """Convert binary churn labels (0/1, Yes/No, True/False) into integers 0 or 1."""
    normalized: list[int] = []
    for idx, val in enumerate(series):
        if pd.isna(val):
            raise SchemaValidationError(f"Target column '{TARGET_COLUMN}' contains null at row {idx}.")
        if isinstance(val, bool):
            normalized.append(int(val))
            continue
        if isinstance(val, (int, np.integer)) and int(val) in (0, 1):
            normalized.append(int(val))
            continue
        if isinstance(val, (float, np.floating)) and float(val) in (0.0, 1.0):
            normalized.append(int(val))
            continue
        text = str(val).strip().lower()
        if text in _TRUTHY_LABELS:
            normalized.append(1)
        elif text in _FALSY_LABELS:
            normalized.append(0)
        else:
            raise SchemaValidationError(
                f"Unrecognized target value {val!r} at row {idx}; expected binary 0/1 or Yes/No."
            )
    return pd.Series(normalized, index=series.index, name=TARGET_COLUMN, dtype="int64")


def validate_feature_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and coerce input feature columns prior to model training or scoring."""
    if df.empty:
        raise SchemaValidationError("Input dataset must contain at least one row.")

    missing = [col for col in REQUIRED_FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise SchemaValidationError(f"Missing required feature columns: {missing}")

    cleaned = df.copy()
    for col in RAW_NUMERIC_FEATURES:
        coerced = pd.to_numeric(cleaned[col], errors="coerce")
        if coerced.isna().all():
            raise SchemaValidationError(f"Numeric column '{col}' contains no valid numbers.")
        if (coerced.dropna() < 0).any():
            raise SchemaValidationError(f"Numeric column '{col}' cannot contain negative values.")
        cleaned[col] = coerced

    for col in RAW_CATEGORICAL_FEATURES:
        cleaned[col] = cleaned[col].astype("string").str.strip()

    return cleaned


def load_training_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load and validate a labeled customer churn CSV dataset."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    raw_df = pd.read_csv(path)
    if TARGET_COLUMN not in raw_df.columns:
        raise SchemaValidationError(f"Training dataset missing target column '{TARGET_COLUMN}'.")

    validated = validate_feature_dataframe(raw_df)
    validated[TARGET_COLUMN] = normalize_target_series(raw_df[TARGET_COLUMN])
    if validated[TARGET_COLUMN].nunique() < 2:
        raise SchemaValidationError("Training dataset must contain both churn (1) and retained (0) classes.")
    return validated


def generate_synthetic_churn_dataset(n_samples: int = 360, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic, deterministic SaaS/telecom customer churn dataset."""
    if n_samples < 40:
        raise ValueError("n_samples must be at least 40 to support stratified splitting.")

    rng = np.random.default_rng(seed)
    contracts = np.array(["month_to_month", "one_year", "two_year"])
    payments = np.array(["electronic_check", "credit_card", "bank_transfer", "mailed_check"])
    tiers = np.array(["basic", "standard", "premium"])
    tech_support_vals = np.array(["yes", "no"])

    contract_choice = rng.choice(contracts, size=n_samples, p=[0.52, 0.26, 0.22])
    payment_choice = rng.choice(payments, size=n_samples, p=[0.35, 0.28, 0.25, 0.12])
    tier_choice = rng.choice(tiers, size=n_samples, p=[0.35, 0.45, 0.20])
    tech_support_choice = rng.choice(tech_support_vals, size=n_samples, p=[0.42, 0.58])

    tenure = np.where(
        contract_choice == "two_year",
        rng.integers(18, 72, size=n_samples),
        np.where(
            contract_choice == "one_year",
            rng.integers(8, 54, size=n_samples),
            rng.integers(1, 36, size=n_samples),
        ),
    )

    tier_base = np.where(tier_choice == "premium", 95.0, np.where(tier_choice == "standard", 65.0, 35.0))
    monthly_charges = np.round(np.clip(tier_base + rng.normal(0.0, 10.0, size=n_samples), 20.0, 150.0), 2)
    total_charges = np.round(
        np.maximum(monthly_charges, tenure * monthly_charges * rng.uniform(0.92, 1.06, size=n_samples)),
        2,
    )
    support_tickets = rng.poisson(lam=np.where(contract_choice == "month_to_month", 2.1, 0.9), size=n_samples)
    weekly_usage = np.round(
        np.clip(rng.normal(loc=np.where(tier_choice == "premium", 16.0, 10.5), scale=5.0, size=n_samples), 0.5, 45.0),
        1,
    )
    late_payments = rng.poisson(lam=np.where(payment_choice == "electronic_check", 1.1, 0.35), size=n_samples)

    # Underlying log-odds model for realistic non-trivial signal
    logits = (
        -0.80
        + np.where(contract_choice == "month_to_month", 1.65, np.where(contract_choice == "one_year", -0.45, -1.75))
        + np.where(payment_choice == "electronic_check", 0.75, -0.35)
        + np.where(tech_support_choice == "no", 0.65, -0.45)
        + 0.75 * (support_tickets >= 3)
        + 0.85 * (late_payments >= 2)
        + 0.032 * (monthly_charges - 60.0)
        - 0.065 * tenure
        - 0.14 * weekly_usage
        + rng.normal(0.0, 0.20, size=n_samples)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    churn = (rng.uniform(0.0, 1.0, size=n_samples) < probs).astype(int)

    rows: dict[str, Any] = {
        ID_COLUMN: [f"CUST-{idx + 1:04d}" for idx in range(n_samples)],
        "tenure_months": tenure,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "support_tickets_90d": support_tickets,
        "avg_weekly_usage_hours": weekly_usage,
        "late_payments_12m": late_payments,
        "contract_type": contract_choice,
        "payment_method": payment_choice,
        "subscription_tier": tier_choice,
        "has_tech_support": tech_support_choice,
        TARGET_COLUMN: churn,
    }
    return pd.DataFrame(rows)
