"""Customer churn prediction package."""

from .config import (
    ALL_NUMERIC_FEATURES,
    RAW_CATEGORICAL_FEATURES,
    RAW_NUMERIC_FEATURES,
    REQUIRED_FEATURE_COLUMNS,
    SUPPORTED_MODELS,
    TARGET_COLUMN,
    TrainingConfig,
)
from .data import (
    SchemaValidationError,
    generate_synthetic_churn_dataset,
    load_training_dataset,
    validate_feature_dataframe,
)
from .features import ChurnFeatureEngineer, build_preprocessor
from .predict import ChurnPredictor, classify_risk_tier
from .train import TrainingResult, build_model_pipeline, train_and_evaluate

__version__ = "0.1.0"

__all__ = [
    "ALL_NUMERIC_FEATURES",
    "ChurnFeatureEngineer",
    "ChurnPredictor",
    "RAW_CATEGORICAL_FEATURES",
    "RAW_NUMERIC_FEATURES",
    "REQUIRED_FEATURE_COLUMNS",
    "SUPPORTED_MODELS",
    "SchemaValidationError",
    "TARGET_COLUMN",
    "TrainingConfig",
    "TrainingResult",
    "__version__",
    "build_model_pipeline",
    "build_preprocessor",
    "classify_risk_tier",
    "generate_synthetic_churn_dataset",
    "load_training_dataset",
    "train_and_evaluate",
    "validate_feature_dataframe",
]
