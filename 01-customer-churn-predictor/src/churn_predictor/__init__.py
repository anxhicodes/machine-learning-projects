"""Customer churn prediction package."""

from .config import (
    ALL_NUMERIC_FEATURES,
    DEFAULT_BENCHMARK_MODELS,
    RAW_CATEGORICAL_FEATURES,
    RAW_NUMERIC_FEATURES,
    REQUIRED_FEATURE_COLUMNS,
    SELECTION_METRICS,
    SUPPORTED_MODELS,
    TARGET_COLUMN,
    THRESHOLD_OBJECTIVES,
    TrainingConfig,
)
from .data import (
    SchemaValidationError,
    generate_synthetic_churn_dataset,
    load_training_dataset,
    validate_feature_dataframe,
)
from .evaluate import (
    EvaluationMetrics,
    ThresholdOptimizationResult,
    compute_calibration_summary,
    optimize_decision_threshold,
)
from .features import ChurnFeatureEngineer, build_preprocessor
from .predict import ChurnPredictor, classify_risk_tier
from .train import ComparisonResult, TrainingResult, build_model_pipeline, compare_models, train_and_evaluate

__version__ = "1.0.0"

__all__ = [
    "ALL_NUMERIC_FEATURES",
    "ChurnFeatureEngineer",
    "ChurnPredictor",
    "ComparisonResult",
    "DEFAULT_BENCHMARK_MODELS",
    "EvaluationMetrics",
    "RAW_CATEGORICAL_FEATURES",
    "RAW_NUMERIC_FEATURES",
    "REQUIRED_FEATURE_COLUMNS",
    "SELECTION_METRICS",
    "SUPPORTED_MODELS",
    "SchemaValidationError",
    "TARGET_COLUMN",
    "THRESHOLD_OBJECTIVES",
    "ThresholdOptimizationResult",
    "TrainingConfig",
    "TrainingResult",
    "__version__",
    "build_model_pipeline",
    "build_preprocessor",
    "classify_risk_tier",
    "compare_models",
    "compute_calibration_summary",
    "generate_synthetic_churn_dataset",
    "load_training_dataset",
    "optimize_decision_threshold",
    "train_and_evaluate",
    "validate_feature_dataframe",
]
