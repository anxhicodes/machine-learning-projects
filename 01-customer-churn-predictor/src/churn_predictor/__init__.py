"""Customer churn prediction package."""

from .benchmark import (
    BENCHMARK_MODES,
    BenchmarkReport,
    benchmark_http_endpoint,
    render_benchmark_markdown,
)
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
from .metrics import InferenceMetricsRegistry
from .predict import ChurnPredictor, classify_risk_tier
from .serving import ChurnServingApp, create_fastapi_app, create_http_server, serve_http
from .train import ComparisonResult, TrainingResult, build_model_pipeline, compare_models, train_and_evaluate

__version__ = "1.2.0"

__all__ = [
    "ALL_NUMERIC_FEATURES",
    "BENCHMARK_MODES",
    "BenchmarkReport",
    "ChurnFeatureEngineer",
    "ChurnPredictor",
    "ChurnServingApp",
    "ComparisonResult",
    "DEFAULT_BENCHMARK_MODELS",
    "EvaluationMetrics",
    "InferenceMetricsRegistry",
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
    "benchmark_http_endpoint",
    "build_model_pipeline",
    "build_preprocessor",
    "classify_risk_tier",
    "compare_models",
    "compute_calibration_summary",
    "create_fastapi_app",
    "create_http_server",
    "generate_synthetic_churn_dataset",
    "load_training_dataset",
    "optimize_decision_threshold",
    "render_benchmark_markdown",
    "serve_http",
    "train_and_evaluate",
    "validate_feature_dataframe",
]
