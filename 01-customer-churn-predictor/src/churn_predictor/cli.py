"""Command-line interface for sample generation, training, benchmarking, and churn inference."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path

from .benchmark import (
    BENCHMARK_MODES,
    benchmark_http_endpoint,
    render_benchmark_markdown,
)
from .config import (
    DEFAULT_BENCHMARK_MODELS,
    SELECTION_METRICS,
    SUPPORTED_MODELS,
    THRESHOLD_OBJECTIVES,
    TrainingConfig,
)
from .data import generate_synthetic_churn_dataset, load_training_dataset
from .predict import ChurnPredictor
from .serving import DEFAULT_MAX_BATCH_SIZE, serve_http
from .train import compare_models, train_and_evaluate


def _add_training_hyperparameter_args(parser: argparse.ArgumentParser) -> None:
    """Attach shared split, CV, and threshold-optimization arguments to a subparser."""
    parser.add_argument("--test-size", type=float, default=0.2, help="Holdout test fraction.")
    parser.add_argument("--cv-folds", type=int, default=5, help="Stratified CV fold count.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Default decision threshold.")
    parser.add_argument(
        "--optimize-threshold",
        action="store_true",
        help="Optimize decision threshold via out-of-fold CV probabilities.",
    )
    parser.add_argument(
        "--threshold-objective",
        choices=THRESHOLD_OBJECTIVES,
        default="f1",
        help="Objective for threshold optimization (default: f1).",
    )
    parser.add_argument(
        "--offer-cost",
        type=float,
        default=25.0,
        help="Retention outreach cost per flagged customer (default: 25.0).",
    )
    parser.add_argument(
        "--churn-loss",
        type=float,
        default=250.0,
        help="Estimated lifetime revenue loss per missed churner (default: 250.0).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")


def build_parser() -> argparse.ArgumentParser:
    """Construct the churn-predictor CLI parser."""
    parser = argparse.ArgumentParser(
        prog="churn-predictor",
        description="Reproducible scikit-learn customer churn training, benchmarking, and inference CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    sample_parser = subparsers.add_parser(
        "generate-sample",
        help="Generate a deterministic synthetic customer churn CSV dataset.",
    )
    sample_parser.add_argument("--output", required=True, help="Output CSV path.")
    sample_parser.add_argument("--rows", type=int, default=360, help="Number of rows (default: 360).")
    sample_parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")

    train_parser = subparsers.add_parser(
        "train",
        help="Train a churn model with stratified CV and write evaluation reports.",
    )
    train_parser.add_argument("--data", required=True, help="Input training CSV path.")
    train_parser.add_argument(
        "--model",
        choices=SUPPORTED_MODELS,
        default="random_forest",
        help="Classifier algorithm (default: random_forest).",
    )
    train_parser.add_argument(
        "--artifact-out",
        default="artifacts/churn_model.joblib",
        help="Destination path for serialized joblib bundle.",
    )
    train_parser.add_argument(
        "--report-json",
        default="reports/evaluation.json",
        help="Destination path for JSON evaluation report.",
    )
    train_parser.add_argument(
        "--report-md",
        default="reports/evaluation.md",
        help="Destination path for Markdown evaluation report.",
    )
    _add_training_hyperparameter_args(train_parser)

    compare_parser = subparsers.add_parser(
        "compare",
        help="Benchmark multiple churn models on a shared split and persist the best bundle.",
    )
    compare_parser.add_argument("--data", required=True, help="Input training CSV path.")
    compare_parser.add_argument(
        "--models",
        nargs="+",
        choices=SUPPORTED_MODELS,
        default=list(DEFAULT_BENCHMARK_MODELS),
        help="Candidate models to benchmark.",
    )
    compare_parser.add_argument(
        "--selection-metric",
        choices=SELECTION_METRICS,
        default="roc_auc",
        help="Holdout metric used to select the winning model (default: roc_auc).",
    )
    compare_parser.add_argument(
        "--artifact-out",
        default="artifacts/best_churn_model.joblib",
        help="Destination path for winning model joblib bundle.",
    )
    compare_parser.add_argument(
        "--report-json",
        default="reports/model_comparison.json",
        help="Destination path for JSON comparison report.",
    )
    compare_parser.add_argument(
        "--report-md",
        default="reports/model_comparison.md",
        help="Destination path for Markdown comparison report.",
    )
    _add_training_hyperparameter_args(compare_parser)

    predict_parser = subparsers.add_parser(
        "predict",
        help="Score a CSV batch or single JSON record using a trained model artifact.",
    )
    predict_parser.add_argument("--artifact", required=True, help="Path to joblib model artifact.")
    predict_parser.add_argument("--input-csv", default=None, help="Input CSV file for batch scoring.")
    predict_parser.add_argument("--output-csv", default=None, help="Optional CSV output path.")
    predict_parser.add_argument(
        "--record-json",
        default=None,
        help="Inline JSON object representing a single customer record.",
    )
    predict_parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional override for decision threshold.",
    )

    serve_parser = subparsers.add_parser(
        "serve",
        help="Start the REST inference and Prometheus/JSON observability HTTP server.",
    )
    serve_parser.add_argument("--artifact", required=True, help="Path to joblib model artifact.")
    serve_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host interface (default: 127.0.0.1).",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind TCP port (default: 8000).",
    )
    serve_parser.add_argument(
        "--max-batch-size",
        type=int,
        default=DEFAULT_MAX_BATCH_SIZE,
        help=f"Maximum records allowed per /predict/batch call (default: {DEFAULT_MAX_BATCH_SIZE}).",
    )

    bench_parser = subparsers.add_parser(
        "benchmark",
        help="Run concurrent HTTP load benchmarks against a running churn REST server.",
    )
    bench_parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000",
        help="Base URL of the running churn serving endpoint (default: http://127.0.0.1:8000).",
    )
    bench_parser.add_argument(
        "--requests",
        type=int,
        default=40,
        help="Total HTTP inference requests to issue (default: 40).",
    )
    bench_parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Concurrent client worker threads (default: 4).",
    )
    bench_parser.add_argument(
        "--mode",
        choices=BENCHMARK_MODES,
        default="single",
        help="Target endpoint mode: single (/predict) or batch (/predict/batch).",
    )
    bench_parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Number of records per request when --mode batch is selected (default: 10).",
    )
    bench_parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="Per-request HTTP timeout in seconds (default: 5.0).",
    )
    bench_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for synthetic benchmark payloads (default: 42).",
    )
    bench_parser.add_argument(
        "--format",
        choices=("json", "markdown"),
        default="json",
        help="Report output format (default: json).",
    )
    bench_parser.add_argument(
        "--output",
        default=None,
        help="Optional file path to write the benchmark report.",
    )

    return parser


def _training_config_from_args(args: argparse.Namespace, *, model_name: str) -> TrainingConfig:
    """Build TrainingConfig from parsed CLI arguments."""
    return TrainingConfig(
        model_name=model_name,
        test_size=args.test_size,
        cv_folds=args.cv_folds,
        random_state=args.seed,
        decision_threshold=args.threshold,
        optimize_threshold=bool(args.optimize_threshold),
        threshold_objective=args.threshold_objective,
        offer_cost=args.offer_cost,
        churn_loss=args.churn_loss,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "generate-sample":
        df = generate_synthetic_churn_dataset(n_samples=args.rows, seed=args.seed)
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(target, index=False)
        print(f"Generated {len(df)} rows at {target} (churn_rate={df['churn'].mean():.2%}).")
        return 0

    if args.command == "train":
        df = load_training_dataset(args.data)
        config = _training_config_from_args(args, model_name=args.model)
        result = train_and_evaluate(
            df,
            config=config,
            artifact_path=args.artifact_out,
            report_json_path=args.report_json,
            report_md_path=args.report_md,
        )
        print(
            json.dumps(
                {
                    "model_name": result.model_name,
                    "decision_threshold": result.decision_threshold,
                    "artifact_path": result.artifact_path,
                    "holdout_metrics": result.metrics.to_dict(),
                    "cv_roc_auc": result.cross_validation["roc_auc"],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "compare":
        df = load_training_dataset(args.data)
        config = _training_config_from_args(args, model_name=args.models[0])
        comparison = compare_models(
            df,
            models=args.models,
            config=config,
            selection_metric=args.selection_metric,
            artifact_path=args.artifact_out,
            report_json_path=args.report_json,
            report_md_path=args.report_md,
        )
        print(
            json.dumps(
                {
                    "best_model": comparison.best_model,
                    "selection_metric": comparison.selection_metric,
                    "decision_threshold": comparison.best_result.decision_threshold,
                    "artifact_path": comparison.artifact_path,
                    "benchmark": [
                        {
                            "model_name": item.model_name,
                            "cv_roc_auc": item.cross_validation["roc_auc"]["mean"],
                            "holdout_roc_auc": item.metrics.roc_auc,
                            "f1": item.metrics.f1,
                            "brier_score": item.metrics.brier_score,
                            "net_savings": item.metrics.net_savings,
                            "decision_threshold": item.decision_threshold,
                        }
                        for item in comparison.results
                    ],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "predict":
        predictor = ChurnPredictor.from_artifact(args.artifact)
        if args.record_json:
            record = json.loads(args.record_json)
            prediction = predictor.predict_record(record, threshold=args.threshold)
            print(json.dumps(prediction, indent=2))
            return 0
        if args.input_csv:
            scored = predictor.predict_csv(
                args.input_csv,
                output_csv=args.output_csv,
                threshold=args.threshold,
            )
            if args.output_csv:
                print(f"Scored {len(scored)} row(s) -> {args.output_csv}")
            else:
                print(scored.to_json(orient="records", indent=2))
            return 0
        parser.error("Provide either --input-csv or --record-json for predict.")

    if args.command == "serve":
        serve_http(
            args.artifact,
            host=args.host,
            port=args.port,
            max_batch_size=args.max_batch_size,
        )
        return 0

    if args.command == "benchmark":
        report = benchmark_http_endpoint(
            args.url,
            requests_count=args.requests,
            concurrency=args.concurrency,
            mode=args.mode,
            batch_size=args.batch_size,
            timeout_seconds=args.timeout,
            seed=args.seed,
        )
        rendered = (
            render_benchmark_markdown(report)
            if args.format == "markdown"
            else json.dumps(report.to_dict(), indent=2)
        )
        if args.output:
            target = Path(args.output)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(
                rendered if rendered.endswith("\n") else rendered + "\n",
                encoding="utf-8",
            )
        print(rendered.rstrip("\n"))
        return 0 if report.failed == 0 else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
