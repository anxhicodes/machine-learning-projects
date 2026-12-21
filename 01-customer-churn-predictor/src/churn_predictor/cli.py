"""Command-line interface for sample generation, training, and churn inference."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path

from .config import SUPPORTED_MODELS, TrainingConfig
from .data import generate_synthetic_churn_dataset, load_training_dataset
from .predict import ChurnPredictor
from .train import train_and_evaluate


def build_parser() -> argparse.ArgumentParser:
    """Construct the churn-predictor CLI parser."""
    parser = argparse.ArgumentParser(
        prog="churn-predictor",
        description="Reproducible scikit-learn customer churn training, evaluation, and inference CLI.",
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
    train_parser.add_argument("--test-size", type=float, default=0.2, help="Holdout test fraction.")
    train_parser.add_argument("--cv-folds", type=int, default=5, help="Stratified CV fold count.")
    train_parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold.")
    train_parser.add_argument("--seed", type=int, default=42, help="Random seed.")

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

    return parser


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
        config = TrainingConfig(
            model_name=args.model,
            test_size=args.test_size,
            cv_folds=args.cv_folds,
            random_state=args.seed,
            decision_threshold=args.threshold,
        )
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
                    "artifact_path": result.artifact_path,
                    "holdout_metrics": result.metrics.to_dict(),
                    "cv_roc_auc": result.cross_validation["roc_auc"],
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

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
