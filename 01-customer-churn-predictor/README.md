# Customer Churn Predictor (`01-customer-churn-predictor`)

An end-to-end **scikit-learn** machine learning pipeline (`v1.1.0`) for subscription customer churn prediction featuring domain-specific feature engineering, leak-free `ColumnTransformer` preprocessing, multi-model benchmarking, out-of-fold probability threshold optimization, calibration analysis, reproducible batch/single-record inference, and a REST serving + Prometheus/JSON observability endpoint.

Built as **Project #1 (Level 2 — Applied Systems)** in [`machine-learning-projects`](../README.md).

---

## Features

- **Validated Ingestion & Synthetic Benchmark (`data.py`)**:
  - Enforces required numeric/categorical schema, non-negative constraints, and binary churn label normalization (`0/1`, `Yes/No`, `True/False`).
  - Includes deterministic synthetic SaaS/telecom churn dataset generation (`generate-sample`) and a checked-in sample dataset (`examples/customer_churn_sample.csv`).
- **Leak-Free Feature Engineering (`features.py`)**:
  - Custom `ChurnFeatureEngineer` deriving `avg_monthly_spend`, `charge_delta_ratio`, `tickets_per_tenure_month`, `is_short_tenure`, `autopay_flag`, and `engagement_risk_score` inside the `scikit-learn` `Pipeline`.
  - Median imputation + `StandardScaler` for numeric features and most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")` for categorical features.
- **Multi-Model Training, Calibration & Threshold Optimization (`train.py`, `evaluate.py`)**:
  - Supports `logistic_regression`, `random_forest`, `gradient_boosting`, and `hist_gradient_boosting`.
  - Runs `StratifiedKFold` cross-validation on the training split and optimizes probability decision thresholds on out-of-fold CV predictions (`f1`, `cost_benefit` net retention savings, or `youden`) without holdout leakage.
  - Evaluates holdout `accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `pr_auc`, **Brier score**, **log loss**, **Expected Calibration Error (ECE)** across probability reliability bins, confusion matrix, and business net retention savings.
  - `compare` benchmarks candidate models on a shared stratified split, selects the top performer, persists its `.joblib` bundle, and exports JSON/Markdown comparison reports.
- **Reproducible Inference & REST Observability (`predict.py`, `serving.py`, `metrics.py`, `cli.py`)**:
  - Loads versioned `.joblib` artifacts to score CSV batches or single JSON customer records, emitting `churn_probability`, `predicted_churn`, and actionable `risk_tier` (`low`, `medium`, `high`).
  - `serve` starts a multi-threaded HTTP inference server exposing `GET /health`, `GET /ready`, `POST /predict`, `POST /predict/batch`, and `GET /metrics` (Prometheus v0.0.4 text exposition or `?format=json` with request latency percentiles, risk-tier distributions, and mean predicted probability tracking), plus an optional `create_fastapi_app()` ASGI adapter.

---

## Architecture

```text
01-customer-churn-predictor/
├── pyproject.toml
├── requirements.txt
├── README.md
├── examples/
│   └── customer_churn_sample.csv
├── src/
│   └── churn_predictor/
│       ├── __init__.py          # Package exports & version (1.1.0)
│       ├── __main__.py          # `python -m churn_predictor` entrypoint
│       ├── cli.py               # CLI commands (`generate-sample`, `train`, `compare`, `predict`, `serve`)
│       ├── config.py            # Feature lists, model choices & TrainingConfig
│       ├── data.py              # Schema validation & synthetic dataset generator
│       ├── evaluate.py          # Holdout metrics, calibration ECE, threshold tuning & report writers
│       ├── features.py          # ChurnFeatureEngineer & ColumnTransformer pipeline
│       ├── metrics.py           # Thread-safe Prometheus & JSON inference observability registry
│       ├── predict.py           # ChurnPredictor batch & single-record scorer
│       ├── serving.py           # REST inference router, HTTP server & optional FastAPI adapter
│       └── train.py             # Stratified CV, multi-model benchmark & artifact bundling
└── tests/
    ├── __init__.py
    ├── test_cli.py
    ├── test_data_and_features.py
    ├── test_serving.py
    └── test_train_and_predict.py
```

---

## Quick Start

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Benchmark Logistic Regression, Random Forest, and HistGradientBoosting with threshold optimization
PYTHONPATH=src .venv/bin/python -m churn_predictor compare \
  --data examples/customer_churn_sample.csv \
  --models logistic_regression random_forest hist_gradient_boosting \
  --selection-metric roc_auc \
  --optimize-threshold \
  --threshold-objective cost_benefit \
  --artifact-out artifacts/best_churn_model.joblib \
  --report-json reports/model_comparison.json \
  --report-md reports/model_comparison.md

# Train a single model with F1-optimized out-of-fold threshold
PYTHONPATH=src .venv/bin/python -m churn_predictor train \
  --data examples/customer_churn_sample.csv \
  --model gradient_boosting \
  --optimize-threshold \
  --artifact-out artifacts/churn_model.joblib \
  --report-json reports/evaluation.json \
  --report-md reports/evaluation.md

# Run batch scoring on CSV
PYTHONPATH=src .venv/bin/python -m churn_predictor predict \
  --artifact artifacts/best_churn_model.joblib \
  --input-csv examples/customer_churn_sample.csv \
  --output-csv outputs/predictions.csv

# Start the REST inference & Prometheus/JSON metrics server
PYTHONPATH=src .venv/bin/python -m churn_predictor serve \
  --artifact artifacts/best_churn_model.joblib \
  --host 127.0.0.1 \
  --port 8000
```

### REST Inference & Observability Endpoints

- `GET /health` — Service status, uptime, and loaded model artifact metadata
- `GET /ready` — Readiness probe returning active model name and decision threshold
- `POST /predict` — Score a single customer JSON payload (or `{"record": {...}, "threshold": 0.45}`)
- `POST /predict/batch` — Score `{"records": [...], "threshold": ...}` with risk-tier summary counts
- `GET /metrics` — Prometheus v0.0.4 text exposition (default) or structured JSON (`?format=json`)

---

## Running Tests

```bash
.venv/bin/python -m unittest discover -s tests -t . -v
```
