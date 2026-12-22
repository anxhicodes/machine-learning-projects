# Machine Learning Projects

A collection of reproducible, end-to-end machine learning workflows covering feature engineering, cross-validation, model evaluation, artifact versioning, and batch/real-time inference, built progressively as part of my [`developer-portfolio`](https://github.com/anxhicodes/developer-portfolio).

## Projects

| # | Project | Level | Stack | Status |
| :--- | :--- | :--- | :--- | :--- |
| 01 | [`01-customer-churn-predictor`](./01-customer-churn-predictor) | Level 2 — Intermediate | Python 3.13, `scikit-learn`, `pandas`, `numpy`, `joblib`, Docker, REST/Prometheus serving & benchmarking, `unittest` | Complete (v1.2 + CI) |

## Repository Conventions

- Each project lives in its own self-contained folder with `src/`, `examples/`, `tests/`, `requirements.txt`, and `README.md`.
- Training pipelines enforce strict train/test splitting and leak-free `scikit-learn` `ColumnTransformer` preprocessing.
- Commits follow [Conventional Commits](https://www.conventionalcommits.org/).

## License

MIT License — see [`LICENSE`](./LICENSE).
