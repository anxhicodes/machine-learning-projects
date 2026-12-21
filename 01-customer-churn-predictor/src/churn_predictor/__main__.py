"""Module entrypoint supporting `python -m churn_predictor`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
