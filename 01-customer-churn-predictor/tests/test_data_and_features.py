"""Unit tests for churn schema validation, sample generation, and feature engineering."""

import pandas as pd
import unittest

from churn_predictor.config import ALL_NUMERIC_FEATURES, REQUIRED_FEATURE_COLUMNS
from churn_predictor.data import (
    SchemaValidationError,
    generate_synthetic_churn_dataset,
    normalize_target_series,
    validate_feature_dataframe,
)
from churn_predictor.features import ChurnFeatureEngineer, build_preprocessor


class TestDataAndFeatures(unittest.TestCase):
    def test_synthetic_dataset_is_deterministic_and_valid(self) -> None:
        df1 = generate_synthetic_churn_dataset(n_samples=120, seed=42)
        df2 = generate_synthetic_churn_dataset(n_samples=120, seed=42)
        pd.testing.assert_frame_equal(df1, df2)
        self.assertEqual(len(df1), 120)
        self.assertTrue(set(REQUIRED_FEATURE_COLUMNS).issubset(df1.columns))
        self.assertEqual(set(df1["churn"].unique()), {0, 1})

    def test_normalize_target_series_supports_labels_and_rejects_invalid(self) -> None:
        parsed = normalize_target_series(pd.Series(["Yes", "no", "1", 0, True, "retained"]))
        self.assertEqual(parsed.tolist(), [1, 0, 1, 0, 1, 0])

        with self.assertRaises(SchemaValidationError):
            normalize_target_series(pd.Series(["Yes", "maybe"]))

    def test_validate_feature_dataframe_rejects_missing_or_negative_columns(self) -> None:
        df = generate_synthetic_churn_dataset(n_samples=60, seed=7)
        with self.assertRaises(SchemaValidationError):
            validate_feature_dataframe(df.drop(columns=["monthly_charges"]))

        bad = df.copy()
        bad.loc[0, "tenure_months"] = -3
        with self.assertRaises(SchemaValidationError):
            validate_feature_dataframe(bad)

    def test_feature_engineer_and_preprocessor_produce_finite_matrix(self) -> None:
        df = generate_synthetic_churn_dataset(n_samples=80, seed=11)
        features = df[list(REQUIRED_FEATURE_COLUMNS)]
        engineered = ChurnFeatureEngineer().fit_transform(features)
        for col in ALL_NUMERIC_FEATURES:
            self.assertIn(col, engineered.columns)

        preprocessor = build_preprocessor()
        matrix = preprocessor.fit_transform(features)
        self.assertEqual(matrix.shape[0], 80)
        self.assertGreater(matrix.shape[1], len(ALL_NUMERIC_FEATURES))


if __name__ == "__main__":
    unittest.main()
