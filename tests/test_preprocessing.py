"""
Unit Tests for Section 2 — Data Preprocessing (`src/preprocessing.py`).

Verifies ID removal, duplicate/missing-value handling, target encoding,
stratified 80:20 splitting, feature order, leakage-free scaling, and saved
processed artifacts.
"""

from __future__ import annotations

import unittest

import joblib
import numpy as np
import pandas as pd

from src.data_loader import FEATURE_COLUMNS, load_raw_dataset
from src.preprocessing import (
    PREPROCESSING_PIPELINE_PATH,
    PROCESSED_DATA_DIR,
    clean_dataset,
    split_and_preprocess,
)


class TestDataPreprocessing(unittest.TestCase):
    """Verify cleaning, stratified splitting, and leakage-free scaling."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_df = load_raw_dataset(download_if_missing=False)
        cls.cleaned_df, cls.summary = clean_dataset(cls.raw_df)
        cls.split_data = split_and_preprocess(
            cls.cleaned_df, test_size=0.20, random_state=42
        )

    def test_id_dropped_and_target_encoded(self) -> None:
        """`id` must be removed and `target` encoded as 0 (B) and 1 (M)."""
        self.assertNotIn("id", self.cleaned_df.columns)
        self.assertIn("target", self.cleaned_df.columns)
        self.assertEqual(set(self.cleaned_df["target"].unique()), {0, 1})
        self.assertTrue((self.cleaned_df.loc[self.cleaned_df["diagnosis"] == "B", "target"] == 0).all())
        self.assertTrue((self.cleaned_df.loc[self.cleaned_df["diagnosis"] == "M", "target"] == 1).all())

    def test_duplicate_and_missing_value_handling(self) -> None:
        """Duplicate removal and median imputation inside pipeline must work safely."""
        dup_df = pd.concat([self.raw_df, self.raw_df.iloc[[0]]], ignore_index=True)
        cleaned_dup, dup_summary = clean_dataset(dup_df)
        self.assertEqual(len(cleaned_dup), 569)
        self.assertEqual(dup_summary["duplicate_rows_removed"], 1)

        # Inject a NaN into a test copy and confirm fitted pipeline imputes cleanly
        pipeline = self.split_data["pipeline"]
        sample = self.split_data["X_test"].iloc[:2].copy()
        sample.iloc[0, 0] = np.nan
        transformed = pipeline.transform(sample)
        self.assertFalse(np.isnan(transformed).any())

    def test_stratified_split_and_feature_order(self) -> None:
        """80:20 stratified split must produce 455 train and 114 test rows with exact feature order."""
        X_train = self.split_data["X_train"]
        X_test = self.split_data["X_test"]
        y_train = self.split_data["y_train"]
        y_test = self.split_data["y_test"]

        self.assertEqual(X_train.shape, (455, 30))
        self.assertEqual(X_test.shape, (114, 30))
        self.assertEqual(list(X_train.columns), FEATURE_COLUMNS)
        self.assertEqual(list(X_test.columns), FEATURE_COLUMNS)

        train_ratio = float(y_train.mean())
        test_ratio = float(y_test.mean())
        self.assertAlmostEqual(train_ratio, test_ratio, delta=0.01)

    def test_leakage_free_scaling(self) -> None:
        """Scaler must be fit only on X_train: train scaled mean ~0, std ~1; test scaled mean != 0."""
        X_train_scaled = self.split_data["X_train_scaled"]
        X_test_scaled = self.split_data["X_test_scaled"]

        self.assertTrue(np.allclose(X_train_scaled.mean(axis=0), 0.0, atol=1e-7))
        self.assertTrue(np.allclose(X_train_scaled.std(axis=0, ddof=0), 1.0, atol=1e-7))
        # Confirm test set was not separately re-fitted (mean won't be identically 0 across all cols)
        self.assertFalse(np.allclose(X_test_scaled.mean(axis=0), 0.0, atol=1e-5))

    def test_processed_files_and_pipeline_saved(self) -> None:
        """Processed CSVs and preprocessing_pipeline.joblib must exist and load cleanly."""
        for fname in ["cleaned_wdbc.csv", "train_data.csv", "test_data.csv", "train_scaled.csv", "test_scaled.csv"]:
            self.assertTrue((PROCESSED_DATA_DIR / fname).exists(), f"Missing {fname}")
        self.assertTrue(PREPROCESSING_PIPELINE_PATH.exists())
        loaded_pipe = joblib.load(PREPROCESSING_PIPELINE_PATH)
        out = loaded_pipe.transform(self.split_data["X_test"].iloc[:3])
        self.assertEqual(out.shape, (3, 30))


if __name__ == "__main__":
    unittest.main()
