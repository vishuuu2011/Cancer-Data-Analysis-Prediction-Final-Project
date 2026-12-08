"""
Unit Tests for Section 1 — Data Collection (`src/data_loader.py`).

Verifies raw dataset files, dimensions (569 x 32), column names, data types,
missing values (0), duplicates (0), and Benign/Malignant counts (357 / 212).
"""

from __future__ import annotations

import unittest

from src.data_loader import (
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    RAW_COLUMNS,
    RAW_DATA_DIR,
    inspect_dataset,
    load_raw_dataset,
)


class TestDataCollection(unittest.TestCase):
    """Verify raw WDBC dataset integrity and inspection outputs."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_raw_dataset(download_if_missing=False)

    def test_raw_files_and_documentation_exist(self) -> None:
        """Original UCI data, names, CSV mirror, and license docs must exist."""
        self.assertTrue((RAW_DATA_DIR / "wdbc.data").exists())
        self.assertTrue((RAW_DATA_DIR / "wdbc.names").exists())
        self.assertTrue((RAW_DATA_DIR / "wdbc_raw.csv").exists())
        self.assertTrue((PROJECT_ROOT / "DATASET_SOURCE_AND_LICENSE.md").exists())

    def test_dataset_dimensions_and_columns(self) -> None:
        """Dataset must have 569 rows, 32 columns, and 30 diagnostic features."""
        self.assertEqual(self.df.shape, (569, 32))
        self.assertEqual(list(self.df.columns), RAW_COLUMNS)
        self.assertEqual(len(FEATURE_COLUMNS), 30)

    def test_no_missing_or_duplicate_records(self) -> None:
        """Raw WDBC dataset should have zero missing values and zero duplicates."""
        self.assertEqual(int(self.df.isnull().sum().sum()), 0)
        self.assertEqual(int(self.df.duplicated().sum()), 0)
        self.assertEqual(int(self.df["id"].duplicated().sum()), 0)

    def test_target_labels_and_counts(self) -> None:
        """Target column `diagnosis` must contain exactly 357 B and 212 M."""
        self.assertEqual(set(self.df["diagnosis"].unique()), {"B", "M"})
        counts = self.df["diagnosis"].value_counts().to_dict()
        self.assertEqual(counts["B"], 357)
        self.assertEqual(counts["M"], 212)

    def test_inspect_dataset_matches_dataframe(self) -> None:
        """`inspect_dataset()` summary must match the actual DataFrame values."""
        details = inspect_dataset(self.df)
        self.assertEqual(details["num_rows"], 569)
        self.assertEqual(details["num_columns"], 32)
        self.assertEqual(details["num_features"], 30)
        self.assertEqual(details["diagnosis_counts"], {"B": 357, "M": 212})
        self.assertEqual(details["missing_values_total"], 0)


if __name__ == "__main__":
    unittest.main()
