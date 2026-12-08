"""
Data Collection Module for the Cancer Data Analysis and Prediction Project.

This module downloads the official Breast Cancer Wisconsin (Diagnostic) Dataset
(WDBC) and its documentation from the UCI Machine Learning Repository, stores
the raw files in `dataset/raw/`, and provides reusable helper functions to load
and inspect the dataset using Pandas.

Why we use these libraries:
- `pathlib.Path`: Provides clean, cross-platform file paths (works on Windows,
  Linux, macOS, and Google Colab without hardcoded local paths).
- `requests`: Downloads the dataset files reliably from the official UCI URL.
- `pandas`: Loads tabular data into a DataFrame for easy inspection and analysis.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pandas as pd
import requests

# Official UCI Machine Learning Repository URLs for WDBC
UCI_WDBC_DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "breast-cancer-wisconsin/wdbc.data"
)
UCI_WDBC_NAMES_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "breast-cancer-wisconsin/wdbc.names"
)

# Project directory resolution using pathlib (relative to this file)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "dataset" / "raw"
RAW_DATA_FILE = RAW_DATA_DIR / "wdbc.data"
RAW_NAMES_FILE = RAW_DATA_DIR / "wdbc.names"
RAW_CSV_FILE = RAW_DATA_DIR / "wdbc_raw.csv"

# 10 base nuclear features measured for each cell nucleus
BASE_FEATURES = [
    "radius",
    "texture",
    "perimeter",
    "area",
    "smoothness",
    "compactness",
    "concavity",
    "concave_points",
    "symmetry",
    "fractal_dimension",
]

# Full 30 diagnostic feature names (mean, standard error, and worst/largest)
FEATURE_COLUMNS = (
    [f"{feat}_mean" for feat in BASE_FEATURES]
    + [f"{feat}_se" for feat in BASE_FEATURES]
    + [f"{feat}_worst" for feat in BASE_FEATURES]
)

# Complete column list for the raw WDBC dataset (32 columns total)
RAW_COLUMNS = ["id", "diagnosis"] + FEATURE_COLUMNS


def download_wdbc_dataset(
    raw_dir: Path | str = RAW_DATA_DIR,
    force_download: bool = False,
    timeout: int = 30,
) -> dict[str, Path]:
    """
    Download the original WDBC data and documentation files from UCI ML Repository.

    Parameters
    ----------
    raw_dir : Path or str, default=RAW_DATA_DIR
        Directory where raw dataset files will be stored.
    force_download : bool, default=False
        If True, re-download files even if they already exist locally.
    timeout : int, default=30
        HTTP request timeout in seconds.

    Returns
    -------
    dict[str, Path]
        Dictionary containing paths to `data`, `names`, and `csv` files.
    """
    target_dir = Path(raw_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    data_path = target_dir / "wdbc.data"
    names_path = target_dir / "wdbc.names"
    csv_path = target_dir / "wdbc_raw.csv"

    # Download wdbc.data if missing or forced
    if force_download or not data_path.exists():
        response = requests.get(UCI_WDBC_DATA_URL, timeout=timeout)
        response.raise_for_status()
        data_path.write_bytes(response.content)

    # Download wdbc.names documentation if missing or forced
    if force_download or not names_path.exists():
        response = requests.get(UCI_WDBC_NAMES_URL, timeout=timeout)
        response.raise_for_status()
        names_path.write_bytes(response.content)

    # Save a headered CSV copy for convenient viewing and Power BI / Pandas use
    if force_download or not csv_path.exists():
        df = pd.read_csv(data_path, header=None, names=RAW_COLUMNS)
        df.to_csv(csv_path, index=False)

    return {
        "data": data_path,
        "names": names_path,
        "csv": csv_path,
    }


def load_raw_dataset(
    raw_dir: Path | str = RAW_DATA_DIR,
    download_if_missing: bool = True,
) -> pd.DataFrame:
    """
    Load the Breast Cancer Wisconsin Diagnostic Dataset into a Pandas DataFrame.

    Parameters
    ----------
    raw_dir : Path or str, default=RAW_DATA_DIR
        Directory containing the raw WDBC dataset files.
    download_if_missing : bool, default=True
        If True, download from UCI Repository when local files are absent.

    Returns
    -------
    pd.DataFrame
        Raw dataset with 32 columns (`id`, `diagnosis`, and 30 numeric features).
    """
    target_dir = Path(raw_dir)
    data_path = target_dir / "wdbc.data"
    csv_path = target_dir / "wdbc_raw.csv"

    if not data_path.exists():
        if download_if_missing:
            download_wdbc_dataset(raw_dir=target_dir)
        else:
            raise FileNotFoundError(
                f"Raw dataset file not found at {data_path}. "
                "Run download_wdbc_dataset() first."
            )

    # Load directly from the original UCI wdbc.data file with explicit column names
    df = pd.read_csv(data_path, header=None, names=RAW_COLUMNS)

    # Ensure the CSV mirror exists for convenience
    if not csv_path.exists():
        df.to_csv(csv_path, index=False)

    return df


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """
    Compute key structural and statistical inspection details for the raw dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Raw WDBC DataFrame loaded via `load_raw_dataset()`.

    Returns
    -------
    dict[str, Any]
        Dictionary containing shape, columns, dtypes, info string,
        head/tail previews, summary statistics, and diagnosis counts.
    """
    info_buffer = io.StringIO()
    df.info(buf=info_buffer)

    diagnosis_counts = df["diagnosis"].value_counts().to_dict()
    benign_count = int(diagnosis_counts.get("B", 0))
    malignant_count = int(diagnosis_counts.get("M", 0))

    return {
        "shape": df.shape,
        "num_rows": int(df.shape[0]),
        "num_columns": int(df.shape[1]),
        "num_features": len(FEATURE_COLUMNS),
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "info": info_buffer.getvalue(),
        "head": df.head(5),
        "tail": df.tail(5),
        "summary_stats": df.describe().T,
        "diagnosis_counts": {
            "B": benign_count,
            "M": malignant_count,
        },
        "missing_values_total": int(df.isnull().sum().sum()),
    }


def print_dataset_report(df: pd.DataFrame) -> None:
    """
    Print a structured Section 1 Data Collection inspection report to the console.

    Parameters
    ----------
    df : pd.DataFrame
        Raw WDBC DataFrame.
    """
    details = inspect_dataset(df)

    print("=" * 70)
    print("SECTION 1: DATA COLLECTION — WDBC DATASET INSPECTION")
    print("=" * 70)
    print(f"Dataset Shape       : {details['shape']} "
          f"({details['num_rows']} rows, {details['num_columns']} columns)")
    print(f"Diagnostic Features : {details['num_features']}")
    print(f"Target Variable     : diagnosis ('B' = Benign, 'M' = Malignant)")
    print(
        f"Diagnosis Counts    : Benign (B) = {details['diagnosis_counts']['B']}, "
        f"Malignant (M) = {details['diagnosis_counts']['M']}"
    )
    print(f"Total Missing Values: {details['missing_values_total']}")

    print("\n--- First 5 Records ---")
    print(details["head"])

    print("\n--- Last 5 Records ---")
    print(details["tail"])

    print("\n--- Column Names ---")
    print(details["columns"])

    print("\n--- Data Types ---")
    print(df.dtypes)

    print("\n--- Dataset Info ---")
    print(details["info"])

    print("\n--- Statistical Summary (Transposed) ---")
    print(details["summary_stats"][["count", "mean", "std", "min", "50%", "max"]])


if __name__ == "__main__":
    # Download original UCI dataset and documentation, load it, and display report
    paths = download_wdbc_dataset()
    print(f"Raw files saved at: {paths['data'].parent}")
    raw_df = load_raw_dataset(download_if_missing=False)
    print_dataset_report(raw_df)
