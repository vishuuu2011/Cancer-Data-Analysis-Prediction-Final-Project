"""
Data Preprocessing Module for the Cancer Data Analysis and Prediction Project.

This module cleans and prepares the Breast Cancer Wisconsin Diagnostic Dataset
(WDBC) for Machine Learning without data leakage:
1. Loads the raw dataset.
2. Checks missing values and duplicate records (removes duplicates if found).
3. Drops the irrelevant `id` column.
4. Ensures numeric feature columns have `float64` dtype.
5. Encodes the target variable `diagnosis`: Benign ('B') -> 0, Malignant ('M') -> 1.
6. Separates features (X) and target (y).
7. Performs a stratified 80:20 train-test split (`random_state=42`).
8. Builds a Scikit-learn Pipeline (`SimpleImputer` + `StandardScaler`) and fits
   it ONLY on the training data (`X_train`) to prevent data leakage.
9. Saves the fitted preprocessing pipeline (`models/preprocessing_pipeline.joblib`)
   and processed CSV datasets (`dataset/processed/`).

Why we use these tools:
- `SimpleImputer(strategy="median")` + `StandardScaler()` inside a `Pipeline`:
  Guarantees that imputation statistics (medians) and scaling statistics
  (means and standard deviations) are computed strictly from training data and
  reused identically on test data and new prediction inputs.
- `train_test_split(..., stratify=y)`: Preserves the exact class proportion
  (~62.7% Benign, ~37.3% Malignant) in both training and test sets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import FEATURE_COLUMNS, PROJECT_ROOT, load_raw_dataset

PROCESSED_DATA_DIR = PROJECT_ROOT / "dataset" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
PREPROCESSING_PIPELINE_PATH = MODELS_DIR / "preprocessing_pipeline.joblib"

# Explicit target encoding map (Malignant = 1 as positive class, Benign = 0)
DIAGNOSIS_ENCODING = {"B": 0, "M": 1}
DIAGNOSIS_LABELS = {0: "Benign", 1: "Malignant"}


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Clean raw WDBC DataFrame by checking missing values, removing duplicates,
    dropping the `id` column, enforcing numeric types, and encoding `diagnosis`.

    Parameters
    ----------
    df : pd.DataFrame
        Raw WDBC DataFrame containing `id`, `diagnosis`, and 30 feature columns.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, Any]]
        - Cleaned DataFrame with 30 float64 features and integer `target` column.
        - Dictionary summarizing cleaning checks (missing values, duplicates, etc.).
    """
    cleaned = df.copy()

    # 1. Check missing values before cleaning
    missing_before = cleaned.isnull().sum()
    missing_total = int(missing_before.sum())

    # 2. Check and remove exact duplicate rows (and duplicate IDs if any)
    duplicate_rows_count = int(cleaned.duplicated().sum())
    if duplicate_rows_count > 0:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    duplicate_id_count = 0
    if "id" in cleaned.columns:
        duplicate_id_count = int(cleaned["id"].duplicated().sum())
        if duplicate_id_count > 0:
            cleaned = cleaned.drop_duplicates(subset=["id"]).reset_index(drop=True)

    # 3. Drop irrelevant patient ID column (not a diagnostic measurement)
    dropped_columns = []
    if "id" in cleaned.columns:
        cleaned = cleaned.drop(columns=["id"])
        dropped_columns.append("id")

    # 4. Enforce float64 data types on all 30 diagnostic feature columns
    for col in FEATURE_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").astype("float64")

    # 5. Encode target column ('B' -> 0, 'M' -> 1)
    if "diagnosis" not in cleaned.columns:
        raise ValueError("Expected 'diagnosis' column in raw dataset.")

    unknown_labels = set(cleaned["diagnosis"].dropna().unique()) - set(DIAGNOSIS_ENCODING.keys())
    if unknown_labels:
        raise ValueError(f"Unexpected diagnosis labels found: {unknown_labels}")

    cleaned["target"] = cleaned["diagnosis"].map(DIAGNOSIS_ENCODING).astype("int64")

    summary = {
        "rows_before": int(len(df)),
        "rows_after": int(len(cleaned)),
        "missing_values_total": missing_total,
        "missing_by_column": missing_before[missing_before > 0].to_dict(),
        "duplicate_rows_removed": duplicate_rows_count,
        "duplicate_ids_removed": duplicate_id_count,
        "dropped_columns": dropped_columns,
        "feature_count": len(FEATURE_COLUMNS),
        "target_encoding": DIAGNOSIS_ENCODING.copy(),
    }

    return cleaned, summary


def build_preprocessing_pipeline() -> Pipeline:
    """
    Build a reusable Scikit-learn preprocessing pipeline.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Pipeline with median imputation followed by standard scaling.
    """
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def split_and_preprocess(
    cleaned_df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Separate features and target, split into stratified train/test sets,
    and fit preprocessing ONLY on the training features.

    Parameters
    ----------
    cleaned_df : pd.DataFrame
        Cleaned dataset returned by `clean_dataset()`.
    test_size : float, default=0.20
        Proportion of dataset reserved for testing (80:20 split).
    random_state : int, default=42
        Random seed for reproducible splitting.

    Returns
    -------
    dict[str, Any]
        Contains unscaled and scaled train/test DataFrames, target Series,
        and the fitted preprocessing Pipeline.
    """
    # Separate independent variables (X) and encoded target variable (y)
    X = cleaned_df[FEATURE_COLUMNS].copy()
    y = cleaned_df["target"].copy()

    # Stratified split preserves Benign/Malignant ratio in train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # Fit pipeline ONLY on training data to prevent data leakage
    pipeline = build_preprocessing_pipeline()
    X_train_scaled_arr = pipeline.fit_transform(X_train)
    X_test_scaled_arr = pipeline.transform(X_test)

    X_train_scaled = pd.DataFrame(
        X_train_scaled_arr,
        columns=FEATURE_COLUMNS,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        X_test_scaled_arr,
        columns=FEATURE_COLUMNS,
        index=X_test.index,
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "pipeline": pipeline,
        "test_size": test_size,
        "random_state": random_state,
    }


def save_preprocessed_artifacts(
    cleaned_df: pd.DataFrame,
    split_data: dict[str, Any],
    processed_dir: Path | str = PROCESSED_DATA_DIR,
    pipeline_path: Path | str = PREPROCESSING_PIPELINE_PATH,
) -> dict[str, Path]:
    """
    Save processed datasets (CSV) and the fitted preprocessing pipeline (Joblib).

    Parameters
    ----------
    cleaned_df : pd.DataFrame
        Cleaned full dataset.
    split_data : dict[str, Any]
        Output dictionary from `split_and_preprocess()`.
    processed_dir : Path or str, default=PROCESSED_DATA_DIR
        Directory to store processed CSV datasets.
    pipeline_path : Path or str, default=PREPROCESSING_PIPELINE_PATH
        File path for saving the fitted Scikit-learn preprocessing pipeline.

    Returns
    -------
    dict[str, Path]
        Mapping of saved artifact names to their file paths.
    """
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pipe_file = Path(pipeline_path)
    pipe_file.parent.mkdir(parents=True, exist_ok=True)

    # Save cleaned full dataset
    cleaned_path = out_dir / "cleaned_wdbc.csv"
    cleaned_df.to_csv(cleaned_path, index=False)

    # Save unscaled train/test feature sets + target (used by ML Pipeline models)
    train_raw_df = split_data["X_train"].copy()
    train_raw_df["target"] = split_data["y_train"]
    train_raw_path = out_dir / "train_data.csv"
    train_raw_df.to_csv(train_raw_path, index=False)

    test_raw_df = split_data["X_test"].copy()
    test_raw_df["target"] = split_data["y_test"]
    test_raw_path = out_dir / "test_data.csv"
    test_raw_df.to_csv(test_raw_path, index=False)

    # Save scaled train/test datasets for transparency and notebook inspection
    train_scaled_df = split_data["X_train_scaled"].copy()
    train_scaled_df["target"] = split_data["y_train"]
    train_scaled_path = out_dir / "train_scaled.csv"
    train_scaled_df.to_csv(train_scaled_path, index=False)

    test_scaled_df = split_data["X_test_scaled"].copy()
    test_scaled_df["target"] = split_data["y_test"]
    test_scaled_path = out_dir / "test_scaled.csv"
    test_scaled_df.to_csv(test_scaled_path, index=False)

    # Save fitted preprocessing pipeline via Joblib
    joblib.dump(split_data["pipeline"], pipe_file)

    return {
        "cleaned": cleaned_path,
        "train_data": train_raw_path,
        "test_data": test_raw_path,
        "train_scaled": train_scaled_path,
        "test_scaled": test_scaled_path,
        "pipeline": pipe_file,
    }


def run_preprocessing(
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any], dict[str, Path]]:
    """
    Execute the complete Section 2 preprocessing workflow end to end.

    Parameters
    ----------
    test_size : float, default=0.20
        Fraction of records allocated to the test set.
    random_state : int, default=42
        Random seed for reproducible splitting.

    Returns
    -------
    tuple
        `(cleaned_df, summary, split_data, saved_paths)`
    """
    raw_df = load_raw_dataset()
    cleaned_df, summary = clean_dataset(raw_df)
    split_data = split_and_preprocess(
        cleaned_df,
        test_size=test_size,
        random_state=random_state,
    )
    saved_paths = save_preprocessed_artifacts(cleaned_df, split_data)
    return cleaned_df, summary, split_data, saved_paths


if __name__ == "__main__":
    cleaned_df, summary, split_data, saved_paths = run_preprocessing()
    print("=" * 70)
    print("SECTION 2: DATA PREPROCESSING SUMMARY")
    print("=" * 70)
    print(f"Rows before cleaning   : {summary['rows_before']}")
    print(f"Rows after cleaning    : {summary['rows_after']}")
    print(f"Missing values found   : {summary['missing_values_total']}")
    print(f"Duplicate rows removed : {summary['duplicate_rows_removed']}")
    print(f"Dropped columns        : {summary['dropped_columns']}")
    print(f"Target encoding        : {summary['target_encoding']}")
    print(f"Train set shape        : {split_data['X_train'].shape}")
    print(f"Test set shape         : {split_data['X_test'].shape}")
    print(
        f"Train class balance    : {split_data['y_train'].value_counts().to_dict()}"
    )
    print(
        f"Test class balance     : {split_data['y_test'].value_counts().to_dict()}"
    )
    print("Saved files:")
    for name, path in saved_paths.items():
        print(f"  - {name}: {path.relative_to(PROJECT_ROOT)}")
