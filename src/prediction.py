"""
Prediction Helper Module for the Cancer Data Analysis and Prediction Project.

Provides clean, reusable functions to load any of the three trained Joblib
pipelines (`Logistic Regression`, `Decision Tree`, `Random Forest`) and run
validated single-sample or batch predictions for the Streamlit interface and
automated tests.

Important Disclaimer:
This module is built strictly for educational demonstration on the WDBC dataset
and must NOT be used as a clinical diagnostic tool.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data_loader import FEATURE_COLUMNS
from src.preprocessing import DIAGNOSIS_LABELS, MODELS_DIR
from src.train_models import MODEL_FILENAMES


def get_model_path(
    model_name: str,
    models_dir: Path | str = MODELS_DIR,
) -> Path:
    """
    Resolve the Joblib file path for a given model display name.

    Parameters
    ----------
    model_name : str
        One of `'Logistic Regression'`, `'Decision Tree'`, `'Random Forest'`.
    models_dir : Path or str, default=MODELS_DIR
        Directory containing saved `.joblib` model files.

    Returns
    -------
    Path
        Path to the requested `.joblib` file.
    """
    if model_name not in MODEL_FILENAMES:
        raise ValueError(
            f"Unknown model '{model_name}'. Choose from: {list(MODEL_FILENAMES.keys())}"
        )
    return Path(models_dir) / MODEL_FILENAMES[model_name]


def load_trained_model(
    model_name: str,
    models_dir: Path | str = MODELS_DIR,
):
    """
    Load a trained Scikit-learn Pipeline from disk using Joblib.

    Parameters
    ----------
    model_name : str
        Model display name.
    models_dir : Path or str, default=MODELS_DIR
        Directory containing saved models.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Loaded fitted model pipeline.
    """
    model_path = get_model_path(model_name, models_dir=models_dir)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found at {model_path}. Run `python -m src.train_models` first."
        )
    return joblib.load(model_path)


def validate_feature_input(features: dict[str, float] | pd.DataFrame) -> pd.DataFrame:
    """
    Validate and order incoming feature values into a 30-column DataFrame.

    Parameters
    ----------
    features : dict[str, float] or pd.DataFrame
        Dictionary mapping feature names to numeric values, or a DataFrame.

    Returns
    -------
    pd.DataFrame
        Validated DataFrame with columns ordered exactly like `FEATURE_COLUMNS`.
    """
    if isinstance(features, dict):
        input_df = pd.DataFrame([features])
    elif isinstance(features, pd.DataFrame):
        input_df = features.copy()
    else:
        raise TypeError("Input `features` must be a dict or pandas DataFrame.")

    missing_cols = [col for col in FEATURE_COLUMNS if col not in input_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required diagnostic features: {missing_cols}")

    ordered_df = input_df[FEATURE_COLUMNS].copy()
    for col in FEATURE_COLUMNS:
        ordered_df[col] = pd.to_numeric(ordered_df[col], errors="raise").astype("float64")
        if ordered_df[col].isnull().any() or not np.isfinite(ordered_df[col]).all():
            raise ValueError(f"Feature '{col}' must contain finite numeric values.")

    return ordered_df


def predict_diagnosis(
    features: dict[str, float] | pd.DataFrame,
    model_name: str = "Logistic Regression",
    models_dir: Path | str = MODELS_DIR,
) -> dict[str, Any]:
    """
    Predict Benign (0) vs. Malignant (1) class and probabilities for one sample.

    Parameters
    ----------
    features : dict[str, float] or pd.DataFrame
        Single patient sample containing all 30 diagnostic features.
    model_name : str, default="Logistic Regression"
        Trained model to use for inference.
    models_dir : Path or str, default=MODELS_DIR
        Directory where `.joblib` models are stored.

    Returns
    -------
    dict[str, Any]
        Prediction class (`0` or `1`), label (`'Benign'` or `'Malignant'`),
        class probabilities, and model name used.
    """
    input_df = validate_feature_input(features)
    if len(input_df) != 1:
        raise ValueError("`predict_diagnosis` expects exactly 1 sample row.")

    model = load_trained_model(model_name, models_dir=models_dir)
    pred_class = int(model.predict(input_df)[0])
    pred_label = DIAGNOSIS_LABELS[pred_class]

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(input_df)[0]
        benign_prob = float(probs[0])
        malignant_prob = float(probs[1])
    else:
        benign_prob = 1.0 if pred_class == 0 else 0.0
        malignant_prob = 1.0 if pred_class == 1 else 0.0

    return {
        "model_name": model_name,
        "predicted_class": pred_class,
        "predicted_label": pred_label,
        "benign_probability": round(benign_prob, 4),
        "malignant_probability": round(malignant_prob, 4),
    }
