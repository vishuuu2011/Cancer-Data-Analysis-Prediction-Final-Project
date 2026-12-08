"""
Shared UI Helpers for the Upgraded 10-Page Breast Cancer Streamlit App.

Keeps UI caching, data loading, and chart-option builders cleanly separated
from core logic in `src/`. Uses `@st.cache_data(ttl=3600)` for datasets and
`@st.cache_resource` for Joblib ML pipelines.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.breast_cancer_knowledge import MEDICAL_DISCLAIMER
from src.data_loader import FEATURE_COLUMNS, load_raw_dataset
from src.eda import compute_eda_summary, load_cleaned_dataset
from src.evaluate_models import run_evaluation
from src.medical_images import analyze_image_dataset, load_image_metadata
from src.prediction import load_trained_model, predict_diagnosis
from src.preprocessing import clean_dataset, split_and_preprocess
from src.real_world_data import analyze_real_world_data, load_real_world_datasets
from src.train_models import MODEL_FILENAMES

VISUALIZATIONS_DIR = PROJECT_ROOT / "visualizations"
REPORTS_DIR = PROJECT_ROOT / "reports"
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"


@st.cache_data(ttl=3600, show_spinner=False)
def get_raw_data() -> pd.DataFrame:
    """Load and cache the raw 569-row WDBC dataset."""
    return load_raw_dataset()


@st.cache_data(ttl=3600, show_spinner=False)
def get_cleaned_data() -> pd.DataFrame:
    """Load and cache the cleaned WDBC dataset."""
    return load_cleaned_dataset()


@st.cache_data(ttl=3600, show_spinner=False)
def get_preprocessing_details() -> dict[str, Any]:
    """Run and cache deterministic cleaning and 80:20 split summary."""
    raw_df = load_raw_dataset()
    cleaned_df, summary = clean_dataset(raw_df)
    split_data = split_and_preprocess(cleaned_df, test_size=0.20, random_state=42)
    return {
        "summary": summary,
        "X_train_shape": split_data["X_train"].shape,
        "X_test_shape": split_data["X_test"].shape,
        "y_train_counts": split_data["y_train"].value_counts().to_dict(),
        "y_test_counts": split_data["y_test"].value_counts().to_dict(),
        "X_train_sample": split_data["X_train"].iloc[:, :6].describe().T[["mean", "std", "min", "max"]],
        "X_train_scaled_sample": split_data["X_train_scaled"].iloc[:, :6].describe().T[["mean", "std", "min", "max"]],
    }


@st.cache_data(ttl=3600, show_spinner=False)
def get_eda_data() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and cache WDBC EDA summary statistics and overview counts."""
    cleaned_df = get_cleaned_data()
    return compute_eda_summary(cleaned_df)


@st.cache_data(ttl=3600, show_spinner=False)
def get_evaluation_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and cache actual ML model comparison and classification reports."""
    comp_path = REPORTS_DIR / "model_comparison.csv"
    cls_path = REPORTS_DIR / "classification_report.csv"
    if not comp_path.exists() or not cls_path.exists():
        eval_out = run_evaluation()
        return eval_out["comparison_df"], eval_out["classification_df"]
    return pd.read_csv(comp_path), pd.read_csv(cls_path)


@st.cache_data(ttl=3600, show_spinner=False)
def get_real_world_bundle() -> dict[str, Any]:
    """Load and cache verified SEER & WHO/OWID real-world datasets and summary."""
    datasets = load_real_world_datasets()
    summary_path = REPORTS_DIR / "real_world_summary.csv"
    if not summary_path.exists():
        out = analyze_real_world_data()
        summary_df = out["summary_df"]
    else:
        summary_df = pd.read_csv(summary_path)
    return {"datasets": datasets, "summary_df": summary_df}


@st.cache_data(ttl=3600, show_spinner=False)
def get_medical_images_bundle() -> dict[str, Any]:
    """Load and cache curated medical image metadata and summary stats."""
    meta_df = load_image_metadata()
    summary_path = REPORTS_DIR / "image_dataset_summary.csv"
    if not summary_path.exists():
        out = analyze_image_dataset()
        summary_df = out["summary_df"]
    else:
        summary_df = pd.read_csv(summary_path)
    return {"metadata_df": meta_df, "summary_df": summary_df}


@st.cache_resource(max_entries=5, show_spinner=False)
def get_cached_model(model_name: str):
    """Load and cache a trained Joblib pipeline model."""
    return load_trained_model(model_name)


def run_single_prediction(features: dict[str, float], model_name: str) -> dict[str, Any]:
    """Validate inputs and execute prediction via `src.prediction`."""
    return predict_diagnosis(features=features, model_name=model_name)


def get_sample_profiles() -> dict[str, dict[str, float]]:
    """Return representative Benign and Malignant median feature profiles."""
    cleaned_df = get_cleaned_data()
    benign_medians = cleaned_df[cleaned_df["diagnosis"] == "B"][FEATURE_COLUMNS].median().to_dict()
    malignant_medians = cleaned_df[cleaned_df["diagnosis"] == "M"][FEATURE_COLUMNS].median().to_dict()
    overall_medians = cleaned_df[FEATURE_COLUMNS].median().to_dict()
    return {
        "Typical Benign Sample (Median)": {k: round(float(v), 5) for k, v in benign_medians.items()},
        "Typical Malignant Sample (Median)": {k: round(float(v), 5) for k, v in malignant_medians.items()},
        "Overall Dataset Median": {k: round(float(v), 5) for k, v in overall_medians.items()},
    }


def build_diagnosis_bar_spec(benign_count: int, malignant_count: int) -> dict[str, Any]:
    """Build an ECharts option dictionary for Benign vs. Malignant distribution."""
    source_df = pd.DataFrame(
        {
            "Diagnosis": ["Benign (Non-Cancerous)", "Malignant (Cancerous)"],
            "Cases": [benign_count, malignant_count],
        }
    )
    return {
        "tooltip": {"trigger": "axis"},
        "dataset": {"source": source_df},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "name": "Cases"},
        "series": [
            {
                "type": "bar",
                "name": "Patient Cases",
                "barWidth": "45%",
                "encode": {"x": "Diagnosis", "y": "Cases"},
                "label": {"show": True, "position": "top"},
            }
        ],
    }


def build_model_metrics_spec(comparison_df: pd.DataFrame) -> dict[str, Any]:
    """Build an ECharts grouped bar chart spec comparing ML model metrics."""
    chart_df = comparison_df[["Model", "Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"]].copy()
    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
        "dataset": {"source": chart_df},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "min": 0.8, "max": 1.0, "axisLabel": {"formatter": "percent"}},
        "series": [
            {"type": "bar", "name": "Accuracy", "encode": {"x": "Model", "y": "Accuracy"}},
            {"type": "bar", "name": "Precision", "encode": {"x": "Model", "y": "Precision"}},
            {"type": "bar", "name": "Recall", "encode": {"x": "Model", "y": "Recall"}},
            {"type": "bar", "name": "F1-Score", "encode": {"x": "Model", "y": "F1_Score"}},
            {"type": "bar", "name": "ROC-AUC", "encode": {"x": "Model", "y": "ROC_AUC"}},
        ],
    }


def show_medical_disclaimer() -> None:
    """Display the exact required academic/non-clinical medical disclaimer."""
    st.warning(
        MEDICAL_DISCLAIMER,
        title="Educational & Non-Clinical Disclaimer",
        icon=":material/warning:",
    )
