"""
Exploratory Data Analysis (EDA) Module for the Cancer Data Analysis Project.

This module analyzes the cleaned Breast Cancer Wisconsin Diagnostic Dataset,
computes feature-wise statistics (mean, min, max, std, median, and correlation
with diagnosis), exports `reports/eda_summary.csv`, and generates clean,
publication-ready charts inside `visualizations/`:
1. `diagnosis_distribution.png` — Bar chart of Benign vs. Malignant counts.
2. `mean_feature_comparison.png` — Grouped bar chart comparing normalized mean
   nuclear features between Benign and Malignant tumors.
3. `feature_histograms.png` — Histograms with KDE overlays for key diagnostic
   features split by diagnosis.
4. `feature_boxplots_outliers.png` — Boxplots highlighting distributions and
   outliers across Benign and Malignant groups.
5. `correlation_heatmap.png` — Correlation heatmap of the 10 mean nuclear
   features plus target diagnosis.

Why we use Matplotlib and Seaborn:
- `matplotlib`: Fine-grained control over axes, labels, titles, legends, and DPI.
- `seaborn`: Clean statistical plots (barplots, histograms, boxplots, heatmaps)
  with minimal boilerplate code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Safe non-interactive backend for scripts and tests
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data_loader import BASE_FEATURES, FEATURE_COLUMNS, PROJECT_ROOT
from src.preprocessing import PROCESSED_DATA_DIR, run_preprocessing

VISUALIZATIONS_DIR = PROJECT_ROOT / "visualizations"
REPORTS_DIR = PROJECT_ROOT / "reports"
EDA_SUMMARY_PATH = REPORTS_DIR / "eda_summary.csv"

# Consistent healthcare analytics palette
PALETTE_DIAGNOSIS = {"B": "#0D9488", "M": "#E11D48"}
PALETTE_LABELS = {"Benign": "#0D9488", "Malignant": "#E11D48"}

# Six representative diagnostic features (clear and intuitive for viva presentation)
KEY_MEAN_FEATURES = [
    "radius_mean",
    "texture_mean",
    "perimeter_mean",
    "area_mean",
    "concavity_mean",
    "concave_points_mean",
]


def load_cleaned_dataset(processed_dir: Path | str = PROCESSED_DATA_DIR) -> pd.DataFrame:
    """
    Load the cleaned dataset (`cleaned_wdbc.csv`), running preprocessing if absent.

    Parameters
    ----------
    processed_dir : Path or str, default=PROCESSED_DATA_DIR
        Directory containing `cleaned_wdbc.csv`.

    Returns
    -------
    pd.DataFrame
        Cleaned WDBC DataFrame with `diagnosis`, `target`, and 30 features.
    """
    cleaned_path = Path(processed_dir) / "cleaned_wdbc.csv"
    if not cleaned_path.exists():
        cleaned_df, _, _, _ = run_preprocessing()
        return cleaned_df
    return pd.read_csv(cleaned_path)


def compute_eda_summary(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Compute feature-wise statistical summary and overall case distribution.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned WDBC DataFrame.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, Any]]
        - Feature-wise summary DataFrame (mean, std, min, median, max, benign_mean,
          malignant_mean, correlation_with_target).
        - Overview dictionary (total cases, benign count, malignant count, etc.).
    """
    counts = df["diagnosis"].value_counts()
    benign_count = int(counts.get("B", 0))
    malignant_count = int(counts.get("M", 0))
    total_cases = int(len(df))

    benign_df = df[df["diagnosis"] == "B"]
    malignant_df = df[df["diagnosis"] == "M"]

    rows = []
    for col in FEATURE_COLUMNS:
        rows.append(
            {
                "feature": col,
                "count": int(df[col].count()),
                "mean": round(float(df[col].mean()), 6),
                "std": round(float(df[col].std()), 6),
                "min": round(float(df[col].min()), 6),
                "median": round(float(df[col].median()), 6),
                "max": round(float(df[col].max()), 6),
                "benign_mean": round(float(benign_df[col].mean()), 6),
                "malignant_mean": round(float(malignant_df[col].mean()), 6),
                "correlation_with_target": round(
                    float(df[col].corr(df["target"])), 6
                ),
            }
        )

    summary_df = pd.DataFrame(rows)
    overview = {
        "total_cases": total_cases,
        "benign_cases": benign_count,
        "malignant_cases": malignant_count,
        "benign_pct": round((benign_count / total_cases) * 100, 2),
        "malignant_pct": round((malignant_count / total_cases) * 100, 2),
        "top_correlated_features": (
            summary_df.sort_values("correlation_with_target", ascending=False)
            .head(5)[["feature", "correlation_with_target"]]
            .to_dict(orient="records")
        ),
    }
    return summary_df, overview


def plot_diagnosis_distribution(
    df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """
    Create and save a bar chart of Benign vs. Malignant diagnosis counts.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned WDBC DataFrame.
    output_path : Path
        Destination image path.

    Returns
    -------
    Path
        Saved image file path.
    """
    sns.set_theme(style="whitegrid")
    plot_df = df.copy()
    plot_df["Diagnosis Label"] = plot_df["diagnosis"].map(
        {"B": "Benign", "M": "Malignant"}
    )
    order = ["Benign", "Malignant"]

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.countplot(
        data=plot_df,
        x="Diagnosis Label",
        hue="Diagnosis Label",
        order=order,
        palette=PALETTE_LABELS,
        legend=False,
        ax=ax,
    )

    total = len(plot_df)
    for patch in ax.patches:
        height = int(patch.get_height())
        pct = (height / total) * 100
        ax.annotate(
            f"{height} ({pct:.1f}%)",
            (patch.get_x() + patch.get_width() / 2, height),
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            xytext=(0, 5),
            textcoords="offset points",
        )

    ax.set_title("Breast Cancer Diagnosis Distribution (Total Cases = 569)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Diagnosis Category", fontsize=11)
    ax.set_ylabel("Number of Cases", fontsize=11)
    ax.set_ylim(0, max(plot_df["Diagnosis Label"].value_counts()) * 1.15)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_mean_feature_comparison(
    df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """
    Create a grouped bar chart comparing min-max normalized mean features
    between Benign and Malignant tumors.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned WDBC DataFrame.
    output_path : Path
        Destination image path.

    Returns
    -------
    Path
        Saved image file path.
    """
    sns.set_theme(style="whitegrid")
    mean_cols = [f"{feat}_mean" for feat in BASE_FEATURES]
    norm_df = df[mean_cols].copy()
    norm_df = (norm_df - norm_df.min()) / (norm_df.max() - norm_df.min())
    norm_df["Diagnosis Label"] = df["diagnosis"].map(
        {"B": "Benign", "M": "Malignant"}
    )

    melted = norm_df.melt(
        id_vars="Diagnosis Label",
        var_name="Feature",
        value_name="Normalized Value",
    )
    melted["Feature"] = melted["Feature"].str.replace("_mean", "", regex=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(
        data=melted,
        x="Feature",
        y="Normalized Value",
        hue="Diagnosis Label",
        palette=PALETTE_LABELS,
        errorbar=None,
        ax=ax,
    )

    ax.set_title(
        "Mean Nuclear Feature Comparison: Benign vs. Malignant (Min-Max Normalized)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Nuclear Feature (Mean)", fontsize=11)
    ax.set_ylabel("Average Normalized Score (0 to 1)", fontsize=11)
    ax.tick_params(axis="x", rotation=30)
    ax.legend(title="Diagnosis", loc="upper right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_feature_histograms(
    df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """
    Create histograms comparing key feature distributions by diagnosis.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned WDBC DataFrame.
    output_path : Path
        Destination image path.

    Returns
    -------
    Path
        Saved image file path.
    """
    sns.set_theme(style="whitegrid")
    plot_df = df.copy()
    plot_df["Diagnosis Label"] = plot_df["diagnosis"].map(
        {"B": "Benign", "M": "Malignant"}
    )

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes_flat = axes.flatten()

    for idx, feat in enumerate(KEY_MEAN_FEATURES):
        ax = axes_flat[idx]
        sns.histplot(
            data=plot_df,
            x=feat,
            hue="Diagnosis Label",
            palette=PALETTE_LABELS,
            kde=True,
            element="step",
            stat="density",
            common_norm=False,
            ax=ax,
        )
        ax.set_title(f"Distribution of {feat}", fontsize=11, fontweight="bold")
        ax.set_xlabel(feat.replace("_", " ").title(), fontsize=10)
        ax.set_ylabel("Density", fontsize=10)

    fig.suptitle(
        "Histograms of Key Diagnostic Features by Diagnosis",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_feature_boxplots(
    df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """
    Create boxplots for key features to visualize spread, medians, and outliers.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned WDBC DataFrame.
    output_path : Path
        Destination image path.

    Returns
    -------
    Path
        Saved image file path.
    """
    sns.set_theme(style="whitegrid")
    plot_df = df.copy()
    plot_df["Diagnosis Label"] = plot_df["diagnosis"].map(
        {"B": "Benign", "M": "Malignant"}
    )

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes_flat = axes.flatten()

    for idx, feat in enumerate(KEY_MEAN_FEATURES):
        ax = axes_flat[idx]
        sns.boxplot(
            data=plot_df,
            x="Diagnosis Label",
            y=feat,
            hue="Diagnosis Label",
            palette=PALETTE_LABELS,
            legend=False,
            ax=ax,
        )
        ax.set_title(f"Outlier & Spread Analysis: {feat}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Diagnosis Category", fontsize=10)
        ax.set_ylabel(feat.replace("_", " ").title(), fontsize=10)

    fig.suptitle(
        "Boxplots of Key Diagnostic Features (Outlier & Range Comparison)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_correlation_heatmap(
    df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """
    Create and save a correlation heatmap for mean nuclear features and target.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned WDBC DataFrame.
    output_path : Path
        Destination image path.

    Returns
    -------
    Path
        Saved image file path.
    """
    sns.set_theme(style="white")
    mean_cols = [f"{feat}_mean" for feat in BASE_FEATURES] + ["target"]
    corr_matrix = df[mean_cols].corr()

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "Pearson Correlation Coefficient"},
        ax=ax,
    )
    ax.set_title(
        "Correlation Heatmap of Mean Nuclear Features and Diagnosis Target",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Diagnostic Features & Target", fontsize=11)
    ax.set_ylabel("Diagnostic Features & Target", fontsize=11)
    ax.tick_params(axis="x", rotation=40)
    ax.tick_params(axis="y", rotation=0)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def run_eda(
    processed_dir: Path | str = PROCESSED_DATA_DIR,
    viz_dir: Path | str = VISUALIZATIONS_DIR,
    reports_dir: Path | str = REPORTS_DIR,
) -> dict[str, Any]:
    """
    Execute the complete Section 3 EDA pipeline, saving summary CSV and charts.

    Parameters
    ----------
    processed_dir : Path or str, default=PROCESSED_DATA_DIR
        Directory containing `cleaned_wdbc.csv`.
    viz_dir : Path or str, default=VISUALIZATIONS_DIR
        Output directory for PNG visualizations.
    reports_dir : Path or str, default=REPORTS_DIR
        Output directory for `eda_summary.csv`.

    Returns
    -------
    dict[str, Any]
        Contains overview dictionary, summary DataFrame, and saved file paths.
    """
    viz_path = Path(viz_dir)
    viz_path.mkdir(parents=True, exist_ok=True)
    rep_path = Path(reports_dir)
    rep_path.mkdir(parents=True, exist_ok=True)

    df = load_cleaned_dataset(processed_dir=processed_dir)
    summary_df, overview = compute_eda_summary(df)

    summary_csv = rep_path / "eda_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    charts = {
        "diagnosis_distribution": plot_diagnosis_distribution(
            df, viz_path / "diagnosis_distribution.png"
        ),
        "mean_feature_comparison": plot_mean_feature_comparison(
            df, viz_path / "mean_feature_comparison.png"
        ),
        "feature_histograms": plot_feature_histograms(
            df, viz_path / "feature_histograms.png"
        ),
        "feature_boxplots_outliers": plot_feature_boxplots(
            df, viz_path / "feature_boxplots_outliers.png"
        ),
        "correlation_heatmap": plot_correlation_heatmap(
            df, viz_path / "correlation_heatmap.png"
        ),
    }

    return {
        "overview": overview,
        "summary_df": summary_df,
        "summary_csv": summary_csv,
        "charts": charts,
    }


if __name__ == "__main__":
    results = run_eda()
    ov = results["overview"]
    print("=" * 70)
    print("SECTION 3: EXPLORATORY DATA ANALYSIS (EDA) SUMMARY")
    print("=" * 70)
    print(f"Total Cancer Cases : {ov['total_cases']}")
    print(f"Benign Cases (B)   : {ov['benign_cases']} ({ov['benign_pct']}%)")
    print(f"Malignant Cases (M): {ov['malignant_cases']} ({ov['malignant_pct']}%)")
    print("\nTop 5 Features Correlated with Malignant Diagnosis:")
    for item in ov["top_correlated_features"]:
        print(f"  - {item['feature']:25s}: r = {item['correlation_with_target']:.4f}")
    print(f"\nSaved EDA Summary CSV : {results['summary_csv'].relative_to(PROJECT_ROOT)}")
    print("Saved Visualizations  :")
    for name, path in results["charts"].items():
        print(f"  - {name}: {path.relative_to(PROJECT_ROOT)}")
