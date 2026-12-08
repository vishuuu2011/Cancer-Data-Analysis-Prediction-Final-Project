"""
Model Evaluation Module for the Cancer Data Analysis and Prediction Project.

This module evaluates all three saved Machine Learning models on the held-out
test dataset (`test_data.csv`, 114 records) using actual predictions—never
hardcoded metrics:
- Accuracy, Precision, Recall, F1-Score, ROC-AUC
- Confusion Matrix (TN, FP, FN, TP)
- Detailed per-class Classification Report

Generated Outputs:
- `reports/model_comparison.csv`
- `reports/classification_report.csv`
- `reports/project_report.md` (populated dynamically from computed results)
- `visualizations/confusion_matrices.png`
- `visualizations/roc_auc_comparison.png`
- `visualizations/model_comparison.png`
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.data_loader import FEATURE_COLUMNS, PROJECT_ROOT, load_raw_dataset
from src.eda import REPORTS_DIR, VISUALIZATIONS_DIR, compute_eda_summary, load_cleaned_dataset
from src.prediction import load_trained_model
from src.preprocessing import DIAGNOSIS_LABELS, MODELS_DIR, PROCESSED_DATA_DIR, split_and_preprocess
from src.real_world_data import REAL_WORLD_DATA_DIR, load_real_world_datasets
from src.train_models import MODEL_FILENAMES, load_train_test_splits, train_all_models

POWERBI_DATA_DIR = PROJECT_ROOT / "powerbi" / "data"


def evaluate_single_model(
    model_name: str,
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """
    Compute all mandatory evaluation metrics for one trained model on test data.

    Parameters
    ----------
    model_name : str
        Display name of the classifier.
    model : sklearn.pipeline.Pipeline
        Trained classification pipeline.
    X_test : pd.DataFrame
        Test features (unscaled; pipeline handles scaling if needed).
    y_test : pd.Series
        True binary targets (0 = Benign, 1 = Malignant).

    Returns
    -------
    dict[str, Any]
        Metrics, confusion matrix, predictions, probabilities, and report rows.
    """
    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
        roc_auc = float(roc_auc_score(y_test, y_prob))
    else:
        y_prob = y_pred.astype(float)
        roc_auc = float(roc_auc_score(y_test, y_prob))

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, pos_label=1, zero_division=0))
    rec = float(recall_score(y_test, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, pos_label=1, zero_division=0))

    cls_dict = classification_report(
        y_test,
        y_pred,
        target_names=["Benign (0)", "Malignant (1)"],
        output_dict=True,
        zero_division=0,
    )

    report_rows = []
    for label_key in ["Benign (0)", "Malignant (1)", "macro avg", "weighted avg"]:
        entry = cls_dict[label_key]
        report_rows.append(
            {
                "Model": model_name,
                "Class_or_Avg": label_key,
                "Precision": round(float(entry["precision"]), 4),
                "Recall": round(float(entry["recall"]), 4),
                "F1_Score": round(float(entry["f1-score"]), 4),
                "Support": int(entry["support"]),
            }
        )

    return {
        "model_name": model_name,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "confusion_matrix": cm,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "report_rows": report_rows,
    }


def plot_confusion_matrices(
    eval_results: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """
    Plot and save side-by-side Confusion Matrices for all evaluated models.

    Parameters
    ----------
    eval_results : list[dict[str, Any]]
        Evaluation result dicts returned by `evaluate_single_model()`.
    output_path : Path
        Destination PNG file path.

    Returns
    -------
    Path
        Saved image file path.
    """
    sns.set_theme(style="white")
    fig, axes = plt.subplots(1, len(eval_results), figsize=(15, 4.8))
    if len(eval_results) == 1:
        axes = [axes]

    for ax, res in zip(axes, eval_results):
        sns.heatmap(
            res["confusion_matrix"],
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Benign (0)", "Malignant (1)"],
            yticklabels=["Benign (0)", "Malignant (1)"],
            annot_kws={"size": 13, "weight": "bold"},
            ax=ax,
        )
        ax.set_title(
            f"{res['model_name']}\n(Accuracy: {res['accuracy']*100:.2f}%)",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlabel("Predicted Label", fontsize=10)
        ax.set_ylabel("Actual Label", fontsize=10)

    fig.suptitle(
        "Confusion Matrices Across Classification Models (Test Set = 114 Cases)",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_roc_curves(
    eval_results: list[dict[str, Any]],
    y_test: pd.Series,
    output_path: Path,
) -> Path:
    """
    Plot and save ROC-AUC curves comparing all three classification models.

    Parameters
    ----------
    eval_results : list[dict[str, Any]]
        Evaluation result dicts containing `y_prob` and `roc_auc`.
    y_test : pd.Series
        True test labels.
    output_path : Path
        Destination PNG file path.

    Returns
    -------
    Path
        Saved image file path.
    """
    sns.set_theme(style="whitegrid")
    colors = ["#1B365D", "#D97706", "#0D9488"]

    fig, ax = plt.subplots(figsize=(8, 6))
    for res, color in zip(eval_results, colors):
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        ax.plot(
            fpr,
            tpr,
            color=color,
            linewidth=2.2,
            label=f"{res['model_name']} (AUC = {res['roc_auc']:.4f})",
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Baseline (AUC = 0.50)")
    ax.set_title("ROC-AUC Curve Comparison of Classification Models", fontsize=13, fontweight="bold")
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=11)
    ax.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_model_comparison_bar(
    comparison_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """
    Plot a grouped bar chart comparing Accuracy, Precision, Recall, and F1-Score.

    Parameters
    ----------
    comparison_df : pd.DataFrame
        Model comparison metrics table.
    output_path : Path
        Destination PNG file path.

    Returns
    -------
    Path
        Saved image file path.
    """
    sns.set_theme(style="whitegrid")
    metrics_cols = ["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"]
    melted = comparison_df.melt(
        id_vars="Model",
        value_vars=metrics_cols,
        var_name="Metric",
        value_name="Score",
    )

    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.barplot(
        data=melted,
        x="Metric",
        y="Score",
        hue="Model",
        palette=["#1B365D", "#D97706", "#0D9488"],
        ax=ax,
    )
    ax.set_ylim(0.80, 1.03)
    ax.set_title("Machine Learning Model Performance Comparison", fontsize=13, fontweight="bold")
    ax.set_xlabel("Evaluation Metric", fontsize=11)
    ax.set_ylabel("Score (0.0 to 1.0)", fontsize=11)
    ax.legend(title="Algorithm", loc="lower right")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def generate_project_report(
    comparison_df: pd.DataFrame,
    report_path: Path,
) -> Path:
    """
    Write a dynamically populated `reports/project_report.md` from actual metrics.

    Parameters
    ----------
    comparison_df : pd.DataFrame
        DataFrame with actual test evaluation metrics for all 3 models.
    report_path : Path
        Output Markdown file path.

    Returns
    -------
    Path
        Path to the written Markdown report.
    """
    best_row = comparison_df.sort_values(
        by=["Accuracy", "F1_Score", "ROC_AUC"], ascending=False
    ).iloc[0]

    table_lines = [
        "| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | TN | FP | FN | TP |",
        "|-------|----------|-----------|--------|----------|---------|----|----|----|----|",
    ]
    for _, row in comparison_df.iterrows():
        table_lines.append(
            f"| {row['Model']} | {row['Accuracy']:.4f} | {row['Precision']:.4f} | "
            f"{row['Recall']:.4f} | {row['F1_Score']:.4f} | {row['ROC_AUC']:.4f} | "
            f"{int(row['TN'])} | {int(row['FP'])} | {int(row['FN'])} | {int(row['TP'])} |"
        )
    metrics_table = "\n".join(table_lines)

    content = f"""# Real-World Breast Cancer Analysis, Awareness & Prediction — Project Report

## 1. Evaluation Overview (WDBC Diagnostic Dataset)

All three mandatory classification algorithms were evaluated on the exact same held-out
stratified test split (**114 records**: 72 Benign, 42 Malignant) using actual model predictions.

## 2. Model Performance Comparison

{metrics_table}

**Best Performing Model on Test Set:** **{best_row['Model']}**
- **Accuracy:** {best_row['Accuracy']*100:.2f}%
- **Precision (Malignant):** {best_row['Precision']*100:.2f}%
- **Recall (Malignant):** {best_row['Recall']*100:.2f}%
- **F1-Score (Malignant):** {best_row['F1_Score']*100:.2f}%
- **ROC-AUC:** {best_row['ROC_AUC']:.4f}

## 3. Simple English Explanation of Evaluation Metrics

1. **Accuracy:** Out of all 114 test patients, how many did the model classify correctly overall?
2. **Precision (for Malignant):** When the model predicts a tumor is **Malignant (cancerous)**, how often is it actually Malignant? High precision reduces false alarms.
3. **Recall / Sensitivity (for Malignant):** Out of all **truly Malignant** tumors in the test set, how many did the model catch? In healthcare screening, high recall is critical because missing a cancerous case (False Negative) is dangerous.
4. **F1-Score:** The harmonic mean (balance) of Precision and Recall. It is high only when both Precision and Recall are strong.
5. **Confusion Matrix:** A 2x2 table showing TN, FP, FN, and TP outcomes.
6. **ROC-AUC:** Measures how well the model separates Benign vs. Malignant probabilities across all thresholds (`1.0` = perfect separation, `0.5` = random guessing).

## 4. Real-World Breast Cancer & Medical Imaging Integration

- **Real-World Epidemiology (`reports/real_world_findings.md`):** Integrated NCI SEER Cancer Stat Facts (`1975–2024` U.S. incidence, mortality, age groups, stage survival, race rates) and WHO Mortality Database via Our World in Data (`117` countries/territories, `1950–2024`).
- **Curated Medical Images (`reports/image_dataset_summary.csv`):** Integrated 13 verified open-license images (`CC0`, `Public Domain`, `CC BY 4.0`, `CC BY-SA 4.0`) across Normal, Benign, Malignant, Mammography/MRI, and Breast Anatomy categories—kept strictly separate from WDBC tabular features.
- **Educational Awareness & FAQ (`src/breast_cancer_knowledge.py`):** 20 awareness topics and 26 searchable FAQs citing WHO, NCI, CDC, and NHS.

## 5. Limitations & Medical Disclaimer

- The WDBC dataset (569 FNA nuclear feature records) does not represent all real-world breast cancer patients or subtypes.
- This project is developed for educational and academic purposes only. It does not provide medical diagnosis, treatment recommendations or clinical decisions. Anyone with health concerns should consult a qualified healthcare professional.
"""
    report_path.write_text(content, encoding="utf-8")
    return report_path


def run_evaluation(
    processed_dir: Path | str = PROCESSED_DATA_DIR,
    models_dir: Path | str = MODELS_DIR,
    reports_dir: Path | str = REPORTS_DIR,
    viz_dir: Path | str = VISUALIZATIONS_DIR,
) -> dict[str, Any]:
    """
    Evaluate all three trained models and export CSVs, Markdown report, and charts.

    Parameters
    ----------
    processed_dir : Path or str, default=PROCESSED_DATA_DIR
        Directory holding `test_data.csv`.
    models_dir : Path or str, default=MODELS_DIR
        Directory holding saved `.joblib` models.
    reports_dir : Path or str, default=REPORTS_DIR
        Output directory for CSV and Markdown reports.
    viz_dir : Path or str, default=VISUALIZATIONS_DIR
        Output directory for PNG charts.

    Returns
    -------
    dict[str, Any]
        Comparison DataFrame, classification report DataFrame, and output paths.
    """
    rep_path = Path(reports_dir)
    rep_path.mkdir(parents=True, exist_ok=True)
    viz_path = Path(viz_dir)
    viz_path.mkdir(parents=True, exist_ok=True)
    m_dir = Path(models_dir)

    # Ensure models exist before evaluating
    missing_models = [
        fn for fn in MODEL_FILENAMES.values() if not (m_dir / fn).exists()
    ]
    if missing_models:
        train_all_models(processed_dir=processed_dir, models_dir=m_dir)

    _, X_test, _, y_test = load_train_test_splits(processed_dir=processed_dir)

    eval_results: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    all_report_rows: list[dict[str, Any]] = []

    for model_name in MODEL_FILENAMES:
        model = load_trained_model(model_name, models_dir=m_dir)
        res = evaluate_single_model(model_name, model, X_test, y_test)
        eval_results.append(res)
        comparison_rows.append(
            {
                "Model": res["model_name"],
                "Accuracy": res["accuracy"],
                "Precision": res["precision"],
                "Recall": res["recall"],
                "F1_Score": res["f1_score"],
                "ROC_AUC": res["roc_auc"],
                "TN": res["tn"],
                "FP": res["fp"],
                "FN": res["fn"],
                "TP": res["tp"],
            }
        )
        all_report_rows.extend(res["report_rows"])

    comparison_df = pd.DataFrame(comparison_rows)
    classification_df = pd.DataFrame(all_report_rows)

    comp_csv = rep_path / "model_comparison.csv"
    cls_csv = rep_path / "classification_report.csv"
    proj_md = rep_path / "project_report.md"

    comparison_df.to_csv(comp_csv, index=False)
    classification_df.to_csv(cls_csv, index=False)
    generate_project_report(comparison_df, proj_md)

    cm_png = plot_confusion_matrices(eval_results, viz_path / "confusion_matrices.png")
    roc_png = plot_roc_curves(eval_results, y_test, viz_path / "roc_auc_comparison.png")
    bar_png = plot_model_comparison_bar(comparison_df, viz_path / "model_comparison.png")

    return {
        "comparison_df": comparison_df,
        "classification_df": classification_df,
        "eval_results": eval_results,
        "files": {
            "model_comparison_csv": comp_csv,
            "classification_report_csv": cls_csv,
            "project_report_md": proj_md,
            "confusion_matrices_png": cm_png,
            "roc_auc_comparison_png": roc_png,
            "model_comparison_png": bar_png,
        },
    }


def export_powerbi_datasets(
    powerbi_dir: Path | str = POWERBI_DATA_DIR,
    processed_dir: Path | str = PROCESSED_DATA_DIR,
    models_dir: Path | str = MODELS_DIR,
    reports_dir: Path | str = REPORTS_DIR,
    viz_dir: Path | str = VISUALIZATIONS_DIR,
) -> dict[str, Path]:
    """
    Export clean, analysis-ready CSV tables into `powerbi/data/` for Power BI.

    Generates 5 tables:
    1. `wdbc_cases.csv`: All 569 diagnostic cases with `case_id`, diagnosis labels,
       `split_group` (Train/Test), `radius_size_group`, and 30 features.
    2. `feature_summary.csv`: Feature-wise statistics comparing Benign vs Malignant.
    3. `model_performance.csv`: Accuracy, Precision, Recall, F1-Score, ROC-AUC,
       and TN/FP/FN/TP counts for all three models.
    4. `test_predictions.csv`: Row-level predictions on the 114 test cases across
       all three models for interactive slicer filtering.
    5. `confusion_matrix_long.csv`: Tidy confusion matrix cells per model.

    Parameters
    ----------
    powerbi_dir : Path or str, default=POWERBI_DATA_DIR
        Destination folder (`powerbi/data/`).
    processed_dir : Path or str, default=PROCESSED_DATA_DIR
        Folder with processed train/test CSVs.
    models_dir : Path or str, default=MODELS_DIR
        Folder with saved Joblib models.
    reports_dir : Path or str, default=REPORTS_DIR
        Folder for evaluation reports.
    viz_dir : Path or str, default=VISUALIZATIONS_DIR
        Folder for visualizations.

    Returns
    -------
    dict[str, Path]
        Mapping of Power BI dataset names to saved CSV paths.
    """
    out_dir = Path(powerbi_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_dataset()
    cleaned_df = load_cleaned_dataset(processed_dir=processed_dir)
    split_data = split_and_preprocess(cleaned_df, test_size=0.20, random_state=42)
    test_indices = set(split_data["X_test"].index)

    # 1. wdbc_cases.csv (569 cases with readable labels & slicer categories)
    cases_df = cleaned_df.copy()
    cases_df.insert(0, "case_id", raw_df["id"].values)
    cases_df.insert(
        2,
        "diagnosis_label",
        cases_df["diagnosis"].map({"B": "Benign", "M": "Malignant"}),
    )
    cases_df["split_group"] = [
        "Test" if idx in test_indices else "Train" for idx in cases_df.index
    ]
    cases_df["radius_size_group"] = pd.cut(
        cases_df["radius_mean"],
        bins=[0, 12.0, 17.0, 100.0],
        labels=["Small (<12)", "Medium (12-17)", "Large (>17)"],
    ).astype(str)
    cases_path = out_dir / "wdbc_cases.csv"
    cases_df.to_csv(cases_path, index=False)

    # 2. feature_summary.csv (30 features with group & base feature columns)
    feat_summary_df, _ = compute_eda_summary(cleaned_df)
    feat_summary_df["feature_group"] = feat_summary_df["feature"].apply(
        lambda x: x.rsplit("_", 1)[-1]
    )
    feat_summary_df["base_feature"] = feat_summary_df["feature"].apply(
        lambda x: x.rsplit("_", 1)[0]
    )
    feat_summary_df["mean_difference"] = (
        feat_summary_df["malignant_mean"] - feat_summary_df["benign_mean"]
    ).round(6)
    feat_path = out_dir / "feature_summary.csv"
    feat_summary_df.to_csv(feat_path, index=False)

    # 3. model_performance.csv (computed directly from actual predictions)
    eval_out = run_evaluation(
        processed_dir=processed_dir,
        models_dir=models_dir,
        reports_dir=reports_dir,
        viz_dir=viz_dir,
    )
    model_perf_path = out_dir / "model_performance.csv"
    eval_out["comparison_df"].to_csv(model_perf_path, index=False)

    # 4. test_predictions.csv & 5. confusion_matrix_long.csv
    _, X_test, _, y_test = load_train_test_splits(processed_dir=processed_dir)
    pred_rows = []
    cm_long_rows = []

    for res in eval_out["eval_results"]:
        m_name = res["model_name"]
        for i, (actual_val, pred_val, prob_val) in enumerate(
            zip(y_test.values, res["y_pred"], res["y_prob"])
        ):
            actual_int = int(actual_val)
            pred_int = int(pred_val)
            if actual_int == 1 and pred_int == 1:
                outcome = "True Positive (TP)"
            elif actual_int == 0 and pred_int == 0:
                outcome = "True Negative (TN)"
            elif actual_int == 0 and pred_int == 1:
                outcome = "False Positive (FP)"
            else:
                outcome = "False Negative (FN)"

            pred_rows.append(
                {
                    "test_row_id": i + 1,
                    "Model": m_name,
                    "Actual_Class": actual_int,
                    "Actual_Label": DIAGNOSIS_LABELS[actual_int],
                    "Predicted_Class": pred_int,
                    "Predicted_Label": DIAGNOSIS_LABELS[pred_int],
                    "Malignant_Probability": round(float(prob_val), 4),
                    "Is_Correct": int(actual_int == pred_int),
                    "Outcome_Type": outcome,
                    "radius_mean": round(float(X_test.iloc[i]["radius_mean"]), 4),
                    "perimeter_mean": round(float(X_test.iloc[i]["perimeter_mean"]), 4),
                    "area_mean": round(float(X_test.iloc[i]["area_mean"]), 4),
                    "concave_points_mean": round(
                        float(X_test.iloc[i]["concave_points_mean"]), 6
                    ),
                }
            )

        cm_long_rows.extend(
            [
                {
                    "Model": m_name,
                    "Actual_Label": "Benign",
                    "Predicted_Label": "Benign",
                    "Outcome_Type": "True Negative (TN)",
                    "Case_Count": res["tn"],
                },
                {
                    "Model": m_name,
                    "Actual_Label": "Benign",
                    "Predicted_Label": "Malignant",
                    "Outcome_Type": "False Positive (FP)",
                    "Case_Count": res["fp"],
                },
                {
                    "Model": m_name,
                    "Actual_Label": "Malignant",
                    "Predicted_Label": "Benign",
                    "Outcome_Type": "False Negative (FN)",
                    "Case_Count": res["fn"],
                },
                {
                    "Model": m_name,
                    "Actual_Label": "Malignant",
                    "Predicted_Label": "Malignant",
                    "Outcome_Type": "True Positive (TP)",
                    "Case_Count": res["tp"],
                },
            ]
        )

    test_pred_path = out_dir / "test_predictions.csv"
    pd.DataFrame(pred_rows).to_csv(test_pred_path, index=False)

    cm_long_path = out_dir / "confusion_matrix_long.csv"
    pd.DataFrame(cm_long_rows).to_csv(cm_long_path, index=False)

    # 6. Export separated real-world population statistics for Power BI
    rw_paths = export_real_world_powerbi_datasets(powerbi_dir=out_dir)

    return {
        "wdbc_cases": cases_path,
        "feature_summary": feat_path,
        "model_performance": model_perf_path,
        "test_predictions": test_pred_path,
        "confusion_matrix_long": cm_long_path,
        **rw_paths,
    }


def export_real_world_powerbi_datasets(
    powerbi_dir: Path | str = POWERBI_DATA_DIR,
    real_world_dir: Path | str = REAL_WORLD_DATA_DIR,
) -> dict[str, Path]:
    """
    Export separated population-level breast cancer CSVs into `powerbi/data/`.

    Keeps NCI SEER and WHO/OWID population statistics strictly separate from the
    WDBC patient-level classification tables.
    """
    out_dir = Path(powerbi_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = load_real_world_datasets(data_dir=real_world_dir)

    seer_trends_path = out_dir / "real_world_seer_trends.csv"
    datasets["yearly_trends"].to_csv(seer_trends_path, index=False)

    age_dist_path = out_dir / "real_world_age_distribution.csv"
    datasets["age_distribution"].to_csv(age_dist_path, index=False)

    stage_surv_path = out_dir / "real_world_stage_survival.csv"
    datasets["stage_survival"].to_csv(stage_surv_path, index=False)

    country_mort_path = out_dir / "real_world_country_mortality.csv"
    cm = datasets["country_mortality"].dropna(subset=["ISO_Code", "Death_Rate_Per_100k_Women"]).copy()
    cm.to_csv(country_mort_path, index=False)

    cy_ind_path = out_dir / "real_world_country_year_indicators.csv"
    datasets["country_year_indicators"].to_csv(cy_ind_path, index=False)

    g24_path = out_dir / "real_world_globocan_2024.csv"
    datasets["globocan_2024"].to_csv(g24_path, index=False)

    india_pbcr_path = out_dir / "real_world_india_pbcr_2012_2016.csv"
    datasets["ncdir_pbcr"].to_csv(india_pbcr_path, index=False)

    india_age_path = out_dir / "real_world_india_age_specific.csv"
    datasets["india_age_specific"].to_csv(india_age_path, index=False)

    return {
        "real_world_seer_trends": seer_trends_path,
        "real_world_age_distribution": age_dist_path,
        "real_world_stage_survival": stage_surv_path,
        "real_world_country_mortality": country_mort_path,
        "real_world_country_year_indicators": cy_ind_path,
        "real_world_globocan_2024": g24_path,
        "real_world_india_pbcr_2012_2016": india_pbcr_path,
        "real_world_india_age_specific": india_age_path,
    }


if __name__ == "__main__":
    out = run_evaluation()
    pbi_paths = export_powerbi_datasets()
    print("=" * 70)
    print("SECTION 5: MODEL EVALUATION RESULTS (ACTUAL PREDICTIONS)")
    print("=" * 70)
    print(out["comparison_df"].to_string(index=False))
    print("\nSaved Reports & Charts:")
    for key, path in out["files"].items():
        print(f"  - {key}: {path.relative_to(PROJECT_ROOT)}")
    print("\nSaved Power BI CSV Exports:")
    for key, path in pbi_paths.items():
        print(f"  - {key}: {path.relative_to(PROJECT_ROOT)}")
