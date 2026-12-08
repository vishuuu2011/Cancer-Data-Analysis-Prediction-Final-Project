"""
Page 9 — Model Evaluation: Preserves Accuracy, Precision, Recall, F1-Score,
Confusion Matrix, Classification Report, and ROC-AUC comparisons.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.ui_helpers import VISUALIZATIONS_DIR, get_evaluation_tables

st.caption("Evaluate all three models on the 114-record held-out WDBC test split using actual predictions.")

comparison_df, classification_df = get_evaluation_tables()

selected_model = st.segmented_control(
    "Inspect model metrics",
    comparison_df["Model"].tolist(),
    default=comparison_df["Model"].tolist()[0],
    required=True,
    key="eval_model_selector",
)

row = comparison_df[comparison_df["Model"] == selected_model].iloc[0]

with st.container(horizontal=True):
    st.metric("Accuracy", f"{row['Accuracy'] * 100:.2f}%", border=True)
    st.metric("Precision (Malignant)", f"{row['Precision'] * 100:.2f}%", border=True)
    st.metric("Recall (Malignant)", f"{row['Recall'] * 100:.2f}%", border=True)
    st.metric("F1-score", f"{row['F1_Score'] * 100:.2f}%", border=True)
    st.metric("ROC-AUC", f"{row['ROC_AUC']:.4f}", border=True)

col1, col2 = st.columns([1, 1.3])
with col1:
    with st.container(border=True):
        st.subheader(f"Confusion matrix — {selected_model}", anchor=False)
        cm_df = pd.DataFrame(
            {
                "Actual \\ Predicted": ["Actual: Benign (0)", "Actual: Malignant (1)"],
                "Predicted: Benign (0)": [int(row["TN"]), int(row["FN"])],
                "Predicted: Malignant (1)": [int(row["FP"]), int(row["TP"])],
            }
        )
        st.table(
            cm_df.set_index("Actual \\ Predicted"),
            border="horizontal",
            alt=f"Confusion matrix table for {selected_model}",
        )
        st.caption(
            f"TN = {int(row['TN'])}, FP = {int(row['FP'])}, "
            f"FN = {int(row['FN'])}, TP = {int(row['TP'])}"
        )

with col2:
    with st.container(border=True):
        st.subheader(f"Classification report — {selected_model}", anchor=False)
        model_cls_df = classification_df[classification_df["Model"] == selected_model]
        st.dataframe(
            model_cls_df[["Class_or_Avg", "Precision", "Recall", "F1_Score", "Support"]],
            column_config={
                "Class_or_Avg": "Class / Average",
                "Precision": st.column_config.NumberColumn("Precision", format="%.4f"),
                "Recall": st.column_config.NumberColumn("Recall", format="%.4f"),
                "F1_Score": st.column_config.NumberColumn("F1-Score", format="%.4f"),
                "Support": st.column_config.NumberColumn("Support", format="%d"),
            },
            hide_index=True,
            alt=f"Per-class precision, recall, F1-score, and support for {selected_model}",
        )
        st.download_button(
            "Download full model comparison CSV",
            data=comparison_df.to_csv(index=False).encode("utf-8"),
            file_name="model_comparison.csv",
            mime="text/csv",
            icon=":material/download:",
        )

viz_col1, viz_col2 = st.columns(2)
cm_img = VISUALIZATIONS_DIR / "confusion_matrices.png"
roc_img = VISUALIZATIONS_DIR / "roc_auc_comparison.png"

with viz_col1:
    with st.container(border=True):
        st.subheader("Confusion matrices (all models)", anchor=False)
        if cm_img.exists():
            st.image(
                str(cm_img),
                alt="Side-by-side confusion matrices for Logistic Regression, Decision Tree, and Random Forest",
            )

with viz_col2:
    with st.container(border=True):
        st.subheader("ROC-AUC curves (all models)", anchor=False)
        if roc_img.exists():
            st.image(
                str(roc_img),
                alt="ROC curves comparing true positive vs false positive rates across all three models",
            )

with st.container(border=True):
    st.subheader("Understanding evaluation metrics (simple English)", anchor=False)
    st.table(
        {
            "Accuracy": "Share of total test cases (out of 114) predicted correctly.",
            "Precision": "When the model predicts Malignant, how often is it actually Malignant?",
            "Recall (Sensitivity)": "Out of all truly Malignant cases, how many did the model catch? Critical in cancer screening.",
            "F1-score": "Balanced harmonic mean of Precision and Recall.",
            "ROC-AUC": "Probability separation score across thresholds (1.0 = ideal, 0.5 = random guess).",
        },
        border="horizontal",
        alt="Plain-English definitions of Accuracy, Precision, Recall, F1-score, and ROC-AUC",
    )
