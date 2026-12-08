"""
Page 1 — Main Dashboard: Project introduction, WDBC KPIs, real-world highlights,
ML performance summary, and quick navigation.
"""

from __future__ import annotations

import streamlit as st

from app.ui_helpers import (
    build_diagnosis_bar_spec,
    build_model_metrics_spec,
    get_eda_data,
    get_evaluation_tables,
    get_medical_images_bundle,
    get_real_world_bundle,
    show_medical_disclaimer,
)

st.caption(
    "Real-World Breast Cancer Analysis, Awareness, Medical Imaging, "
    "Machine Learning Classification, and Power BI Suite."
)

_, overview = get_eda_data()
comparison_df, _ = get_evaluation_tables()
rw_bundle = get_real_world_bundle()
img_bundle = get_medical_images_bundle()

best_row = comparison_df.sort_values(
    by=["Accuracy", "F1_Score", "ROC_AUC"], ascending=False
).iloc[0]

# Top KPI Row
with st.container(horizontal=True):
    st.metric(
        "WDBC dataset cases",
        f"{overview['total_cases']:,}",
        f"{overview['benign_cases']} Benign / {overview['malignant_cases']} Malignant",
        delta_color="off",
        border=True,
    )
    st.metric(
        "Best ML test accuracy",
        f"{best_row['Accuracy'] * 100:.2f}%",
        f"{best_row['Model']}",
        border=True,
    )
    st.metric(
        "India breast cancer (2024)",
        "237,231 cases",
        "ASIR 31.15 / 100k (GLOBOCAN)",
        delta_color="off",
        border=True,
    )
    st.metric(
        "Curated medical images",
        f"{len(img_bundle['metadata_df'])}",
        "Verified CC0 / Public Domain",
        delta_color="off",
        border=True,
    )

# Charts Row
col_left, col_right = st.columns(2)

with col_left:
    with st.container(border=True):
        st.subheader("WDBC diagnosis distribution", anchor=False)
        st.echarts_chart(
            build_diagnosis_bar_spec(overview["benign_cases"], overview["malignant_cases"]),
            height=300,
            alt=(
                f"WDBC dataset diagnosis distribution: {overview['benign_cases']} Benign "
                f"and {overview['malignant_cases']} Malignant records"
            ),
        )

with col_right:
    with st.container(border=True):
        st.subheader("ML model performance summary", anchor=False)
        st.echarts_chart(
            build_model_metrics_spec(comparison_df),
            height=300,
            alt="Grouped bar chart comparing Accuracy, Precision, Recall, F1-Score, and ROC-AUC across Logistic Regression, Decision Tree, and Random Forest",
        )

# Real-world highlights & quick navigation
rw_col, nav_col = st.columns([1.4, 1])

with rw_col:
    with st.container(border=True, height="stretch"):
        st.subheader("Real-world breast cancer highlights", anchor=False)
        st.dataframe(
            rw_bundle["summary_df"][["Metric", "Value", "Year_or_Span", "Source"]],
            hide_index=True,
            alt="Verified NCI SEER and WHO/Our World in Data breast cancer highlights",
        )

with nav_col:
    with st.container(border=True, height="stretch"):
        st.subheader("Explore project sections", anchor=False)
        st.page_link("pages/02_Breast_Cancer_Awareness.py", label="Breast cancer awareness (20 topics)", icon=":material/health_and_safety:", width="stretch")
        st.page_link("pages/03_Breast_Cancer_FAQ.py", label="Searchable FAQ (26 Q&As)", icon=":material/quiz:", width="stretch")
        st.page_link("pages/04_Real_World_Data_Analysis.py", label="Real-world SEER & WHO analysis", icon=":material/public:", width="stretch")
        st.page_link("pages/05_Medical_Image_Gallery.py", label="Licensed medical image gallery", icon=":material/photo_library:", width="stretch")
        st.page_link("pages/08_Machine_Learning.py", label="ML models & prediction demo", icon=":material/model_training:", width="stretch")

show_medical_disclaimer()
