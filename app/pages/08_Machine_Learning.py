"""
Page 8 — Machine Learning: Preserves all three mandatory models, comparison,
and interactive educational prediction demo with clear WDBC scope boundaries.
"""

from __future__ import annotations

import streamlit as st

from app.ui_helpers import (
    build_model_metrics_spec,
    get_evaluation_tables,
    get_sample_profiles,
    run_single_prediction,
    show_medical_disclaimer,
)
from src.train_models import MODEL_FILENAMES

st.caption("Compare Logistic Regression, Decision Tree, and Random Forest trained on the 80:20 WDBC split.")

comparison_df, _ = get_evaluation_tables()

col1, col2, col3 = st.columns(3)
model_descriptions = [
    (
        col1,
        "Logistic Regression",
        "Linear baseline classifier using StandardScaler. Fast, interpretable, and estimates calibrated probabilities.",
    ),
    (
        col2,
        "Decision Tree",
        "Rule-based tree splitting features by Gini impurity. Easy to visualize and naturally scale-invariant.",
    ),
    (
        col3,
        "Random Forest",
        "Ensemble of multiple Decision Trees trained via bagging. Reduces overfitting and achieves strong generalization.",
    ),
]

for col, m_name, desc in model_descriptions:
    row = comparison_df[comparison_df["Model"] == m_name].iloc[0]
    with col:
        with st.container(border=True, height="stretch"):
            st.markdown(f"**{m_name}**")
            st.metric("Test accuracy", f"{row['Accuracy'] * 100:.2f}%", f"ROC-AUC: {row['ROC_AUC']:.4f}")
            st.caption(desc)

with st.container(border=True):
    st.subheader("Model performance comparison", anchor=False)
    st.echarts_chart(
        build_model_metrics_spec(comparison_df),
        height=320,
        alt="Comparison of Accuracy, Precision, Recall, F1-Score, and ROC-AUC across Logistic Regression, Decision Tree, and Random Forest",
    )

st.info(
    "The WDBC dataset contains 569 Fine Needle Aspirate (FNA) nuclear feature records from a single "
    "historical cohort. It does NOT represent all real-world breast cancer patients or subtypes, and "
    "these models cannot diagnose a real patient.",
    title="Important Model Scope & Limitation",
    icon=":material/info:",
)

# Interactive Educational Prediction Demo
with st.container(border=True):
    st.subheader("Interactive prediction demonstration (educational only)", anchor=False)
    show_medical_disclaimer()

    profiles = get_sample_profiles()
    profile_keys = [
        "radius_mean",
        "texture_mean",
        "perimeter_mean",
        "area_mean",
        "smoothness_mean",
        "concavity_mean",
        "concave_points_mean",
        "radius_worst",
    ]

    def sync_profile_inputs() -> None:
        chosen = st.session_state.ml_pred_profile
        vals = profiles[chosen]
        for feat in profile_keys:
            st.session_state[f"in_{feat}"] = float(vals[feat])

    top_col1, top_col2 = st.columns(2)
    with top_col1:
        selected_model = st.selectbox(
            "Choose trained model",
            list(MODEL_FILENAMES.keys()),
            index=2,
            key="ml_pred_model",
        )
    with top_col2:
        selected_profile_name = st.selectbox(
            "Load baseline feature profile",
            list(profiles.keys()),
            index=0,
            key="ml_pred_profile",
            on_change=sync_profile_inputs,
        )

    base_features = profiles[selected_profile_name].copy()
    for feat in profile_keys:
        state_key = f"in_{feat}"
        if state_key not in st.session_state:
            st.session_state[state_key] = float(base_features[feat])

    st.caption(
        "Adjust the key nuclear measurements below (remaining features default to the selected "
        "baseline profile) and click **Run prediction**."
    )

    with st.form("prediction_form"):
        f_col1, f_col2, f_col3, f_col4 = st.columns(4)
        with f_col1:
            radius_mean = st.number_input("Radius mean", min_value=1.0, max_value=50.0, step=0.1, key="in_radius_mean")
            smoothness_mean = st.number_input("Smoothness mean", min_value=0.01, max_value=0.30, step=0.005, format="%.4f", key="in_smoothness_mean")
        with f_col2:
            texture_mean = st.number_input("Texture mean", min_value=1.0, max_value=60.0, step=0.1, key="in_texture_mean")
            concavity_mean = st.number_input("Concavity mean", min_value=0.0, max_value=1.0, step=0.005, format="%.4f", key="in_concavity_mean")
        with f_col3:
            perimeter_mean = st.number_input("Perimeter mean", min_value=10.0, max_value=300.0, step=1.0, key="in_perimeter_mean")
            concave_points_mean = st.number_input("Concave points mean", min_value=0.0, max_value=0.50, step=0.005, format="%.4f", key="in_concave_points_mean")
        with f_col4:
            area_mean = st.number_input("Area mean", min_value=50.0, max_value=4000.0, step=10.0, key="in_area_mean")
            radius_worst = st.number_input("Radius worst", min_value=1.0, max_value=60.0, step=0.1, key="in_radius_worst")

        submitted = st.form_submit_button("Run prediction", type="primary", icon=":material/science:")

    if submitted:
        input_payload = base_features.copy()
        input_payload.update(
            {
                "radius_mean": radius_mean,
                "texture_mean": texture_mean,
                "perimeter_mean": perimeter_mean,
                "area_mean": area_mean,
                "smoothness_mean": smoothness_mean,
                "concavity_mean": concavity_mean,
                "concave_points_mean": concave_points_mean,
                "radius_worst": radius_worst,
            }
        )
        try:
            result = run_single_prediction(input_payload, model_name=selected_model)
            label = result["predicted_label"]
            benign_p = result["benign_probability"] * 100
            malignant_p = result["malignant_probability"] * 100

            if label == "Benign":
                st.success(
                    f"Model **{result['model_name']}** classified the WDBC feature sample as **Benign (Class 0)** "
                    f"({benign_p:.1f}% Benign / {malignant_p:.1f}% Malignant). Educational demo only—not a clinical result.",
                    title="Demo prediction: Benign",
                    icon=":material/check_circle:",
                )
            else:
                st.error(
                    f"Model **{result['model_name']}** classified the WDBC feature sample as **Malignant (Class 1)** "
                    f"({malignant_p:.1f}% Malignant / {benign_p:.1f}% Benign). Educational demo only—not a clinical result.",
                    title="Demo prediction: Malignant",
                    icon=":material/warning:",
                )
        except Exception as exc:
            st.error(
                f"Prediction could not be completed: {exc}",
                title="Input validation error",
                icon=":material/warning:",
            )
