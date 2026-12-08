"""
Page 7 — EDA Analysis: Preserved WDBC exploratory feature analysis,
interactive histograms, boxplots, and correlation heatmap.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.ui_helpers import (
    VISUALIZATIONS_DIR,
    build_diagnosis_bar_spec,
    get_cleaned_data,
    get_eda_data,
)
from src.data_loader import FEATURE_COLUMNS

st.caption("Explore WDBC distributions, Benign vs. Malignant feature differences, outliers, and correlations.")

cleaned_df = get_cleaned_data()
eda_summary_df, overview = get_eda_data()

eda_view = st.segmented_control(
    "EDA section",
    ["Feature statistics & comparison", "Histograms & distributions", "Boxplots & outliers", "Correlation heatmap"],
    default="Feature statistics & comparison",
    required=True,
    key="eda_section_selector",
)

if eda_view == "Feature statistics & comparison":
    col1, col2 = st.columns([1, 1.3])
    with col1:
        with st.container(border=True):
            st.subheader("Diagnosis bar chart", anchor=False)
            st.echarts_chart(
                build_diagnosis_bar_spec(overview["benign_cases"], overview["malignant_cases"]),
                height=320,
                alt="Bar chart comparing Benign (357) and Malignant (212) counts",
            )
    with col2:
        with st.container(border=True):
            st.subheader("Top 10 features correlated with malignancy", anchor=False)
            top10 = (
                eda_summary_df.sort_values("correlation_with_target", ascending=False)
                .head(10)[["feature", "correlation_with_target"]]
                .sort_values("correlation_with_target", ascending=True)
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": top10},
                    "grid": {"left": "35%", "right": "8%", "top": "6%", "bottom": "10%"},
                    "xAxis": {"type": "value", "min": 0, "max": 1},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Pearson r",
                            "encode": {"x": "correlation_with_target", "y": "feature"},
                        }
                    ],
                },
                height=320,
                alt="Horizontal bar chart of top 10 features correlated with malignant diagnosis",
            )

    with st.container(border=True):
        st.subheader("Feature-wise statistical summary (mean, min, max, group means)", anchor=False)
        group_filter = st.pills(
            "Feature group",
            ["mean", "se", "worst"],
            default=["mean"],
            selection_mode="multi",
            key="eda_feature_group_filter",
        )
        if group_filter:
            filtered_summary = eda_summary_df[
                eda_summary_df["feature"].apply(lambda x: x.rsplit("_", 1)[-1] in group_filter)
            ]
        else:
            filtered_summary = eda_summary_df

        st.dataframe(
            filtered_summary[
                ["feature", "mean", "min", "max", "benign_mean", "malignant_mean", "correlation_with_target"]
            ],
            column_config={
                "feature": "Feature",
                "mean": st.column_config.NumberColumn("Mean", format="%.4f"),
                "min": st.column_config.NumberColumn("Min", format="%.4f"),
                "max": st.column_config.NumberColumn("Max", format="%.4f"),
                "benign_mean": st.column_config.NumberColumn("Benign Mean", format="%.4f"),
                "malignant_mean": st.column_config.NumberColumn("Malignant Mean", format="%.4f"),
                "correlation_with_target": st.column_config.NumberColumn("Target Corr (r)", format="%.4f"),
            },
            hide_index=True,
            alt="Feature-wise mean, minimum, maximum, Benign mean, Malignant mean, and target correlation",
        )

elif eda_view == "Histograms & distributions":
    with st.container(border=True):
        st.subheader("Interactive feature histogram by diagnosis", anchor=False)
        selected_feature = st.selectbox(
            "Select diagnostic feature",
            FEATURE_COLUMNS,
            index=0,
            key="eda_hist_feature",
        )
        bins = pd.cut(cleaned_df[selected_feature], bins=14)
        hist_df = (
            cleaned_df.assign(bin_range=bins.astype(str))
            .groupby(["bin_range", "diagnosis"], observed=False)
            .size()
            .unstack(fill_value=0)
            .reset_index()
        )
        if "B" not in hist_df.columns:
            hist_df["B"] = 0
        if "M" not in hist_df.columns:
            hist_df["M"] = 0

        st.echarts_chart(
            {
                "legend": {"top": 0},
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": hist_df[["bin_range", "B", "M"]]},
                "xAxis": {"type": "category", "axisLabel": {"rotate": 30}},
                "yAxis": {"type": "value", "name": "Cases"},
                "series": [
                    {"type": "bar", "name": "Benign (B)", "encode": {"x": "bin_range", "y": "B"}},
                    {"type": "bar", "name": "Malignant (M)", "encode": {"x": "bin_range", "y": "M"}},
                ],
            },
            height=360,
            alt=f"Histogram comparing {selected_feature} distributions for Benign and Malignant tumors",
        )

    hist_img = VISUALIZATIONS_DIR / "feature_histograms.png"
    if hist_img.exists():
        with st.container(border=True):
            st.subheader("Key diagnostic feature histograms (saved report chart)", anchor=False)
            st.image(
                str(hist_img),
                alt="Six-panel histogram showing Malignant tumors shifted toward higher nuclear size and concavity",
            )

elif eda_view == "Boxplots & outliers":
    with st.container(border=True):
        st.subheader("Mean feature comparison (Benign vs. Malignant)", anchor=False)
        mean_comp_img = VISUALIZATIONS_DIR / "mean_feature_comparison.png"
        if mean_comp_img.exists():
            st.image(
                str(mean_comp_img),
                alt="Grouped bar chart comparing normalized mean nuclear features between Benign and Malignant tumors",
            )

    with st.container(border=True):
        st.subheader("Boxplots & outlier analysis", anchor=False)
        box_img = VISUALIZATIONS_DIR / "feature_boxplots_outliers.png"
        if box_img.exists():
            st.image(
                str(box_img),
                alt="Boxplots showing medians, interquartile ranges, and outliers for six key nuclear features",
            )

elif eda_view == "Correlation heatmap":
    with st.container(border=True):
        st.subheader("Correlation heatmap (mean nuclear features & target)", anchor=False)
        heatmap_img = VISUALIZATIONS_DIR / "correlation_heatmap.png"
        if heatmap_img.exists():
            st.image(
                str(heatmap_img),
                alt="Pearson correlation heatmap showing strong positive correlations among radius, perimeter, area, and diagnosis",
            )
