"""
Page 6 — Dataset Overview & Preprocessing: Preserves complete WDBC inspection
and leakage-free preprocessing workflow.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.ui_helpers import get_preprocessing_details, get_raw_data
from src.data_loader import FEATURE_COLUMNS

st.caption(
    "Inspect the original UCI WDBC dataset (569 cases, 30 diagnostic features) "
    "and review cleaning, target encoding, stratified 80:20 splitting, and scaling."
)

raw_df = get_raw_data()
prep = get_preprocessing_details()
summary = prep["summary"]
missing_total = int(raw_df.isnull().sum().sum())

section = st.segmented_control(
    "Choose section",
    ["Dataset overview", "Data preprocessing"],
    default="Dataset overview",
    required=True,
    key="wdbc_overview_prep_section",
)

if section == "Dataset overview":
    with st.container(horizontal=True):
        st.metric("Total records", f"{raw_df.shape[0]:,}", border=True)
        st.metric("Total raw columns", f"{raw_df.shape[1]}", border=True)
        st.metric("Diagnostic features", f"{len(FEATURE_COLUMNS)}", border=True)
        st.metric("Missing values", f"{missing_total}", border=True)

    with st.container(border=True):
        st.subheader("Dataset preview", anchor=False)
        with st.container(horizontal=True, vertical_alignment="bottom"):
            diagnosis_filter = st.segmented_control(
                "Filter by diagnosis",
                ["All", "Benign (B)", "Malignant (M)"],
                default="All",
                required=True,
                key="overview_diag_filter",
            )
            preview_rows = st.slider(
                "Rows to preview",
                min_value=5,
                max_value=50,
                value=10,
                step=5,
                key="overview_row_limit",
            )
            st.download_button(
                "Download raw CSV",
                data=raw_df.to_csv(index=False).encode("utf-8"),
                file_name="wdbc_raw.csv",
                mime="text/csv",
                icon=":material/download:",
            )

        filtered_df = raw_df.copy()
        if diagnosis_filter == "Benign (B)":
            filtered_df = filtered_df[filtered_df["diagnosis"] == "B"]
        elif diagnosis_filter == "Malignant (M)":
            filtered_df = filtered_df[filtered_df["diagnosis"] == "M"]

        st.dataframe(
            filtered_df.head(preview_rows),
            hide_index=True,
            alt="Preview of raw Breast Cancer Wisconsin Diagnostic Dataset records",
        )
        st.caption(f"Showing {min(preview_rows, len(filtered_df))} of {len(filtered_df)} matching records.")

    col1, col2 = st.columns([1, 1.3])
    with col1:
        with st.container(border=True):
            st.subheader("Columns, data types & missing values", anchor=False)
            schema_df = pd.DataFrame(
                {
                    "Column": raw_df.columns,
                    "Data type": raw_df.dtypes.astype(str).values,
                    "Non-null count": raw_df.notnull().sum().values,
                    "Missing values": raw_df.isnull().sum().values,
                }
            )
            st.dataframe(
                schema_df,
                height=420,
                hide_index=True,
                alt="Column names, data types, non-null counts, and missing value counts",
            )

    with col2:
        with st.container(border=True):
            st.subheader("Statistical summary", anchor=False)
            stats_df = raw_df[FEATURE_COLUMNS].describe().T.reset_index().rename(columns={"index": "Feature"})
            st.dataframe(
                stats_df[["Feature", "count", "mean", "std", "min", "50%", "max"]],
                height=420,
                column_config={
                    "count": st.column_config.NumberColumn("Count", format="%d"),
                    "mean": st.column_config.NumberColumn("Mean", format="%.4f"),
                    "std": st.column_config.NumberColumn("Std dev", format="%.4f"),
                    "min": st.column_config.NumberColumn("Min", format="%.4f"),
                    "50%": st.column_config.NumberColumn("Median", format="%.4f"),
                    "max": st.column_config.NumberColumn("Max", format="%.4f"),
                },
                hide_index=True,
                alt="Statistical summary of the 30 diagnostic numeric features",
            )

else:
    with st.container(horizontal=True):
        st.metric("Missing values found", f"{summary['missing_values_total']}", border=True)
        st.metric("Duplicate rows removed", f"{summary['duplicate_rows_removed']}", border=True)
        st.metric("Training samples (80%)", f"{prep['X_train_shape'][0]}", border=True)
        st.metric("Testing samples (20%)", f"{prep['X_test_shape'][0]}", border=True)

    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.subheader("Cleaning, feature removal & encoding", anchor=False)
            st.table(
                {
                    "Rows before cleaning": str(summary["rows_before"]),
                    "Rows after cleaning": str(summary["rows_after"]),
                    "Dropped irrelevant column": ", ".join(summary["dropped_columns"]),
                    "Retained diagnostic features": str(summary["feature_count"]),
                    "Target encoding": "B (Benign) -> 0, M (Malignant) -> 1",
                    "Missing value imputer": "Median imputation (fit on train only)",
                },
                border="horizontal",
                alt="Summary of data cleaning steps, dropped ID column, and target encoding",
            )
            st.info(
                "Removing the `id` column prevents Machine Learning models from memorizing "
                "patient identifiers instead of genuine nuclear morphology.",
                title="Why drop the ID column?",
                icon=":material/info:",
            )

    with col2:
        with st.container(border=True):
            st.subheader("Stratified train-test split", anchor=False)
            split_df = pd.DataFrame(
                {
                    "Split": ["Training (80%)", "Testing (20%)"],
                    "Benign (0)": [prep["y_train_counts"].get(0, 0), prep["y_test_counts"].get(0, 0)],
                    "Malignant (1)": [prep["y_train_counts"].get(1, 0), prep["y_test_counts"].get(1, 0)],
                }
            )
            st.echarts_chart(
                {
                    "legend": {"top": 0},
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": split_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "name": "Records"},
                    "series": [
                        {"type": "bar", "stack": "total", "name": "Benign (0)", "encode": {"x": "Split", "y": "Benign (0)"}},
                        {"type": "bar", "stack": "total", "name": "Malignant (1)", "encode": {"x": "Split", "y": "Malignant (1)"}},
                    ],
                },
                height=260,
                alt="Stratified 80:20 train-test split showing preserved Benign and Malignant proportions",
            )
            st.caption("Stratified splitting (`random_state=42`) keeps the 62.7% / 37.3% ratio identical across splits.")

    with st.container(border=True):
        st.subheader("StandardScaler & data leakage prevention", anchor=False)
        st.markdown(
            "Diagnostic features span very different numeric scales—`area_mean` ranges into thousands "
            "while `smoothness_mean` is near `0.10`. **StandardScaler** standardizes each training "
            "feature to mean `0` and std `1`, **fitted strictly on `X_train`** so test statistics never leak into training."
        )
        tab_before, tab_after = st.tabs(
            ["Before scaling (raw X_train)", "After StandardScaler (scaled X_train)"],
            on_change="rerun",
        )
        if tab_before.open:
            with tab_before:
                st.dataframe(
                    prep["X_train_sample"].reset_index().rename(columns={"index": "Feature"}),
                    hide_index=True,
                    alt="Sample feature statistics on training data before StandardScaler",
                )
        if tab_after.open:
            with tab_after:
                st.dataframe(
                    prep["X_train_scaled_sample"].reset_index().rename(columns={"index": "Feature"}),
                    hide_index=True,
                    alt="Sample feature statistics on training data after StandardScaler showing mean near zero",
                )
