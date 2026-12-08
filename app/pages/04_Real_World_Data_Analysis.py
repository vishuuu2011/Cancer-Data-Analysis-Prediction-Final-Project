"""
Page 4 — Real-World Data Analysis: Verified India & Global Breast Cancer
Epidemiology (IARC Cancer Over Time, IARC GLOBOCAN 2024, WHO GHO,
WHO Mortality DB, ICMR-NCDIR NCRP, and NCI SEER).

Strictly preserves original units, reporting periods, and missing years
without fabricating, copying, or interpolating unavailable data.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.ui_helpers import get_real_world_bundle, show_medical_disclaimer
from src.real_world_data import (
    INDICATORS,
    download_and_prepare_real_world_data,
    get_available_years_for_selection,
    get_supported_countries,
    query_country_indicator_series,
)

st.caption(
    "Traceable, source-backed population epidemiology for India and global countries. "
    "Missing years are shown as unavailable—never fabricated or interpolated."
)

bundle = get_real_world_bundle()
datasets = bundle["datasets"]
cy_df: pd.DataFrame = datasets["country_year_indicators"]
g24_df: pd.DataFrame = datasets["globocan_2024"]
pbcr_df: pd.DataFrame = datasets["ncdir_pbcr"]
india_age_df: pd.DataFrame = datasets["india_age_specific"]
extent_df: pd.DataFrame = datasets["ncdir_extent"]
who_surv_df: pd.DataFrame = datasets["who_survival"]
catalog_df: pd.DataFrame = datasets["sources_catalog"]

# Epidemiological Definitions + Cache Refresh Bar
with st.container(border=True):
    top_l, top_r = st.columns([4, 1], vertical_alignment="center")
    with top_l:
        st.subheader("Key epidemiological definitions", anchor=False)
    with top_r:
        if st.button("Refresh data cache", icon=":material/refresh:", key="rw_refresh_cache", width="stretch"):
            try:
                download_and_prepare_real_world_data(force_download=True)
            except Exception as exc:
                st.warning(
                    f"Using locally cached verified files (live refresh unavailable: {exc}).",
                    title="Offline / cached mode",
                    icon=":material/warning:",
                )
            st.cache_data.clear()
            st.rerun()

    st.table(
        {
            "Incidence": "Number or rate of NEW breast cancer cases diagnosed during a given period.",
            "Mortality": "Number or rate of DEATHS attributed to breast cancer during a given period.",
            "Age-standardized rate (ASR)": "Rate per 100,000 women adjusted to a standard world population age structure so countries can be compared fairly.",
            "Prevalence (5-year)": "Total number of women currently living within 5 years of a breast cancer diagnosis.",
        },
        border="horizontal",
        alt="Definitions of Incidence, Mortality, Age-standardized rate, and 5-year Prevalence",
    )

# =============================================================================
# SECTION A: INTERACTIVE COUNTRY, INDICATOR & YEAR-RANGE EXPLORER
# =============================================================================
with st.container(border=True):
    st.subheader("Country, indicator & year-range explorer", anchor=False)

    countries = get_supported_countries(cy_df)
    default_country_idx = countries.index("India") if "India" in countries else 0

    col_c, col_i, col_s = st.columns([1.1, 1.4, 1.2])
    with col_c:
        selected_country = st.selectbox(
            "Country",
            countries,
            index=default_country_idx,
            key="rw_country_selector",
        )
    with col_i:
        selected_indicator = st.selectbox(
            "Data indicator",
            INDICATORS,
            index=2,  # Default: Age-standardized incidence rate
            key="rw_indicator_selector",
        )
    with col_s:
        country_sources = sorted(
            cy_df.loc[cy_df["Country"] == selected_country, "Source"].unique().tolist()
        )
        source_options = ["All verified sources"] + country_sources
        selected_source = st.selectbox(
            "Data source",
            source_options,
            index=0,
            key="rw_source_selector",
        )

    # Dynamically derive available years from actual records (never hardcoded)
    pair_years = get_available_years_for_selection(
        cy_df,
        country=selected_country,
        indicator=selected_indicator,
        source_filter=selected_source,
    )
    country_all_years = sorted(
        int(y)
        for y in cy_df.loc[cy_df["Country"] == selected_country, "Year"].unique().tolist()
    )
    dropdown_years = pair_years if pair_years else country_all_years
    if not dropdown_years:
        dropdown_years = [2024]

    col_y1, col_y2 = st.columns(2)
    with col_y1:
        start_year = st.selectbox(
            "Start year (from actual records)",
            dropdown_years,
            index=0,
            key="rw_start_year",
        )
    with col_y2:
        end_year = st.selectbox(
            "End year (from actual records)",
            dropdown_years,
            index=len(dropdown_years) - 1,
            key="rw_end_year",
        )

    if end_year < start_year:
        st.warning(
            "End year is earlier than Start year. Please select an End year >= Start year.",
            title="Invalid year range",
            icon=":material/warning:",
        )
    else:
        query_res = query_country_indicator_series(
            cy_df,
            country=selected_country,
            indicator=selected_indicator,
            start_year=int(start_year),
            end_year=int(end_year),
            source_filter=selected_source,
        )

        if not query_res["has_data"]:
            st.error(
                "No verified data is available for this country, indicator and year from the selected source.",
                title="No verified data available",
                icon=":material/warning:",
            )
            if query_res["alternative_sources"]:
                alt_src_txt = ", ".join(query_res["alternative_sources"])
                alt_yr_txt = (
                    f"{min(query_res['alternative_years'])}–{max(query_res['alternative_years'])}"
                    if len(query_res["alternative_years"]) > 1
                    else str(query_res["alternative_years"][0])
                )
                st.info(
                    f"Alternative verified data exists for **{selected_country}** — **{selected_indicator}** "
                    f"from: **{alt_src_txt}** (available year(s): **{alt_yr_txt}**). "
                    "Switch the Data source or Year range above to inspect it.",
                    title="Alternative verified source available",
                    icon=":material/info:",
                )
        else:
            rec_df = query_res["records_df"]
            unit_label = str(rec_df["Unit"].iloc[0])
            sources_used = ", ".join(rec_df["Source"].unique().tolist())
            retrieved_date = str(rec_df["Retrieved_Date"].iloc[0])

            # Summary KPIs for the active query
            with st.container(horizontal=True):
                st.metric("Country & indicator", selected_country, selected_indicator, delta_color="off", border=True)
                st.metric("Latest available year", str(query_res["latest_year"]), border=True)
                st.metric("Actual observations", str(query_res["observation_count"]), border=True)
                st.metric("Retrieved date", retrieved_date, sources_used, delta_color="off", border=True)

            # Build full integer year axis with null for missing years so line NEVER bridges gaps
            year_span = list(range(int(start_year), int(end_year) + 1))
            # If multiple sources exist in same year, keep latest/distinct line or average? Never mix: show by source!
            pivot_src = (
                rec_df.pivot_table(index="Year", columns="Source", values="Value", aggfunc="first")
                .reindex(year_span)
                .reset_index()
            )
            pivot_src["Year"] = pivot_src["Year"].astype(str)
            src_cols = [c for c in pivot_src.columns if c != "Year"]

            st.markdown(
                f"**Year-Wise Trend — {selected_country} | {selected_indicator}**  \n"
                f"Unit: `{unit_label}` • Range: `{start_year}–{end_year}` • Source(s): `{sources_used}`"
            )
            st.echarts_chart(
                {
                    "legend": {"top": 0},
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": pivot_src},
                    "xAxis": {"type": "category", "name": "Year"},
                    "yAxis": {"type": "value", "name": unit_label},
                    "series": [
                        {
                            "type": "line",
                            "name": s_col,
                            "connectNulls": False,
                            "showSymbol": True,
                            "symbolSize": 7,
                            "encode": {"x": "Year", "y": s_col},
                        }
                        for s_col in src_cols
                    ],
                },
                height=340,
                alt=f"Year-wise chart of {selected_indicator} for {selected_country} ({start_year}-{end_year}) showing actual data points only without interpolating gaps",
            )

            if query_res["missing_years"]:
                missing_preview = ", ".join(str(y) for y in query_res["missing_years"][:20])
                extra = f" (+{len(query_res['missing_years']) - 20} more)" if len(query_res["missing_years"]) > 20 else ""
                st.caption(
                    f"Missing years in {start_year}–{end_year} (explicitly unavailable, not zero or interpolated): "
                    f"{missing_preview}{extra}."
                )

            # Filtered actual data table + CSV download
            display_cols = [
                "Country",
                "Year",
                "Indicator",
                "Value",
                "Unit",
                "Source",
                "Data_Type",
                "Coverage_Notes",
            ]
            st.dataframe(
                rec_df[display_cols],
                hide_index=True,
                alt=f"Verified data records for {selected_country} — {selected_indicator}",
            )
            csv_filename = f"{selected_country.lower().replace(' ', '_')}_{start_year}_{end_year}.csv"
            st.download_button(
                "Download filtered actual records (CSV)",
                data=rec_df[display_cols].to_csv(index=False).encode("utf-8"),
                file_name=csv_filename,
                mime="text/csv",
                icon=":material/download:",
            )

# =============================================================================
# SECTION B: DEDICATED INDIA-SPECIFIC BREAST CANCER ANALYSIS
# =============================================================================
with st.container(border=True):
    st.subheader("India-specific breast cancer analysis", anchor=False)
    st.caption(
        "National estimates (IARC GLOBOCAN 2024 & WHO GHO) are kept strictly separate from "
        "sub-national Population-Based Cancer Registry (PBCR) data (IARC Cancer Over Time & ICMR-NCDIR)."
    )

    ind_g24 = g24_df[g24_df["Country"] == "India"].iloc[0]
    ind_surv = who_surv_df[who_surv_df["Country"] == "India"].iloc[0]

    with st.container(horizontal=True):
        st.metric(
            "India national incidence (2024 est.)",
            f"{int(ind_g24['Incidence_Cases']):,}",
            f"ASIR {ind_g24['Incidence_ASR_Per_100k']:.2f} per 100k (GLOBOCAN)",
            delta_color="off",
            border=True,
        )
        st.metric(
            "India national mortality (2024 est.)",
            f"{int(ind_g24['Mortality_Deaths']):,}",
            f"ASMR {ind_g24['Mortality_ASR_Per_100k']:.2f} per 100k (GLOBOCAN)",
            delta_color="off",
            border=True,
        )
        st.metric(
            "India 5-year prevalence (2024 est.)",
            f"{int(ind_g24['Prevalence_5Yr_Cases']):,}",
            "Active cases within 5 yrs",
            delta_color="off",
            border=True,
        )
        st.metric(
            "India 5-yr net survival (2021)",
            f"{ind_surv['Five_Year_Net_Survival_Pct']:.2f}%",
            "WHO GHO (vs. 90.94% USA)",
            delta_color="off",
            border=True,
        )

    ind_col1, ind_col2 = st.columns(2)
    with ind_col1:
        ind_ts = cy_df[
            (cy_df["Country"] == "India")
            & (cy_df["Source"] == "IARC Cancer Over Time (v2.2)")
            & (cy_df["Indicator"] == "Age-standardized incidence rate")
        ].sort_values("Year").copy()
        ind_ts["Year"] = ind_ts["Year"].astype(str)
        st.markdown("**India PBCR observed incidence rate trend (2003–2017)**")
        st.caption(
            "Source: IARC Cancer Over Time (Mumbai, Chennai, Barshi, Dindigul Ambilikkai PBCRs; ~1.5% coverage; Observed)"
        )
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": ind_ts[["Year", "Value"]]},
                "xAxis": {"type": "category", "name": "Year"},
                "yAxis": {"type": "value", "name": "ASIR per 100k"},
                "series": [
                    {
                        "type": "line",
                        "name": "India 4-PBCR ASIR",
                        "showSymbol": True,
                        "encode": {"x": "Year", "y": "Value"},
                    }
                ],
            },
            height=300,
            alt="India 4-PBCR observed age-standardized breast cancer incidence rate rising from 25.48 in 2003 to 34.92 in 2017",
        )

    with ind_col2:
        latest_ind_age = india_age_df[india_age_df["Year"] == india_age_df["Year"].max()].copy()
        st.markdown(f"**India age-specific incidence rate ({int(latest_ind_age['Year'].iloc[0])}, Observed)**")
        st.caption("Source: IARC Cancer Over Time (4 Indian PBCRs) | Unit: Rate per 100,000 women")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": latest_ind_age[["Age_Group", "Age_Specific_Rate_Per_100k"]]},
                "xAxis": {"type": "category", "axisLabel": {"rotate": 35}},
                "yAxis": {"type": "value", "name": "Rate per 100k"},
                "series": [
                    {
                        "type": "bar",
                        "name": "Age-Specific Rate",
                        "encode": {"x": "Age_Group", "y": "Age_Specific_Rate_Per_100k"},
                    }
                ],
            },
            height=300,
            alt="India 2017 age-specific breast cancer incidence rates across 18 age brackets from 0-4 to 85+",
        )

    # State / PBCR-wise India analysis (ICMR-NCDIR 2012-2016)
    st.markdown("**State / UT & PBCR registry comparison in India (ICMR-NCDIR NCRP, Pooled Period 2012–2016)**")
    st.info(
        "Registry-based PBCR statistics represent specific districts/cities/states for the pooled "
        "2012–2016 reporting period and do NOT represent 100% national population coverage. "
        "Multi-year pooled rates are preserved as 2012–2016 and never split into annual guesses.",
        title="ICMR-NCDIR Registry Coverage Note",
        icon=":material/info:",
    )

    regions = ["All"] + sorted(pbcr_df["Region"].unique().tolist())
    sel_region = st.segmented_control(
        "Filter Indian PBCRs by region",
        regions,
        default="All",
        required=True,
        key="india_pbcr_region_filter",
    )
    pbcr_filtered = pbcr_df if sel_region == "All" else pbcr_df[pbcr_df["Region"] == sel_region]
    pbcr_chart_df = pbcr_filtered.sort_values("Age_Adjusted_Rate_AAR", ascending=False).head(15).sort_values("Age_Adjusted_Rate_AAR", ascending=True)

    pb_col1, pb_col2 = st.columns([1.2, 1])
    with pb_col1:
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": pbcr_chart_df[["Registry_or_State", "Age_Adjusted_Rate_AAR"]]},
                "grid": {"left": "38%", "right": "8%", "top": "6%", "bottom": "12%"},
                "xAxis": {"type": "value", "name": "AAR / 100k"},
                "yAxis": {"type": "category"},
                "series": [
                    {
                        "type": "bar",
                        "name": "Age-Adjusted Rate (AAR)",
                        "encode": {"x": "Age_Adjusted_Rate_AAR", "y": "Registry_or_State"},
                    }
                ],
            },
            height=380,
            alt="Horizontal bar chart comparing Age-Adjusted Breast Cancer Incidence Rates across Indian PBCRs (2012-2016)",
        )
    with pb_col2:
        st.dataframe(
            pbcr_filtered[["Registry_or_State", "Region", "Reporting_Period", "Cases_n", "Crude_Rate_CR", "Age_Adjusted_Rate_AAR", "Rank"]],
            height=380,
            hide_index=True,
            alt="ICMR-NCDIR NCRP 2012-2016 female breast cancer registry table across Indian states and districts",
        )

    st.markdown("**Clinical extent of breast cancer in India (ICMR-NCDIR HBCRs, 2012–2016)**")
    st.dataframe(
        extent_df[["Clinical_Extent", "Female_Cases_n", "Female_Pct", "Male_Cases_n", "Male_Pct", "Reporting_Period", "Source"]],
        hide_index=True,
        alt="ICMR-NCDIR HBCR clinical extent showing 57.0% locoregional and 29.0% localized female breast cancer cases",
    )

# =============================================================================
# SECTION C: COUNTRY COMPARISON, INCIDENCE VS MORTALITY & DATA AVAILABILITY
# =============================================================================
with st.container(border=True):
    st.subheader("Country comparison & incidence vs. mortality (GLOBOCAN 2024)", anchor=False)
    st.caption(
        "Comparing India with major global countries using uniform IARC GLOBOCAN 2024 definitions "
        "(Age-Standardized Rates per 100,000 women, World standard; Estimated / Modeled)."
    )

    comp_defaults = [
        c for c in ["India", "United States", "United Kingdom", "Germany", "Japan", "Australia", "China", "Brazil"]
        if c in g24_df["Country"].values
    ]
    chosen_comp = st.multiselect(
        "Select countries for side-by-side comparison",
        sorted(g24_df["Country"].unique().tolist()),
        default=comp_defaults,
        key="rw_globocan_compare",
    )
    if chosen_comp:
        comp_sub = g24_df[g24_df["Country"].isin(chosen_comp)].sort_values("Incidence_ASR_Per_100k", ascending=False)
        st.echarts_chart(
            {
                "legend": {"top": 0},
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": comp_sub[["Country", "Incidence_ASR_Per_100k", "Mortality_ASR_Per_100k"]]},
                "xAxis": {"type": "category", "axisLabel": {"rotate": 20}},
                "yAxis": {"type": "value", "name": "ASR per 100k Women"},
                "series": [
                    {"type": "bar", "name": "Incidence ASIR (per 100k)", "encode": {"x": "Country", "y": "Incidence_ASR_Per_100k"}},
                    {"type": "bar", "name": "Mortality ASMR (per 100k)", "encode": {"x": "Country", "y": "Mortality_ASR_Per_100k"}},
                ],
            },
            height=340,
            alt="Grouped bar chart comparing breast cancer ASIR and ASMR across India and selected countries in IARC GLOBOCAN 2024",
        )
        st.dataframe(
            comp_sub[["Country", "Year", "Incidence_Cases", "Incidence_ASR_Per_100k", "Mortality_Deaths", "Mortality_ASR_Per_100k", "Prevalence_5Yr_Cases", "Data_Type"]],
            hide_index=True,
            alt="IARC GLOBOCAN 2024 breast cancer incidence, mortality, ASIR, ASMR, and 5-year prevalence table",
        )

# Data Availability Matrix across key countries
with st.container(border=True):
    st.subheader("Data availability overview across major countries & indicators", anchor=False)
    avail_countries = ["India", "United States", "United Kingdom", "Germany", "Japan", "Australia", "China", "Brazil"]
    avail_rows = []
    for c in avail_countries:
        sub_c = cy_df[cy_df["Country"] == c]
        row_dict: dict[str, str] = {"Country": c}
        for ind in INDICATORS:
            sub_ci = sub_c[sub_c["Indicator"] == ind]
            if sub_ci.empty:
                row_dict[ind] = "Unavailable"
            else:
                yrs = sorted(int(y) for y in sub_ci["Year"].unique())
                span = f"{yrs[0]}–{yrs[-1]}" if len(yrs) > 1 else str(yrs[0])
                row_dict[ind] = f"{len(yrs)} yr(s): {span}"
        avail_rows.append(row_dict)
    st.dataframe(
        pd.DataFrame(avail_rows),
        hide_index=True,
        alt="Matrix showing exact verified years available per country and indicator",
    )

# =============================================================================
# SECTION D: DATA SOURCES AND AVAILABILITY TRANSPARENCY
# =============================================================================
with st.container(border=True):
    st.subheader("Data sources and availability", anchor=False)
    st.dataframe(
        catalog_df,
        column_config={"Source_URL": st.column_config.LinkColumn("Source URL")},
        hide_index=True,
        alt="Complete catalog of verified data sources, URLs, definitions, geographic coverage, units, retrieval dates, and limitations",
    )

show_medical_disclaimer()
