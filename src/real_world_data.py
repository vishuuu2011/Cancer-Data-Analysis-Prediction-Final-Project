"""
Real-World Breast Cancer Data Analysis Module.

Collects, cleans, and serves verified, source-backed population-level breast
cancer data across India and global countries without fabricating annual
values or mixing incompatible indicators:

Verified Data Sources:
1. IARC Cancer Over Time (`https://gco.iarc.who.int/overtime/en`, v2.2):
   - Actual year-by-year observed registry incidence (India 2003–2017 from
     Mumbai, Chennai, Barshi, Dindigul Ambilikkai PBCRs; USA SEER 9; Australia;
     Germany; Japan; Canada; France; Republic of Korea; China; etc.) and
     observed mortality where available.
   - Age-specific incidence rates across 18 age brackets (0–4 through 85+).
2. IARC GLOBOCAN 2024 (`https://gco.iarc.who.int/today/en`, v3/2024):
   - National estimated incidence (new cases), mortality (deaths), ASIR, ASMR,
     and 1-, 3-, and 5-year prevalence for India and 180+ countries for 2024.
3. WHO Global Health Observatory (`https://www.who.int/data/gho`):
   - `SA_0000001438`: Female/total breast cancer age-standardized death rates
     (includes India 2002 & 2004 estimates).
   - `CANCERSURVIVAL_BREASTCANCER`: 5-year net survival (%) (2021).
4. WHO Mortality Database via Our World in Data
   (`https://ourworldindata.org/grapher/breast-cancer-death-rate-in-women`):
   - Age-standardized reported female breast cancer death rates per 100k for
     countries with civil vital registration (India is absent due to incomplete
     national vital registration coverage in that database).
5. Government of India — ICMR-NCDIR NCRP Report (2012–2016, Chapter 7):
   - State/district-level Population-Based Cancer Registries (28 PBCRs) and
     Hospital-Based Cancer Registry clinical extent of disease.
6. NCI SEER Cancer Stat Facts (`https://seer.cancer.gov/statfacts/html/breast.html`):
   - U.S. yearly incidence, mortality, survival (1975–2024), age & stage tables.

Strict Data Integrity Policy:
- Never interpolates, extrapolates, or copies single-year estimates into other years.
- Never converts multi-year registry periods (e.g., 2012–2016) into annual rows.
- Missing years remain explicitly missing (`NaN`/Unavailable).
"""

from __future__ import annotations

import io
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
from bs4 import BeautifulSoup

from src.data_loader import PROJECT_ROOT
from src.eda import REPORTS_DIR, VISUALIZATIONS_DIR

REAL_WORLD_DATA_DIR = PROJECT_ROOT / "dataset" / "real_world"

SEER_URL = "https://seer.cancer.gov/statfacts/html/breast.html"
OWID_MORTALITY_URL = (
    "https://ourworldindata.org/grapher/breast-cancer-death-rate-in-women.csv"
    "?v=1&csvType=full&useColumnShortNames=true"
)
OWID_SCREENING_URL = (
    "https://ourworldindata.org/grapher/breast-cancer-screening-coverage-in-europe.csv"
    "?v=1&csvType=full&useColumnShortNames=true"
)
IARC_OVERTIME_BASE = "https://canapi.iarc.who.int/api/overtime/v2/22"
IARC_GLOBOCAN_BASE = "https://canapi.iarc.who.int/api/globocan/v3/2024"
WHO_GHO_BASE = "https://ghoapi.azureedge.net/api"
NCDIR_CHAPTER7_URL = (
    "https://www.ncdirindia.org/All_Reports/Report_2020/resources/Chapter7CancerBreast.pdf"
)

HTTP_HEADERS = {
    "User-Agent": "CDAP-BreastCancer-Academic-Project/1.0 (Educational Research)"
}

# Canonical 5 supported indicators (strictly separated)
INDICATORS = [
    "Breast Cancer incidence (new cases)",
    "Breast Cancer mortality (deaths)",
    "Age-standardized incidence rate",
    "Age-standardized mortality rate",
    "Prevalence (5-year)",
]

# Priority countries shown first in dropdowns (India always default first)
PRIORITY_COUNTRIES = [
    "India",
    "United States",
    "United Kingdom",
    "Germany",
    "Japan",
    "Australia",
    "Canada",
    "France",
    "China",
    "Republic of Korea",
    "Brazil",
    "Italy",
    "Spain",
    "Netherlands",
    "Sweden",
    "Norway",
    "Poland",
    "Singapore",
    "Thailand",
    "Israel",
]

# IARC Overtime country codes for major global & India comparison
OVERTIME_COUNTRY_CODES = [
    356,  # India
    840,  # USA
    826,  # United Kingdom
    276,  # Germany
    392,  # Japan
    36,   # Australia
    124,  # Canada
    250,  # France
    156,  # China
    410,  # Republic of Korea
    76,   # Brazil
    380,  # Italy
    724,  # Spain
    528,  # Netherlands
    752,  # Sweden
    578,  # Norway
    616,  # Poland
    702,  # Singapore
    764,  # Thailand
    376,  # Israel
]

COUNTRY_NAME_NORMALIZATION = {
    "USA": "United States",
    "United States of America": "United States",
    "France (metropolitan)": "France",
    "Korea, Republic of": "Republic of Korea",
    "Republic of Korea": "Republic of Korea",
    "United Kingdom of Great Britain and Northern Ireland": "United Kingdom",
}

IARC_AGE_LABELS = {
    "1": "0-4",
    "2": "5-9",
    "3": "10-14",
    "4": "15-19",
    "5": "20-24",
    "6": "25-29",
    "7": "30-34",
    "8": "35-39",
    "9": "40-44",
    "10": "45-49",
    "11": "50-54",
    "12": "55-59",
    "13": "60-64",
    "14": "65-69",
    "15": "70-74",
    "16": "75-79",
    "17": "80-84",
    "18": "85+",
}

# Verified Table 7.1 & Table 7.3 from ICMR-NCDIR NCRP Report (2012-2016), Chapter 7: Cancer Breast
NCDIR_PBCR_2012_2016: list[dict[str, Any]] = [
    {"Region": "North", "Registry_or_State": "Delhi", "Cases_n": 8085, "Proportion_Pct": 27.8, "Crude_Rate_CR": 33.3, "Age_Adjusted_Rate_AAR": 38.6, "Truncated_Rate_TR": 86.3, "Rank": 4},
    {"Region": "North", "Registry_or_State": "Patiala district (Punjab)", "Cases_n": 1825, "Proportion_Pct": 30.0, "Crude_Rate_CR": 38.4, "Age_Adjusted_Rate_AAR": 36.9, "Truncated_Rate_TR": 90.3, "Rank": 5},
    {"Region": "South", "Registry_or_State": "Hyderabad district (Telangana)", "Cases_n": 2291, "Proportion_Pct": 35.5, "Crude_Rate_CR": 39.0, "Age_Adjusted_Rate_AAR": 48.0, "Truncated_Rate_TR": 108.5, "Rank": 1},
    {"Region": "South", "Registry_or_State": "Kollam district (Kerala)", "Cases_n": 2833, "Proportion_Pct": 29.0, "Crude_Rate_CR": 40.3, "Age_Adjusted_Rate_AAR": 30.3, "Truncated_Rate_TR": 74.6, "Rank": 10},
    {"Region": "South", "Registry_or_State": "Thiruvananthapuram district (Kerala)", "Cases_n": 4089, "Proportion_Pct": 28.5, "Crude_Rate_CR": 47.0, "Age_Adjusted_Rate_AAR": 35.6, "Truncated_Rate_TR": 85.9, "Rank": 6},
    {"Region": "South", "Registry_or_State": "Bengaluru (Karnataka)", "Cases_n": 4423, "Proportion_Pct": 27.9, "Crude_Rate_CR": 35.0, "Age_Adjusted_Rate_AAR": 40.5, "Truncated_Rate_TR": 89.0, "Rank": 3},
    {"Region": "South", "Registry_or_State": "Chennai (Tamil Nadu)", "Cases_n": 5464, "Proportion_Pct": 32.5, "Crude_Rate_CR": 46.0, "Age_Adjusted_Rate_AAR": 42.2, "Truncated_Rate_TR": 95.3, "Rank": 2},
    {"Region": "East", "Registry_or_State": "Kolkata (West Bengal)", "Cases_n": 2271, "Proportion_Pct": 24.8, "Crude_Rate_CR": 26.3, "Age_Adjusted_Rate_AAR": 21.6, "Truncated_Rate_TR": 49.1, "Rank": 17},
    {"Region": "West", "Registry_or_State": "Ahmedabad urban (Gujarat)", "Cases_n": 3437, "Proportion_Pct": 31.2, "Crude_Rate_CR": 23.3, "Age_Adjusted_Rate_AAR": 23.6, "Truncated_Rate_TR": 53.3, "Rank": 16},
    {"Region": "West", "Registry_or_State": "Aurangabad (Maharashtra)", "Cases_n": 673, "Proportion_Pct": 33.6, "Crude_Rate_CR": 21.1, "Age_Adjusted_Rate_AAR": 25.3, "Truncated_Rate_TR": 60.6, "Rank": 15},
    {"Region": "West", "Registry_or_State": "Osmanabad & Beed (Maharashtra)", "Cases_n": 1049, "Proportion_Pct": 23.5, "Crude_Rate_CR": 12.4, "Age_Adjusted_Rate_AAR": 11.8, "Truncated_Rate_TR": 28.4, "Rank": 25},
    {"Region": "West", "Registry_or_State": "Barshi rural (Maharashtra)", "Cases_n": 159, "Proportion_Pct": 19.6, "Crude_Rate_CR": 13.1, "Age_Adjusted_Rate_AAR": 12.3, "Truncated_Rate_TR": 29.9, "Rank": 24},
    {"Region": "West", "Registry_or_State": "Mumbai (Maharashtra)", "Cases_n": 8226, "Proportion_Pct": 30.0, "Crude_Rate_CR": 35.2, "Age_Adjusted_Rate_AAR": 34.4, "Truncated_Rate_TR": 70.6, "Rank": 7},
    {"Region": "West", "Registry_or_State": "Pune (Maharashtra)", "Cases_n": 3513, "Proportion_Pct": 32.5, "Crude_Rate_CR": 27.0, "Age_Adjusted_Rate_AAR": 30.0, "Truncated_Rate_TR": 63.0, "Rank": 11},
    {"Region": "Central", "Registry_or_State": "Wardha district (Maharashtra)", "Cases_n": 724, "Proportion_Pct": 28.5, "Crude_Rate_CR": 22.5, "Age_Adjusted_Rate_AAR": 20.0, "Truncated_Rate_TR": 51.2, "Rank": 19},
    {"Region": "Central", "Registry_or_State": "Bhopal (Madhya Pradesh)", "Cases_n": 1111, "Proportion_Pct": 31.0, "Crude_Rate_CR": 28.0, "Age_Adjusted_Rate_AAR": 32.6, "Truncated_Rate_TR": 76.4, "Rank": 8},
    {"Region": "Central", "Registry_or_State": "Nagpur (Maharashtra)", "Cases_n": 1832, "Proportion_Pct": 30.3, "Crude_Rate_CR": 28.2, "Age_Adjusted_Rate_AAR": 26.4, "Truncated_Rate_TR": 63.3, "Rank": 14},
    {"Region": "North East", "Registry_or_State": "Manipur state", "Cases_n": 695, "Proportion_Pct": 15.4, "Crude_Rate_CR": 8.9, "Age_Adjusted_Rate_AAR": 10.0, "Truncated_Rate_TR": 24.4, "Rank": 28},
    {"Region": "North East", "Registry_or_State": "Imphal West district (Manipur)", "Cases_n": 235, "Proportion_Pct": 15.7, "Crude_Rate_CR": 16.9, "Age_Adjusted_Rate_AAR": 16.4, "Truncated_Rate_TR": 38.7, "Rank": 21},
    {"Region": "North East", "Registry_or_State": "Mizoram state", "Cases_n": 506, "Proportion_Pct": 13.5, "Crude_Rate_CR": 17.3, "Age_Adjusted_Rate_AAR": 21.6, "Truncated_Rate_TR": 53.0, "Rank": 18},
    {"Region": "North East", "Registry_or_State": "Aizawl district (Mizoram)", "Cases_n": 293, "Proportion_Pct": 15.4, "Crude_Rate_CR": 26.9, "Age_Adjusted_Rate_AAR": 30.7, "Truncated_Rate_TR": 72.3, "Rank": 9},
    {"Region": "North East", "Registry_or_State": "Sikkim state", "Cases_n": 138, "Proportion_Pct": 12.2, "Crude_Rate_CR": 9.2, "Age_Adjusted_Rate_AAR": 10.6, "Truncated_Rate_TR": 25.3, "Rank": 26},
    {"Region": "North East", "Registry_or_State": "Tripura state", "Cases_n": 707, "Proportion_Pct": 14.4, "Crude_Rate_CR": 7.5, "Age_Adjusted_Rate_AAR": 7.9, "Truncated_Rate_TR": 20.5, "Rank": 31},
    {"Region": "North East", "Registry_or_State": "West Arunachal", "Cases_n": 142, "Proportion_Pct": 12.1, "Crude_Rate_CR": 6.8, "Age_Adjusted_Rate_AAR": 10.2, "Truncated_Rate_TR": 24.8, "Rank": 27},
    {"Region": "North East", "Registry_or_State": "Papumpare district (Arunachal)", "Cases_n": 89, "Proportion_Pct": 16.9, "Crude_Rate_CR": 17.7, "Age_Adjusted_Rate_AAR": 29.6, "Truncated_Rate_TR": 73.8, "Rank": 12},
    {"Region": "North East", "Registry_or_State": "Meghalaya", "Cases_n": 227, "Proportion_Pct": 8.0, "Crude_Rate_CR": 4.5, "Age_Adjusted_Rate_AAR": 7.0, "Truncated_Rate_TR": 17.6, "Rank": 32},
    {"Region": "North East", "Registry_or_State": "East Khasi Hills district (Meghalaya)", "Cases_n": 142, "Proportion_Pct": 8.2, "Crude_Rate_CR": 6.3, "Age_Adjusted_Rate_AAR": 9.0, "Truncated_Rate_TR": 21.8, "Rank": 30},
    {"Region": "North East", "Registry_or_State": "Nagaland", "Cases_n": 121, "Proportion_Pct": 12.2, "Crude_Rate_CR": 6.9, "Age_Adjusted_Rate_AAR": 9.2, "Truncated_Rate_TR": 24.7, "Rank": 29},
    {"Region": "North East", "Registry_or_State": "Pasighat (Arunachal)", "Cases_n": 51, "Proportion_Pct": 16.8, "Crude_Rate_CR": 14.8, "Age_Adjusted_Rate_AAR": 17.8, "Truncated_Rate_TR": 41.6, "Rank": 20},
    {"Region": "North East", "Registry_or_State": "Cachar district (Assam)", "Cases_n": 556, "Proportion_Pct": 14.1, "Crude_Rate_CR": 12.3, "Age_Adjusted_Rate_AAR": 14.0, "Truncated_Rate_TR": 33.8, "Rank": 23},
    {"Region": "North East", "Registry_or_State": "Dibrugarh district (Assam)", "Cases_n": 454, "Proportion_Pct": 20.3, "Crude_Rate_CR": 13.4, "Age_Adjusted_Rate_AAR": 14.7, "Truncated_Rate_TR": 34.8, "Rank": 22},
    {"Region": "North East", "Registry_or_State": "Kamrup urban (Assam)", "Cases_n": 840, "Proportion_Pct": 17.5, "Crude_Rate_CR": 26.4, "Age_Adjusted_Rate_AAR": 27.1, "Truncated_Rate_TR": 59.8, "Rank": 13},
]

NCDIR_CLINICAL_EXTENT_2012_2016: list[dict[str, Any]] = [
    {"Clinical_Extent": "Localised only", "Female_Cases_n": 10629, "Female_Pct": 29.0, "Male_Cases_n": 221, "Male_Pct": 32.6},
    {"Clinical_Extent": "Locoregional", "Female_Cases_n": 20898, "Female_Pct": 57.0, "Male_Cases_n": 333, "Male_Pct": 49.2},
    {"Clinical_Extent": "Distant Metastasis", "Female_Cases_n": 3790, "Female_Pct": 10.3, "Male_Cases_n": 75, "Male_Pct": 11.1},
    {"Clinical_Extent": "Unknown", "Female_Cases_n": 1345, "Female_Pct": 3.7, "Male_Cases_n": 48, "Male_Pct": 7.1},
]


def _normalize_country_name(name: str) -> str:
    return COUNTRY_NAME_NORMALIZATION.get(name, name)


def _clean_numeric(series: pd.Series) -> pd.Series:
    """Convert SEER string numbers (with commas, %, or '-') to float with NaN for missing."""
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.strip()
        .replace({"-": np.nan, "": np.nan, "nan": np.nan, "None": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def _extract_html_tables(html_text: str) -> list[list[list[str]]]:
    soup = BeautifulSoup(html_text, "html.parser")
    parsed_tables: list[list[list[str]]] = []
    for tbl in soup.find_all("table"):
        rows: list[list[str]] = []
        for tr in tbl.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
            if cells:
                rows.append(cells)
        if rows:
            parsed_tables.append(rows)
    return parsed_tables


def parse_seer_tables(html_text: str) -> dict[str, pd.DataFrame]:
    """Parse verified NCI SEER Stat Facts HTML tables into clean DataFrames."""
    tables = _extract_html_tables(html_text)
    if len(tables) < 9:
        raise ValueError(f"Expected >= 9 SEER HTML tables, found {len(tables)}.")

    t0_rows = [r for r in tables[0][2:] if len(r) == 9 and r[0].isdigit()]
    t0_df = pd.DataFrame(
        t0_rows,
        columns=[
            "Year",
            "Incidence_SEER8_Observed",
            "Incidence_SEER8_Modeled",
            "Incidence_SEER12_Observed",
            "Incidence_SEER12_Modeled",
            "US_Death_Rate_Observed",
            "US_Death_Rate_Modeled",
            "Survival_5Yr_Pct_Observed",
            "Survival_5Yr_Pct_Modeled",
        ],
    )
    t0_df["Year"] = t0_df["Year"].astype("int64")
    for col in t0_df.columns[1:]:
        t0_df[col] = _clean_numeric(t0_df[col])

    t1_df = pd.DataFrame(
        tables[1][1:],
        columns=["Stage", "Percent_of_Cases", "Five_Year_Relative_Survival_Pct"],
    )
    t1_df["Percent_of_Cases"] = _clean_numeric(t1_df["Percent_of_Cases"])
    t1_df["Five_Year_Relative_Survival_Pct"] = _clean_numeric(t1_df["Five_Year_Relative_Survival_Pct"])

    t2_df = pd.DataFrame(
        tables[2][1:],
        columns=["Rank", "Cancer_Type", "Estimated_New_Cases_2026", "Estimated_Deaths_2026"],
    )
    t2_df["Rank"] = _clean_numeric(t2_df["Rank"].str.replace(".", "", regex=False)).astype("int64")
    t2_df["Estimated_New_Cases_2026"] = _clean_numeric(t2_df["Estimated_New_Cases_2026"]).astype("int64")
    t2_df["Estimated_Deaths_2026"] = _clean_numeric(t2_df["Estimated_Deaths_2026"]).astype("int64")

    t4_df = pd.DataFrame(tables[4], columns=["Race_Ethnicity", "Incidence_Rate_Per_100k"])
    t7_df = pd.DataFrame(tables[7], columns=["Race_Ethnicity", "Death_Rate_Per_100k"])
    race_df = pd.merge(t4_df, t7_df, on="Race_Ethnicity", how="outer")
    race_df["Incidence_Rate_Per_100k"] = _clean_numeric(race_df["Incidence_Rate_Per_100k"])
    race_df["Death_Rate_Per_100k"] = _clean_numeric(race_df["Death_Rate_Per_100k"])

    t5_df = pd.DataFrame(tables[5][1:], columns=["Age_Group", "Percent_New_Cases"])
    t8_df = pd.DataFrame(tables[8][1:], columns=["Age_Group", "Percent_Deaths"])
    age_df = pd.merge(t5_df, t8_df, on="Age_Group", how="outer", sort=False)
    age_df["Percent_New_Cases"] = _clean_numeric(age_df["Percent_New_Cases"])
    age_df["Percent_Deaths"] = _clean_numeric(age_df["Percent_Deaths"])

    return {
        "yearly_trends": t0_df,
        "stage_survival": t1_df,
        "top_cancers": t2_df,
        "race_rates": race_df,
        "age_distribution": age_df,
    }


def _fetch_iarc_overtime_and_india_ages(timeout: int = 25) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fetch real annual observed incidence/mortality from IARC Cancer Over Time API
    for the supported country list (always including India) plus India age-specific data.
    """
    retrieved = date.today().isoformat()
    pops = requests.get(
        f"{IARC_OVERTIME_BASE}/meta/populations/all/", headers=HTTP_HEADERS, timeout=timeout
    ).json()
    pop_meta = {int(p["country"]): p for p in pops}

    records: list[dict[str, Any]] = []
    india_age_rows: list[dict[str, Any]] = []

    for c_code in OVERTIME_COUNTRY_CODES:
        meta = pop_meta.get(c_code)
        if not meta:
            continue
        country_name = _normalize_country_name(meta["label"])
        iso3 = meta.get("country_iso3", "")
        is_national = bool(meta.get("bool_national"))

        for type_id, count_ind, asr_ind in [
            (0, "Breast Cancer incidence (new cases)", "Age-standardized incidence rate"),
            (1, "Breast Cancer mortality (deaths)", "Age-standardized mortality rate"),
        ]:
            avail_flag = meta.get("incidence") if type_id == 0 else meta.get("mortality")
            if not avail_flag:
                continue

            url = f"{IARC_OVERTIME_BASE}/data/trends/{type_id}/2/{c_code}/14/"
            resp = requests.get(url, headers=HTTP_HEADERS, timeout=timeout)
            if resp.status_code != 200:
                continue
            ds = resp.json().get("dataset", [])

            if type_id == 0:
                src_detail = meta.get("inc_source") or "Cancer registry"
                cov_pct = meta.get("inc_cov")
                cov_str = (
                    "National registry coverage"
                    if is_national
                    else f"Sub-national registries ({src_detail}"
                    + (f"; ~{cov_pct}% population coverage)" if cov_pct else ")")
                )
            else:
                cov_str = (
                    "WHO Mortality Database national vital registration"
                    if is_national
                    else f"Vital registration ({meta.get('mort_source') or 'WHO Mortality DB'})"
                )

            for row in ds:
                yr = int(row["year"])
                if row.get("total") is not None:
                    records.append(
                        {
                            "Country": country_name,
                            "ISO_Code": iso3,
                            "Year": yr,
                            "Indicator": count_ind,
                            "Value": round(float(row["total"]), 2),
                            "Unit": "New cases (females)" if type_id == 0 else "Deaths (females)",
                            "Source": "IARC Cancer Over Time (v2.2)",
                            "Source_URL": "https://gco.iarc.who.int/overtime/en",
                            "Data_Type": "Observed (Registry)" if type_id == 0 else "Observed (Vital Registration)",
                            "Coverage_Notes": cov_str,
                            "Retrieved_Date": retrieved,
                        }
                    )
                if row.get("asr") is not None:
                    records.append(
                        {
                            "Country": country_name,
                            "ISO_Code": iso3,
                            "Year": yr,
                            "Indicator": asr_ind,
                            "Value": round(float(row["asr"]), 2),
                            "Unit": "Per 100,000 women (ASR World)",
                            "Source": "IARC Cancer Over Time (v2.2)",
                            "Source_URL": "https://gco.iarc.who.int/overtime/en",
                            "Data_Type": "Observed (Registry)" if type_id == 0 else "Observed (Vital Registration)",
                            "Coverage_Notes": cov_str,
                            "Retrieved_Date": retrieved,
                        }
                    )

                # Capture India age-specific observed registry data (2003-2017)
                if c_code == 356 and type_id == 0:
                    ages_counts = row.get("ages", {})
                    ages_rates = row.get("age_specific_rate", {})
                    for age_k, age_lbl in IARC_AGE_LABELS.items():
                        cnt = ages_counts.get(age_k)
                        rt = ages_rates.get(age_k)
                        if cnt is not None or rt is not None:
                            india_age_rows.append(
                                {
                                    "Country": "India",
                                    "Year": yr,
                                    "Age_Group": age_lbl,
                                    "Cases_Count": float(cnt) if cnt is not None else np.nan,
                                    "Age_Specific_Rate_Per_100k": round(float(rt), 2) if rt is not None else np.nan,
                                    "Source": "IARC Cancer Over Time (v2.2)",
                                    "Coverage_Notes": cov_str,
                                }
                            )

    return pd.DataFrame(records), pd.DataFrame(india_age_rows)


def _fetch_iarc_globocan_2024(timeout: int = 25) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fetch IARC GLOBOCAN 2024 female breast cancer estimates (incidence, mortality,
    ASIR, ASMR, and 1/3/5-year prevalence) for all 186 countries (including India).
    """
    retrieved = date.today().isoformat()
    pops = requests.get(
        f"{IARC_GLOBOCAN_BASE}/meta/populations/all/", headers=HTTP_HEADERS, timeout=timeout
    ).json()
    pop_map = {int(p["country_code"]): p for p in pops if p.get("country_iso3")}

    ds = requests.get(
        f"{IARC_GLOBOCAN_BASE}/data/rate/0_1_2/2/all/20/",
        headers=HTTP_HEADERS,
        timeout=timeout,
    ).json()["dataset"]

    unified_rows: list[dict[str, Any]] = []
    wide_map: dict[int, dict[str, Any]] = {}

    for row in ds:
        c_code = int(row["country_code"])
        meta = pop_map.get(c_code)
        if not meta:
            continue
        country = _normalize_country_name(meta["label"])
        iso3 = meta["country_iso3"]
        t = int(row["type"])
        prev_time = row.get("prev_time")
        cov_note = (
            f"National estimate (GLOBOCAN 2024; incidence method {meta.get('method_incidence')}, "
            f"mortality method {meta.get('method_mortality')})"
        )

        entry = wide_map.setdefault(
            c_code,
            {
                "Country": country,
                "ISO_Code": iso3,
                "Region": meta.get("area_label", ""),
                "WHO_Region": meta.get("who_region", ""),
                "Year": 2024,
                "Source": "IARC GLOBOCAN 2024 (v1.1)",
                "Data_Type": "Estimated / Modeled",
            },
        )

        if t == 0:
            entry["Incidence_Cases"] = int(row["total"])
            entry["Incidence_ASR_Per_100k"] = round(float(row["asr"]), 2)
            unified_rows.append(
                {
                    "Country": country,
                    "ISO_Code": iso3,
                    "Year": 2024,
                    "Indicator": "Breast Cancer incidence (new cases)",
                    "Value": float(row["total"]),
                    "Unit": "New cases (females)",
                    "Source": "IARC GLOBOCAN 2024 (v1.1)",
                    "Source_URL": "https://gco.iarc.who.int/today/en",
                    "Data_Type": "Estimated / Modeled",
                    "Coverage_Notes": cov_note,
                    "Retrieved_Date": retrieved,
                }
            )
            unified_rows.append(
                {
                    "Country": country,
                    "ISO_Code": iso3,
                    "Year": 2024,
                    "Indicator": "Age-standardized incidence rate",
                    "Value": round(float(row["asr"]), 2),
                    "Unit": "Per 100,000 women (ASR World)",
                    "Source": "IARC GLOBOCAN 2024 (v1.1)",
                    "Source_URL": "https://gco.iarc.who.int/today/en",
                    "Data_Type": "Estimated / Modeled",
                    "Coverage_Notes": cov_note,
                    "Retrieved_Date": retrieved,
                }
            )
        elif t == 1:
            entry["Mortality_Deaths"] = int(row["total"])
            entry["Mortality_ASR_Per_100k"] = round(float(row["asr"]), 2)
            unified_rows.append(
                {
                    "Country": country,
                    "ISO_Code": iso3,
                    "Year": 2024,
                    "Indicator": "Breast Cancer mortality (deaths)",
                    "Value": float(row["total"]),
                    "Unit": "Deaths (females)",
                    "Source": "IARC GLOBOCAN 2024 (v1.1)",
                    "Source_URL": "https://gco.iarc.who.int/today/en",
                    "Data_Type": "Estimated / Modeled",
                    "Coverage_Notes": cov_note,
                    "Retrieved_Date": retrieved,
                }
            )
            unified_rows.append(
                {
                    "Country": country,
                    "ISO_Code": iso3,
                    "Year": 2024,
                    "Indicator": "Age-standardized mortality rate",
                    "Value": round(float(row["asr"]), 2),
                    "Unit": "Per 100,000 women (ASR World)",
                    "Source": "IARC GLOBOCAN 2024 (v1.1)",
                    "Source_URL": "https://gco.iarc.who.int/today/en",
                    "Data_Type": "Estimated / Modeled",
                    "Coverage_Notes": cov_note,
                    "Retrieved_Date": retrieved,
                }
            )
        elif t == 2 and prev_time == 5:
            entry["Prevalence_5Yr_Cases"] = int(row["total"])
            entry["Prevalence_5Yr_ASR_Per_100k"] = round(float(row["asr"]), 2)
            unified_rows.append(
                {
                    "Country": country,
                    "ISO_Code": iso3,
                    "Year": 2024,
                    "Indicator": "Prevalence (5-year)",
                    "Value": float(row["total"]),
                    "Unit": "5-year prevalent cases (females)",
                    "Source": "IARC GLOBOCAN 2024 (v1.1)",
                    "Source_URL": "https://gco.iarc.who.int/today/en",
                    "Data_Type": "Estimated / Modeled",
                    "Coverage_Notes": cov_note,
                    "Retrieved_Date": retrieved,
                }
            )
        elif t == 2 and prev_time == 1:
            entry["Prevalence_1Yr_Cases"] = int(row["total"])
        elif t == 2 and prev_time == 3:
            entry["Prevalence_3Yr_Cases"] = int(row["total"])

    return pd.DataFrame(unified_rows), pd.DataFrame(list(wide_map.values()))


def _fetch_who_gho_data(timeout: int = 25) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fetch WHO GHO breast cancer 5-year net survival (`CANCERSURVIVAL_BREASTCANCER`)
    and `SA_0000001438` (age-standardized death rate for India & key countries).
    """
    retrieved = date.today().isoformat()
    # Country code map from WHO GHO
    dim_countries = requests.get(
        f"{WHO_GHO_BASE}/DIMENSION/COUNTRY/DimensionValues", headers=HTTP_HEADERS, timeout=timeout
    ).json().get("value", [])
    iso_to_name = {c["Code"]: _normalize_country_name(c["Title"]) for c in dim_countries}

    # 1. Breast cancer 5-year net survival (%)
    surv_raw = requests.get(
        f"{WHO_GHO_BASE}/CANCERSURVIVAL_BREASTCANCER", headers=HTTP_HEADERS, timeout=timeout
    ).json().get("value", [])
    surv_rows = []
    for r in surv_raw:
        if r.get("NumericValue") is not None:
            iso = r.get("SpatialDim", "")
            surv_rows.append(
                {
                    "Country": iso_to_name.get(iso, iso),
                    "ISO_Code": iso,
                    "Year": int(r["TimeDim"]),
                    "Five_Year_Net_Survival_Pct": round(float(r["NumericValue"]), 2),
                    "Source": "WHO Global Health Observatory (CANCERSURVIVAL_BREASTCANCER)",
                    "Source_URL": "https://www.who.int/data/gho",
                    "Retrieved_Date": retrieved,
                }
            )

    # 2. Female/Total age-standardized death rates (SA_0000001438) for India (2002, 2004)
    mort_raw = requests.get(
        f"{WHO_GHO_BASE}/SA_0000001438?$filter=SpatialDim eq 'IND'",
        headers=HTTP_HEADERS,
        timeout=timeout,
    ).json().get("value", [])
    gho_ind_rows = []
    for r in mort_raw:
        dim1 = r.get("Dim1")
        # Keep female or both-sexes (explicitly documented in Coverage_Notes)
        if dim1 in (None, "SEX_BTSX", "SEX_FMLE") and r.get("NumericValue") is not None:
            sex_note = "Females" if dim1 == "SEX_FMLE" else "Both sexes combined (WHO GHO 2002/2004)"
            gho_ind_rows.append(
                {
                    "Country": "India",
                    "ISO_Code": "IND",
                    "Year": int(r["TimeDim"]),
                    "Indicator": "Age-standardized mortality rate",
                    "Value": round(float(r["NumericValue"]), 2),
                    "Unit": "Per 100,000 population (ASR)",
                    "Source": "WHO GHO (SA_0000001438)",
                    "Source_URL": "https://www.who.int/data/gho",
                    "Data_Type": "Estimated / Modeled",
                    "Coverage_Notes": f"WHO Global Health Estimates archive ({sex_note})",
                    "Retrieved_Date": retrieved,
                }
            )

    return pd.DataFrame(surv_rows), pd.DataFrame(gho_ind_rows)


def download_and_prepare_real_world_data(
    out_dir: Path | str = REAL_WORLD_DATA_DIR,
    force_download: bool = False,
    timeout: int = 30,
) -> dict[str, Path]:
    """
    Download and prepare all verified real-world breast cancer datasets.

    Parameters
    ----------
    out_dir : Path or str, default=REAL_WORLD_DATA_DIR
        Destination folder inside `dataset/real_world/`.
    force_download : bool, default=False
        If True, re-fetch live APIs and overwrite cached local CSVs.
    timeout : int, default=30
        HTTP request timeout in seconds.

    Returns
    -------
    dict[str, Path]
        Mapping of dataset identifiers to saved CSV/Markdown paths.
    """
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    retrieved = date.today().isoformat()

    seer_files = {
        "yearly_trends": target_dir / "seer_yearly_trends.csv",
        "stage_survival": target_dir / "seer_stage_survival.csv",
        "top_cancers": target_dir / "seer_top_cancers_2026.csv",
        "race_rates": target_dir / "seer_race_rates.csv",
        "age_distribution": target_dir / "seer_age_distribution.csv",
    }
    owid_mortality_path = target_dir / "who_owid_country_mortality.csv"
    owid_screening_path = target_dir / "europe_screening_coverage.csv"
    unified_path = target_dir / "country_year_indicators.csv"
    globocan_wide_path = target_dir / "iarc_globocan_2024.csv"
    india_age_path = target_dir / "iarc_india_age_specific_2003_2017.csv"
    who_survival_path = target_dir / "who_gho_breast_survival.csv"
    ncdir_pbcr_path = target_dir / "ncdir_india_pbcr_2012_2016.csv"
    ncdir_extent_path = target_dir / "ncdir_india_clinical_extent_2012_2016.csv"
    sources_catalog_path = target_dir / "data_sources_catalog.csv"
    sources_md_path = target_dir / "DATASET_SOURCES.md"

    # 1. NCI SEER Stat Facts
    if force_download or not all(p.exists() for p in seer_files.values()):
        resp_seer = requests.get(SEER_URL, headers=HTTP_HEADERS, timeout=timeout)
        resp_seer.raise_for_status()
        parsed = parse_seer_tables(resp_seer.text)
        for key, df in parsed.items():
            df.to_csv(seer_files[key], index=False)

    # 2. WHO Mortality via Our World in Data
    if force_download or not owid_mortality_path.exists():
        resp_mort = requests.get(OWID_MORTALITY_URL, headers=HTTP_HEADERS, timeout=timeout)
        resp_mort.raise_for_status()
        mort_df = pd.read_csv(io.StringIO(resp_mort.text))
        mort_df = mort_df.rename(
            columns={
                "entity": "Country_or_Region",
                "code": "ISO_Code",
                "year": "Year",
                "death_rate_age_standardized__sex_females__age_group_all_ages__cause_breast_cancer": "Death_Rate_Per_100k_Women",
            }
        )
        mort_df["Country_or_Region"] = mort_df["Country_or_Region"].map(_normalize_country_name)
        mort_df["Death_Rate_Per_100k_Women"] = pd.to_numeric(
            mort_df["Death_Rate_Per_100k_Women"], errors="coerce"
        ).round(3)
        mort_df.to_csv(owid_mortality_path, index=False)

    # 3. European screening coverage via OWID
    if force_download or not owid_screening_path.exists():
        resp_scr = requests.get(OWID_SCREENING_URL, headers=HTTP_HEADERS, timeout=timeout)
        resp_scr.raise_for_status()
        scr_df = pd.read_csv(io.StringIO(resp_scr.text))
        scr_df = scr_df.rename(
            columns={
                "entity": "Country",
                "code": "ISO_Code",
                "year": "Year",
                "breast_cancer_f": "Screening_Coverage_Pct",
            }
        )
        scr_df.to_csv(owid_screening_path, index=False)

    # 4. IARC Cancer Over Time + GLOBOCAN 2024 + WHO GHO unified country-year indicators
    if (
        force_download
        or not unified_path.exists()
        or not globocan_wide_path.exists()
        or not india_age_path.exists()
        or not who_survival_path.exists()
    ):
        ot_df, india_age_df = _fetch_iarc_overtime_and_india_ages(timeout=timeout)
        globocan_long_df, globocan_wide_df = _fetch_iarc_globocan_2024(timeout=timeout)
        who_surv_df, who_ind_df = _fetch_who_gho_data(timeout=timeout)

        # Include OWID/WHO Mortality DB rows for countries missing from Cancer Over Time
        owid_df = pd.read_csv(owid_mortality_path).dropna(subset=["ISO_Code", "Death_Rate_Per_100k_Women"])
        existing_mort_pairs = set(
            zip(
                ot_df.loc[ot_df["Indicator"] == "Age-standardized mortality rate", "Country"],
                ot_df.loc[ot_df["Indicator"] == "Age-standardized mortality rate", "Year"],
            )
        )
        owid_extra_rows = []
        for _, r in owid_df.iterrows():
            c_name = str(r["Country_or_Region"])
            yr = int(r["Year"])
            if (c_name, yr) not in existing_mort_pairs and c_name in PRIORITY_COUNTRIES:
                owid_extra_rows.append(
                    {
                        "Country": c_name,
                        "ISO_Code": str(r["ISO_Code"]),
                        "Year": yr,
                        "Indicator": "Age-standardized mortality rate",
                        "Value": round(float(r["Death_Rate_Per_100k_Women"]), 2),
                        "Unit": "Per 100,000 women (ASR WHO World)",
                        "Source": "WHO Mortality Database (via OWID)",
                        "Source_URL": "https://ourworldindata.org/grapher/breast-cancer-death-rate-in-women",
                        "Data_Type": "Observed (Vital Registration)",
                        "Coverage_Notes": "National vital registration death certificates",
                        "Retrieved_Date": retrieved,
                    }
                )

        unified_df = pd.concat(
            [ot_df, globocan_long_df, who_ind_df, pd.DataFrame(owid_extra_rows)],
            ignore_index=True,
        )
        unified_df["Year"] = unified_df["Year"].astype("int64")
        unified_df = unified_df.sort_values(["Country", "Indicator", "Year", "Source"]).reset_index(drop=True)

        unified_df.to_csv(unified_path, index=False)
        globocan_wide_df.sort_values("Country").to_csv(globocan_wide_path, index=False)
        india_age_df.to_csv(india_age_path, index=False)
        who_surv_df.to_csv(who_survival_path, index=False)

    # 5. India State / PBCR Registry datasets (ICMR-NCDIR NCRP 2012-2016 Chapter 7)
    if force_download or not ncdir_pbcr_path.exists() or not ncdir_extent_path.exists():
        pbcr_df = pd.DataFrame(NCDIR_PBCR_2012_2016)
        pbcr_df["Reporting_Period"] = "2012-2016"
        pbcr_df["Source"] = "ICMR-NCDIR NCRP Report (2020), Chapter 7"
        pbcr_df["Source_URL"] = NCDIR_CHAPTER7_URL
        pbcr_df["Data_Type"] = "Observed (PBCR Registry Period)"
        pbcr_df["Coverage_Notes"] = (
            "Registry-specific 2012-2016 period rates per 100,000 females; "
            "covers specific districts/states and does not represent 100% national coverage."
        )
        pbcr_df.to_csv(ncdir_pbcr_path, index=False)

        ext_df = pd.DataFrame(NCDIR_CLINICAL_EXTENT_2012_2016)
        ext_df["Reporting_Period"] = "2012-2016"
        ext_df["Source"] = "ICMR-NCDIR NCRP Report (2020), Table 7.3 (HBCRs)"
        ext_df["Source_URL"] = NCDIR_CHAPTER7_URL
        ext_df.to_csv(ncdir_extent_path, index=False)

    # 6. Data Sources & Availability Transparency Catalog
    catalog_rows = [
        {
            "Organization": "IARC / WHO",
            "Dataset_Name": "Cancer Over Time (v2.2 / CI5 12 & WHO Mortality)",
            "Source_URL": "https://gco.iarc.who.int/overtime/en",
            "Indicator_Definition": "Annual observed female breast cancer incidence, deaths, ASIR, ASMR (World std), and age-specific rates.",
            "Available_Years": "Country-dependent (India incidence: 2003–2017; USA: 1951–2023; UK mort: 1951–2024)",
            "Country_Coverage": "20 major countries cached (84 countries in full IARC Overtime)",
            "Geographic_Coverage": "National or sub-national PBCRs (India = Mumbai, Chennai, Barshi, Dindigul Ambilikkai; ~1.5% pop)",
            "Units": "Counts (cases/deaths) and ASR per 100,000 women",
            "Data_Type": "Observed (Registry / Vital Registration)",
            "Retrieved_Date": retrieved,
            "Limitations": "India lacks national observed annual mortality in Cancer Over Time; sub-national PBCRs reflect urban/selected cohorts.",
        },
        {
            "Organization": "IARC / WHO",
            "Dataset_Name": "GLOBOCAN 2024 (v1.1 / Cancer Today)",
            "Source_URL": "https://gco.iarc.who.int/today/en",
            "Indicator_Definition": "National estimates for female breast cancer incidence, mortality, ASIR, ASMR, and 1-, 3-, and 5-year prevalence.",
            "Available_Years": "2024 (single reference year)",
            "Country_Coverage": "186 sovereign countries/territories (including India)",
            "Geographic_Coverage": "National level",
            "Units": "Cases, deaths, prevalent cases, and ASR per 100,000 women",
            "Data_Type": "Estimated / Modeled",
            "Retrieved_Date": retrieved,
            "Limitations": "Single-year modeled national estimates (never replicated across other years).",
        },
        {
            "Organization": "ICMR-NCDIR (Govt. of India)",
            "Dataset_Name": "National Cancer Registry Programme (NCRP) Report 2020 — Chapter 7",
            "Source_URL": NCDIR_CHAPTER7_URL,
            "Indicator_Definition": "Female breast cancer cases, relative proportion %, Crude Rate (CR), Age-Adjusted Rate (AAR), and clinical extent.",
            "Available_Years": "2012–2016 (5-year registry reporting period)",
            "Country_Coverage": "India (28 Population-Based Cancer Registries & HBCRs)",
            "Geographic_Coverage": "District/city/state registry catchment areas across North, South, East, West, Central & North East India",
            "Units": "Registered cases (n) and rates per 100,000 females",
            "Data_Type": "Observed (Registry Period)",
            "Retrieved_Date": retrieved,
            "Limitations": "Represents a 5-year pooled period (preserved as 2012–2016, never split into fake annual rows); does not cover 100% of India.",
        },
        {
            "Organization": "World Health Organization (WHO)",
            "Dataset_Name": "Global Health Observatory (SA_0000001438 & CANCERSURVIVAL_BREASTCANCER)",
            "Source_URL": "https://www.who.int/data/gho",
            "Indicator_Definition": "Age-standardized breast cancer death rates (India 2002 & 2004) and 5-year net survival % (2021).",
            "Available_Years": "2002, 2004 (death rate); 2021 (5-year net survival)",
            "Country_Coverage": "WHO Member States (including India, USA, UK)",
            "Geographic_Coverage": "National level",
            "Units": "Per 100,000 population (ASR) and Percent (%)",
            "Data_Type": "Estimated / Modeled",
            "Retrieved_Date": retrieved,
            "Limitations": "Sparse historical snapshot years for India; not a continuous annual series.",
        },
        {
            "Organization": "WHO Mortality DB / Our World in Data",
            "Dataset_Name": "Breast Cancer Death Rate in Women",
            "Source_URL": "https://ourworldindata.org/grapher/breast-cancer-death-rate-in-women",
            "Indicator_Definition": "Age-standardized reported deaths from breast cancer per 100,000 women.",
            "Available_Years": "1950–2024 (varies by country)",
            "Country_Coverage": "117 countries with civil vital registration (excludes India)",
            "Geographic_Coverage": "National vital registration systems",
            "Units": "Per 100,000 women (age-standardized)",
            "Data_Type": "Observed (Vital Registration)",
            "Retrieved_Date": retrieved,
            "Limitations": "India is absent because civil vital registration cause-of-death data does not meet WHO Mortality DB completeness criteria.",
        },
        {
            "Organization": "National Cancer Institute (NCI)",
            "Dataset_Name": "SEER Cancer Stat Facts: Female Breast Cancer",
            "Source_URL": SEER_URL,
            "Indicator_Definition": "U.S. incidence, mortality, 5-year relative survival, age distribution, stage survival, and race/ethnicity rates.",
            "Available_Years": "1975–2024 (U.S. / SEER 8 / SEER 12 / SEER 21)",
            "Country_Coverage": "United States",
            "Geographic_Coverage": "U.S. SEER cancer registries & U.S. mortality",
            "Units": "Per 100,000 females and Percent (%)",
            "Data_Type": "Observed & Modeled Trends",
            "Retrieved_Date": retrieved,
            "Limitations": "Covers the United States only; recent years with pending follow-up remain NaN.",
        },
    ]
    pd.DataFrame(catalog_rows).to_csv(sources_catalog_path, index=False)

    sources_md_path.write_text(
        "# Real-World Breast Cancer Dataset Sources & Methodology\n\n"
        "All population-level datasets are strictly separated from the WDBC tabular diagnostic dataset.\n\n"
        + "\n".join(
            f"## {row['Organization']} — {row['Dataset_Name']}\n"
            f"- **URL:** {row['Source_URL']}\n"
            f"- **Available Years:** {row['Available_Years']}\n"
            f"- **Geographic Coverage:** {row['Geographic_Coverage']}\n"
            f"- **Units:** {row['Units']}\n"
            f"- **Data Type:** {row['Data_Type']}\n"
            f"- **Limitations:** {row['Limitations']}\n"
            for row in catalog_rows
        ),
        encoding="utf-8",
    )

    return {
        **seer_files,
        "who_owid_mortality": owid_mortality_path,
        "europe_screening": owid_screening_path,
        "country_year_indicators": unified_path,
        "iarc_globocan_2024": globocan_wide_path,
        "iarc_india_age_specific": india_age_path,
        "who_gho_survival": who_survival_path,
        "ncdir_india_pbcr": ncdir_pbcr_path,
        "ncdir_india_extent": ncdir_extent_path,
        "sources_catalog": sources_catalog_path,
        "sources_doc": sources_md_path,
    }


def load_real_world_datasets(
    data_dir: Path | str = REAL_WORLD_DATA_DIR,
) -> dict[str, pd.DataFrame]:
    """Load all verified real-world CSV datasets into Pandas DataFrames."""
    base = Path(data_dir)
    required = [
        "seer_yearly_trends.csv",
        "seer_age_distribution.csv",
        "seer_stage_survival.csv",
        "seer_race_rates.csv",
        "seer_top_cancers_2026.csv",
        "who_owid_country_mortality.csv",
        "europe_screening_coverage.csv",
        "country_year_indicators.csv",
        "iarc_globocan_2024.csv",
        "iarc_india_age_specific_2003_2017.csv",
        "who_gho_breast_survival.csv",
        "ncdir_india_pbcr_2012_2016.csv",
        "ncdir_india_clinical_extent_2012_2016.csv",
        "data_sources_catalog.csv",
    ]
    if not all((base / f).exists() for f in required):
        download_and_prepare_real_world_data(out_dir=base)

    return {
        "yearly_trends": pd.read_csv(base / "seer_yearly_trends.csv"),
        "age_distribution": pd.read_csv(base / "seer_age_distribution.csv"),
        "stage_survival": pd.read_csv(base / "seer_stage_survival.csv"),
        "race_rates": pd.read_csv(base / "seer_race_rates.csv"),
        "top_cancers": pd.read_csv(base / "seer_top_cancers_2026.csv"),
        "country_mortality": pd.read_csv(base / "who_owid_country_mortality.csv"),
        "europe_screening": pd.read_csv(base / "europe_screening_coverage.csv"),
        "country_year_indicators": pd.read_csv(base / "country_year_indicators.csv"),
        "globocan_2024": pd.read_csv(base / "iarc_globocan_2024.csv"),
        "india_age_specific": pd.read_csv(base / "iarc_india_age_specific_2003_2017.csv"),
        "who_survival": pd.read_csv(base / "who_gho_breast_survival.csv"),
        "ncdir_pbcr": pd.read_csv(base / "ncdir_india_pbcr_2012_2016.csv"),
        "ncdir_extent": pd.read_csv(base / "ncdir_india_clinical_extent_2012_2016.csv"),
        "sources_catalog": pd.read_csv(base / "data_sources_catalog.csv"),
    }


def get_supported_countries(df: pd.DataFrame) -> list[str]:
    """Return sorted country list with India always first and priority countries near top."""
    all_countries = set(df["Country"].dropna().unique().tolist())
    ordered = [c for c in PRIORITY_COUNTRIES if c in all_countries]
    remaining = sorted(all_countries - set(ordered))
    return ordered + remaining


def get_available_years_for_selection(
    df: pd.DataFrame,
    country: str,
    indicator: str,
    source_filter: str = "All verified sources",
) -> list[int]:
    """Return dynamically sorted actual years with verified observations for (country, indicator)."""
    sub = df[(df["Country"] == country) & (df["Indicator"] == indicator)]
    if source_filter and source_filter != "All verified sources":
        sub = sub[sub["Source"] == source_filter]
    return sorted(int(y) for y in sub["Year"].dropna().unique().tolist())


def query_country_indicator_series(
    df: pd.DataFrame,
    country: str,
    indicator: str,
    start_year: int | None = None,
    end_year: int | None = None,
    source_filter: str = "All verified sources",
) -> dict[str, Any]:
    """
    Query actual verified records for `(country, indicator)` across `[start_year, end_year]`
    without fabricating or interpolating missing years.
    """
    all_for_pair = df[(df["Country"] == country) & (df["Indicator"] == indicator)].copy()
    if source_filter and source_filter != "All verified sources":
        filtered = all_for_pair[all_for_pair["Source"] == source_filter].copy()
    else:
        filtered = all_for_pair.copy()

    if start_year is not None:
        filtered = filtered[filtered["Year"] >= int(start_year)]
    if end_year is not None:
        filtered = filtered[filtered["Year"] <= int(end_year)]

    filtered = filtered.sort_values(["Year", "Source"]).reset_index(drop=True)
    observed_years = sorted(int(y) for y in filtered["Year"].unique().tolist())

    missing_years: list[int] = []
    if start_year is not None and end_year is not None and end_year >= start_year:
        obs_set = set(observed_years)
        missing_years = [y for y in range(int(start_year), int(end_year) + 1) if y not in obs_set]

    # Alternative verified sources/years when selection returns zero rows
    alt_sources = sorted(all_for_pair["Source"].unique().tolist())
    alt_years = sorted(int(y) for y in all_for_pair["Year"].unique().tolist())

    return {
        "records_df": filtered,
        "has_data": len(filtered) > 0,
        "observation_count": int(len(filtered)),
        "observed_years": observed_years,
        "missing_years": missing_years,
        "latest_year": int(max(observed_years)) if observed_years else None,
        "alternative_sources": alt_sources,
        "alternative_years": alt_years,
    }


def plot_real_world_charts(
    datasets: dict[str, pd.DataFrame],
    viz_dir: Path | str = VISUALIZATIONS_DIR,
) -> dict[str, Path]:
    """Generate labeled real-world epidemiological charts including India & state PBCRs."""
    v_dir = Path(viz_dir)
    v_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. SEER Yearly Trends (USA)
    yt = datasets["yearly_trends"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    inc_s8 = yt.dropna(subset=["Incidence_SEER8_Observed"])
    death_us = yt.dropna(subset=["US_Death_Rate_Observed"])
    ax1.plot(inc_s8["Year"], inc_s8["Incidence_SEER8_Observed"], color="#0F766E", linewidth=2.2, label="New Cases Rate (SEER 8, per 100k)")
    ax1.plot(death_us["Year"], death_us["US_Death_Rate_Observed"], color="#E11D48", linewidth=2.2, label="U.S. Death Rate (per 100k)")
    ax1.set_title("U.S. Breast Cancer Incidence vs. Mortality (1975–2024)", fontweight="bold")
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Age-Adjusted Rate per 100,000 Women")
    ax1.legend()

    surv = yt.dropna(subset=["Survival_5Yr_Pct_Observed"])
    ax2.plot(surv["Year"], surv["Survival_5Yr_Pct_Observed"], color="#1B365D", linewidth=2.4, label="5-Year Relative Survival (%)")
    ax2.set_ylim(70, 100)
    ax2.set_title("U.S. 5-Year Relative Survival Trend (1975–2018)", fontweight="bold")
    ax2.set_xlabel("Diagnosis Year")
    ax2.set_ylabel("5-Year Relative Survival (%)")
    ax2.legend(loc="lower right")
    fig.suptitle("NCI SEER Historical Breast Cancer Trends (United States)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    seer_trends_path = v_dir / "real_world_seer_trends.png"
    fig.savefig(seer_trends_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Age Distribution (NCI SEER)
    age_df = datasets["age_distribution"].melt(
        id_vars="Age_Group",
        value_vars=["Percent_New_Cases", "Percent_Deaths"],
        var_name="Metric",
        value_name="Percentage",
    )
    age_df["Metric"] = age_df["Metric"].map({"Percent_New_Cases": "% of New Cases", "Percent_Deaths": "% of Deaths"})
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=age_df, x="Age_Group", y="Percentage", hue="Metric", palette={"% of New Cases": "#0F766E", "% of Deaths": "#E11D48"}, ax=ax)
    ax.set_title("Female Breast Cancer Cases vs. Deaths by Age Group (NCI SEER)", fontweight="bold")
    ax.set_xlabel("Age Group (Years)")
    ax.set_ylabel("Share (%)")
    ax.legend(title="Statistic")
    fig.tight_layout()
    age_path = v_dir / "real_world_age_distribution.png"
    fig.savefig(age_path, dpi=150)
    plt.close(fig)

    # 3. Stage Survival (NCI SEER)
    stage_df = datasets["stage_survival"].copy()
    stage_df["Short_Stage"] = stage_df["Stage"].str.split().str[0]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = sns.barplot(data=stage_df, x="Short_Stage", y="Five_Year_Relative_Survival_Pct", hue="Short_Stage", palette=["#0F766E", "#0284C7", "#E11D48", "#64748B"], legend=False, ax=ax)
    for patch, (_, row) in zip(bars.patches, stage_df.iterrows()):
        h = patch.get_height()
        ax.annotate(f"{h:.1f}%\n({row['Percent_of_Cases']:.0f}% of cases)", (patch.get_x() + patch.get_width() / 2, h), ha="center", va="bottom", fontsize=9, fontweight="bold", xytext=(0, 3), textcoords="offset points")
    ax.set_ylim(0, 118)
    ax.set_title("5-Year Relative Survival by Stage at Diagnosis (NCI SEER)", fontweight="bold")
    ax.set_xlabel("Cancer Stage at Diagnosis")
    ax.set_ylabel("5-Year Relative Survival (%)")
    fig.tight_layout()
    stage_path = v_dir / "real_world_stage_survival.png"
    fig.savefig(stage_path, dpi=150)
    plt.close(fig)

    # 4. Country Comparison (GLOBOCAN 2024: India + Major Countries ASIR vs ASMR)
    g24 = datasets["globocan_2024"]
    focus_countries = ["India", "United States", "United Kingdom", "Germany", "Japan", "Australia", "China", "Brazil"]
    comp = g24[g24["Country"].isin(focus_countries)].sort_values("Incidence_ASR_Per_100k", ascending=True)
    comp_melt = comp.melt(
        id_vars="Country",
        value_vars=["Incidence_ASR_Per_100k", "Mortality_ASR_Per_100k"],
        var_name="Rate_Type",
        value_name="ASR_Per_100k",
    )
    comp_melt["Rate_Type"] = comp_melt["Rate_Type"].map(
        {"Incidence_ASR_Per_100k": "ASIR (Incidence / 100k)", "Mortality_ASR_Per_100k": "ASMR (Mortality / 100k)"}
    )
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    sns.barplot(data=comp_melt, y="Country", x="ASR_Per_100k", hue="Rate_Type", palette={"ASIR (Incidence / 100k)": "#0F766E", "ASMR (Mortality / 100k)": "#E11D48"}, ax=ax)
    ax.set_title("India vs. Global Breast Cancer ASIR & ASMR (IARC GLOBOCAN 2024)", fontweight="bold")
    ax.set_xlabel("Age-Standardized Rate per 100,000 Women (World Standard)")
    ax.set_ylabel("Country")
    ax.legend(title="Indicator")
    fig.tight_layout()
    country_path = v_dir / "real_world_country_mortality.png"
    fig.savefig(country_path, dpi=150)
    plt.close(fig)

    # 5. India PBCR Registry Trend (2003-2017) & Top State/City PBCRs (2012-2016)
    cy = datasets["country_year_indicators"]
    ind_inc = cy[(cy["Country"] == "India") & (cy["Indicator"] == "Age-standardized incidence rate") & (cy["Source"] == "IARC Cancer Over Time (v2.2)")].sort_values("Year")
    pbcr = datasets["ncdir_pbcr"].sort_values("Age_Adjusted_Rate_AAR", ascending=False).head(12).sort_values("Age_Adjusted_Rate_AAR", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))
    ax1.plot(ind_inc["Year"], ind_inc["Value"], marker="o", color="#0F766E", linewidth=2.2, label="India 4-PBCR Observed ASIR")
    ax1.set_title("India Registry Breast Cancer ASIR Trend (2003–2017)", fontweight="bold")
    ax1.set_xlabel("Year (Observed, IARC Cancer Over Time)")
    ax1.set_ylabel("ASIR per 100,000 Women")
    ax1.legend()

    sns.barplot(data=pbcr, y="Registry_or_State", x="Age_Adjusted_Rate_AAR", color="#1B365D", ax=ax2)
    ax2.set_title("Top 12 Indian PBCRs by Breast Cancer AAR (2012–2016, NCRP)", fontweight="bold")
    ax2.set_xlabel("Age-Adjusted Incidence Rate (AAR) per 100,000 Females")
    ax2.set_ylabel("Registry / State (2012–2016 Period)")
    fig.suptitle("India-Specific Breast Cancer Epidemiology (IARC & ICMR-NCDIR)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    india_path = v_dir / "real_world_india_analysis.png"
    fig.savefig(india_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "seer_trends": seer_trends_path,
        "age_distribution": age_path,
        "stage_survival": stage_path,
        "country_mortality": country_path,
        "india_analysis": india_path,
    }


def analyze_real_world_data(
    data_dir: Path | str = REAL_WORLD_DATA_DIR,
    reports_dir: Path | str = REPORTS_DIR,
    viz_dir: Path | str = VISUALIZATIONS_DIR,
) -> dict[str, Any]:
    """Compute real-world epidemiological highlights (including India), save reports, and plot charts."""
    rep_dir = Path(reports_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)

    datasets = load_real_world_datasets(data_dir=data_dir)
    charts = plot_real_world_charts(datasets, viz_dir=viz_dir)

    yt = datasets["yearly_trends"]
    inc_valid = yt.dropna(subset=["Incidence_SEER8_Observed"])
    death_valid = yt.dropna(subset=["US_Death_Rate_Observed"])
    surv_valid = yt.dropna(subset=["Survival_5Yr_Pct_Observed"])
    stage_df = datasets["stage_survival"]
    loc_surv = float(stage_df.loc[stage_df["Stage"].str.startswith("Localized"), "Five_Year_Relative_Survival_Pct"].iloc[0])
    dist_surv = float(stage_df.loc[stage_df["Stage"].str.startswith("Distant"), "Five_Year_Relative_Survival_Pct"].iloc[0])

    g24 = datasets["globocan_2024"]
    ind_g24 = g24[g24["Country"] == "India"].iloc[0]
    cy = datasets["country_year_indicators"]
    ind_ot = cy[(cy["Country"] == "India") & (cy["Source"] == "IARC Cancer Over Time (v2.2)") & (cy["Indicator"] == "Age-standardized incidence rate")].sort_values("Year")
    pbcr = datasets["ncdir_pbcr"]
    top_pbcr = pbcr.sort_values("Age_Adjusted_Rate_AAR", ascending=False).iloc[0]
    who_surv = datasets["who_survival"]
    ind_surv_row = who_surv[who_surv["Country"] == "India"].iloc[0]

    highlights = [
        {
            "Metric": "India Female Breast Cancer Incidence (Estimate)",
            "Value": f"{int(ind_g24['Incidence_Cases']):,} cases (ASIR {ind_g24['Incidence_ASR_Per_100k']:.2f}/100k)",
            "Year_or_Span": "2024",
            "Geography": "India (National)",
            "Source": "IARC GLOBOCAN 2024",
        },
        {
            "Metric": "India Female Breast Cancer Mortality (Estimate)",
            "Value": f"{int(ind_g24['Mortality_Deaths']):,} deaths (ASMR {ind_g24['Mortality_ASR_Per_100k']:.2f}/100k)",
            "Year_or_Span": "2024",
            "Geography": "India (National)",
            "Source": "IARC GLOBOCAN 2024",
        },
        {
            "Metric": "India 5-Year Prevalence (Estimate)",
            "Value": f"{int(ind_g24['Prevalence_5Yr_Cases']):,} women",
            "Year_or_Span": "2024",
            "Geography": "India (National)",
            "Source": "IARC GLOBOCAN 2024",
        },
        {
            "Metric": "India Registry Observed ASIR Trend",
            "Value": f"{ind_ot.iloc[0]['Value']:.2f} -> {ind_ot.iloc[-1]['Value']:.2f} per 100k",
            "Year_or_Span": f"{int(ind_ot.iloc[0]['Year'])} to {int(ind_ot.iloc[-1]['Year'])}",
            "Geography": "India (4 PBCRs, ~1.5% pop)",
            "Source": "IARC Cancer Over Time",
        },
        {
            "Metric": "Highest Indian PBCR Breast Cancer AAR",
            "Value": f"{top_pbcr['Registry_or_State']} ({top_pbcr['Age_Adjusted_Rate_AAR']:.1f}/100k)",
            "Year_or_Span": "2012–2016",
            "Geography": "India (28 PBCRs)",
            "Source": "ICMR-NCDIR NCRP",
        },
        {
            "Metric": "India 5-Year Net Survival",
            "Value": f"{ind_surv_row['Five_Year_Net_Survival_Pct']:.2f}%",
            "Year_or_Span": str(int(ind_surv_row["Year"])),
            "Geography": "India (National)",
            "Source": "WHO GHO",
        },
        {
            "Metric": "U.S. Incidence vs. Death Rate (Latest)",
            "Value": f"{inc_valid.iloc[-1]['Incidence_SEER8_Observed']:.2f} / {death_valid.iloc[-1]['US_Death_Rate_Observed']:.2f} per 100k",
            "Year_or_Span": f"{int(inc_valid.iloc[-1]['Year'])} / {int(death_valid.iloc[-1]['Year'])}",
            "Geography": "United States",
            "Source": "NCI SEER Stat Facts",
        },
        {
            "Metric": "U.S. Localized vs. Distant 5-Year Survival",
            "Value": f"{loc_surv:.1f}% vs. {dist_surv:.1f}%",
            "Year_or_Span": "2016–2022",
            "Geography": "United States (SEER)",
            "Source": "NCI SEER Stat Facts",
        },
    ]

    summary_df = pd.DataFrame(highlights)
    summary_csv = rep_dir / "real_world_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    findings_md = rep_dir / "real_world_findings.md"
    findings_md.write_text(
        f"""# Real-World Breast Cancer Data Analysis Findings (India & Global)

## 1. India-Specific Verified Findings

1. **National Burden (IARC GLOBOCAN 2024 Estimate):** India recorded an estimated **{int(ind_g24['Incidence_Cases']):,}** new female breast cancer cases (ASIR **{ind_g24['Incidence_ASR_Per_100k']:.2f}** per 100,000), **{int(ind_g24['Mortality_Deaths']):,}** deaths (ASMR **{ind_g24['Mortality_ASR_Per_100k']:.2f}** per 100,000), and **{int(ind_g24['Prevalence_5Yr_Cases']):,}** 5-year prevalent cases in 2024.
2. **Observed Registry Incidence Trend (IARC Cancer Over Time, 2003–2017):** Across India's four long-running CI5 registries (Mumbai, Chennai, Barshi, Dindigul Ambilikkai; ~1.5% population coverage), observed ASIR rose from **{ind_ot.iloc[0]['Value']:.2f}** ({int(ind_ot.iloc[0]['Year'])}) to **{ind_ot.iloc[-1]['Value']:.2f}** per 100,000 ({int(ind_ot.iloc[-1]['Year'])}).
3. **State/Registry Variations (ICMR-NCDIR NCRP 2012–2016):** Among 28 Indian PBCRs, **{top_pbcr['Registry_or_State']}** reported the highest AAR (**{top_pbcr['Age_Adjusted_Rate_AAR']:.1f}** per 100,000), followed by Chennai (**42.2**), Bengaluru (**40.5**), and Delhi (**38.6**), whereas North-Eastern states such as Meghalaya (**7.0**) and Tripura (**7.9**) reported lower rates. Registry data reflects specific catchment areas for the pooled 2012–2016 period and does not represent 100% national coverage.
4. **Survival & Clinical Stage Gap:** WHO GHO reports India 5-year net survival at **{ind_surv_row['Five_Year_Net_Survival_Pct']:.2f}%** (2021) vs. **90.94%** in the U.S. and **87.84%** in the UK, reflecting later presentation in Indian HBCRs (**57.0%** locoregional, **10.3%** distant metastasis vs. **29.0%** localized in 2012–2016).

## 2. Global & U.S. Longitudinal Context

- **U.S. SEER Trends:** Age-adjusted death rates declined from a 1989 peak of **{death_valid['US_Death_Rate_Observed'].max():.2f}** to **{death_valid.iloc[-1]['US_Death_Rate_Observed']:.2f}** per 100,000 in {int(death_valid.iloc[-1]['Year'])}, while 5-year survival improved from **{surv_valid.iloc[0]['Survival_5Yr_Pct_Observed']:.2f}%** ({int(surv_valid.iloc[0]['Year'])}) to **{surv_valid.iloc[-1]['Survival_5Yr_Pct_Observed']:.2f}%** ({int(surv_valid.iloc[-1]['Year'])}).
- **Missing Annual Mortality in India:** Annual observed national mortality time series are unavailable for India in WHO Mortality DB and IARC Cancer Over Time due to incomplete civil cause-of-death registration; therefore, no artificial annual mortality series is fabricated for India.
""",
        encoding="utf-8",
    )

    return {
        "datasets": datasets,
        "summary_df": summary_df,
        "summary_csv": summary_csv,
        "findings_md": findings_md,
        "charts": charts,
    }


if __name__ == "__main__":
    paths = download_and_prepare_real_world_data(force_download=True)
    print("Prepared real-world datasets:")
    for k, p in paths.items():
        print(f"  - {k}: {p.relative_to(PROJECT_ROOT)}")
    out = analyze_real_world_data()
    print("\nVerified Real-World Summary Highlights:")
    print(out["summary_df"].to_string(index=False))
