# QA Test Report — Real-World Breast Cancer Analysis, Awareness & Prediction

**Test Execution Date:** 2026-12-08  
**Test Environment:** Python 3.12.10, Windows, Scikit-learn 1.9.1, Pandas 2.2.3, Streamlit 1.68.0, Pillow 13.0.0, BeautifulSoup4 4.15.0  
**Test Command:** `python -m unittest discover -s tests -v`

---

## 1. Executive Summary

| Metric | Result |
|--------|--------|
| **Total Automated Unit & UI Tests (`unittest`)** | **31** |
| **Passed Tests** | **31** |
| **Failed Tests** | **0** |
| **Live Streamlit Agent API Page Checks** | **10 / 10 pages `status=ready`, `exception=None`** |
| **Live Agent API Interactive Checks** | **Page 4 India/USA indicator switch + FAQ search + ML prediction (`exception=None`)** |
| **Sequential Jupyter Notebook Executions** | **5 / 5 passed (`nbconvert --execute`)** |
| **Curated Medical Images Verified (Pillow)** | **13 / 13 opened & matched metadata dimensions** |
| **Power BI CSV Exports Verified** | **13 / 13 (`5` WDBC + `8` separated Real-World/India CSVs)** |
| **Final Project Status** | **READY FOR SUBMISSION** (with documented environment notes) |

---

## 2. Module-Wise Testing Results

### 2.1 WDBC Data Collection, Preprocessing & ML (`test_data.py`, `test_preprocessing.py`, `test_models.py`, `test_prediction.py`) — 20 / 20 Passed
- Verified raw UCI WDBC files (`569 x 32`, `357` Benign, `212` Malignant, `0` missing, `0` duplicates), `id` removal, `B -> 0` / `M -> 1` encoding, stratified 80:20 split (`455` train / `114` test), and leakage-free `StandardScaler` fit on `X_train` only.
- Verified `logistic_regression.joblib` (`96.49%`), `decision_tree.joblib` (`93.86%`), and `random_forest.joblib` (`97.37%`) match actual `model.predict()` outputs and pass `AppTest` interactions on Pages 6, 7, 8, and 9.

### 2.2 India & Global Real-World Data, Awareness/FAQ, Images & 10-Page App (`test_upgrade.py`) — 11 / 11 Passed
- **India Inclusion & Default Selection:** Verified `"India"` appears first in `get_supported_countries()` alongside United States, United Kingdom, Germany, and Japan, and is selected by default on `04_Real_World_Data_Analysis.py`.
- **Dynamic Year Loading & Zero Fabrication:** Verified India's actual observed registry years (`2003–2017` from IARC Cancer Over Time) + `2024` (IARC GLOBOCAN 2024) load dynamically, while missing years (`2018–2023`) remain explicitly unplotted/missing (`connectNulls: False`) and are never interpolated or filled with `0`.
- **No-Data Selection & Indicator Separation:** Verified all 5 indicators (`Breast Cancer incidence (new cases)`, `Breast Cancer mortality (deaths)`, `Age-standardized incidence rate`, `Age-standardized mortality rate`, `Prevalence (5-year)`) stay strictly separated and selecting an unavailable combination triggers: `"No verified data is available for this country, indicator and year from the selected source."` plus offers alternative verified sources.
- **India State/PBCR Data:** Verified 32 rows (`28` official PBCRs + sub-registries) from ICMR-NCDIR NCRP Report (`2012–2016` pooled period preserved intact) and HBCR clinical extent (`2012–2016`).
- **Awareness & FAQ (`20` topics, `26` FAQs), Medical Images (`13` files), & Power BI (`13` CSVs):** All verified.

---

## 3. Bugs Identified & Fixed

1. **India missing from WHO/OWID country mortality CSV:** Resolved by integrating official **IARC Cancer Over Time (v2.2)** (`2003–2017` India 4-PBCR observed incidence), **IARC GLOBOCAN 2024 (v1.1)** (`2024` India national incidence, mortality, ASIR, ASMR, 5-year prevalence), **WHO GHO (`SA_0000001438` & `CANCERSURVIVAL_BREASTCANCER`)**, and **ICMR-NCDIR NCRP (`2012–2016`)** state/PBCR data.
2. **Missing `recall_score` import in `src/evaluate_models.py`:** Fixed import and verified metrics.
3. **Profile selector sync bug on `08_Machine_Learning.py`:** Fixed via `on_change=sync_profile_inputs`.
4. **`DeprecationWarning` from `ttl="1h"` in `app/ui_helpers.py`:** Replaced with `ttl=3600`.
5. **Wikimedia HTTP `429` & missing `lxml`:** Added polite backoff/retry in `src/medical_images.py` and `BeautifulSoup(..., "html.parser")` in `src/real_world_data.py`.

---

## 4. Documented Environment Limitations

1. **Power BI Desktop Unavailable:** Not installed on this machine; all 13 CSVs, `powerbi/measures.dax`, and `powerbi/dashboard_guide.md` are prepared instead of a `.pbix` file.
2. **CDC CDN Bot Filtering:** `5` `cdc.gov` links returned `403` to automated Python `requests` while `8` WHO/NCI/NHS/SEER URLs returned `200 OK`; CDC URLs were confirmed via web search.
3. **Windows Sandbox Restrictions:** Outbound HTTPS, Jupyter ZMQ, and Streamlit `AppTest`/server IPC require running outside the sandbox.
