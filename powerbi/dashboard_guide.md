# Power BI Dashboard Guide — Real-World Breast Cancer & WDBC Analytics

> **Environment Note:** Power BI Desktop is not installed on this machine, so a `.pbix` binary file was not created. All clean CSV tables (`powerbi/data/`), DAX measures (`powerbi/measures.dax`), and step-by-step build instructions are provided below.

> **Data Separation Rule:** WDBC diagnostic classification tables (`wdbc_cases`, `model_performance`, `test_predictions`) and population-level real-world tables (`real_world_*`) represent completely different cohorts and definitions—keep them on separate report pages and do **not** join them.

---

## 1. Data Sources Prepared (`powerbi/data/`)

### Group A: WDBC Diagnostic & Machine Learning Tables
| CSV File | Rows | Purpose |
|----------|------|---------|
| `wdbc_cases.csv` | 569 | WDBC patient feature records (`case_id`, `diagnosis_label`, `split_group`, `radius_size_group`, 30 features) |
| `feature_summary.csv` | 30 | Benign vs. Malignant feature means, differences, and target correlation |
| `model_performance.csv` | 3 | Actual test metrics for Logistic Regression, Decision Tree, and Random Forest |
| `test_predictions.csv` | 342 | Row-level test predictions (114 test cases x 3 models) |
| `confusion_matrix_long.csv` | 12 | Confusion matrix counts (`TN`, `FP`, `FN`, `TP`) per model |

### Group B: Real-World Breast Cancer Epidemiology Tables (SEER & WHO/OWID)
| CSV File | Source | Purpose |
|----------|--------|---------|
| `real_world_seer_trends.csv` | NCI SEER Stat Facts | U.S. yearly incidence rate, death rate, and 5-year survival (`1975–2024`) |
| `real_world_age_distribution.csv` | NCI SEER Stat Facts | Share of new cases and deaths by age group (`<20` to `>84`) |
| `real_world_stage_survival.csv` | NCI SEER Stat Facts | Stage at diagnosis share & 5-year relative survival (%) |
| `real_world_country_mortality.csv` | WHO / Our World in Data | Age-standardized breast cancer deaths per 100k women across countries with civil registration (`1950–2024`) |
| `real_world_country_year_indicators.csv` | IARC Overtime, GLOBOCAN 2024, WHO GHO | Country-year records for **India** & global countries across 5 separated indicators |
| `real_world_globocan_2024.csv` | IARC GLOBOCAN 2024 | National 2024 estimates for India & 185+ countries (Incidence, Mortality, ASIR, ASMR, Prevalence) |
| `real_world_india_pbcr_2012_2016.csv` | ICMR-NCDIR NCRP Report | 28 Indian Population-Based Cancer Registries (pooled `2012–2016` CR, AAR, TR, Rank) |
| `real_world_india_age_specific.csv` | IARC Cancer Over Time | India 4-PBCR age-specific incidence counts and rates (`2003–2017`) |

---

## 2. Healthcare Theme Palette

- **Background:** `#FFFFFF` (White)
- **Primary Navy:** `#1B365D`
- **Teal (Benign / Incidence / Survival):** `#0F766E`
- **Coral Red (Malignant / Mortality):** `#E11D48`
- **Font:** Segoe UI

---

## 3. Recommended 3-Page Power BI Report Layout

### Page 1: WDBC Diagnostic Dataset & Feature Analysis
- **KPI Cards:** `[Total Cases]` (569), `[Benign Cases]` (357), `[Malignant Cases]` (212), `[Best Model Accuracy]` (97.37%).
- **Slicers:** `wdbc_cases[diagnosis_label]`, `wdbc_cases[radius_size_group]`, `feature_summary[feature_group]`.
- **Charts:** Diagnosis Distribution Bar/Donut, Benign vs. Malignant Feature Comparison, Top Correlated Features.

### Page 2: WDBC Machine Learning Performance & Classification Results
- **Slicer:** `model_performance[Model]` (Logistic Regression | Decision Tree | Random Forest).
- **KPI Cards:** `[Selected Model Accuracy]`, `[Selected Model Precision]`, `[Selected Model Recall]`, `[Selected Model F1 Score]`.
- **Charts:** Grouped Model Comparison Column Chart, Confusion Matrix visual (`confusion_matrix_long`), Outcome Breakdown (`test_predictions`).
- **Footer Note:** Clarify that WDBC models are strictly academic and not for clinical diagnosis.

### Page 3: Real-World Breast Cancer Epidemiology (SEER & WHO/OWID)
- **KPI Cards:** `[Latest SEER Incidence Rate]`, `[Latest US Death Rate]`, `[Localized Stage 5Yr Survival]`, `[Countries Tracked Count]`.
- **Slicers:** `real_world_country_mortality[Country_or_Region]`, `real_world_country_mortality[Year]`.
- **Charts:**
  1. **U.S. Incidence vs. Death Rate Over Time (Line Chart):** Axis `real_world_seer_trends[Year]`, Values `Incidence_SEER8_Observed` and `US_Death_Rate_Observed`.
  2. **Age-Group Cases vs. Deaths (Clustered Column Chart):** Axis `real_world_age_distribution[Age_Group]`, Values `Percent_New_Cases` and `Percent_Deaths`.
  3. **5-Year Relative Survival by Stage (Bar Chart):** Axis `real_world_stage_survival[Stage]`, Value `Five_Year_Relative_Survival_Pct`.
  4. **Country Mortality Comparison (Bar/Map Visual):** Country `real_world_country_mortality[Country_or_Region]`, Value `[Country Latest Mortality Rate]`.
