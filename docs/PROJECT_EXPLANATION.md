# Complete Project Explanation & Hinglish Viva Guide

**Project Title:** Real-World Breast Cancer Analysis, Awareness and Prediction Using Python, Machine Learning, Streamlit and Power BI

---

# PART I — PROJECT EXPLANATION (SIMPLE ENGLISH)

## 1. Project Overview
This project is an educational healthcare Data Science and Machine Learning system focused on breast cancer. It brings together verified medical awareness, real-world population statistics, open-license medical imaging, and a complete Machine Learning classification workflow on diagnostic biopsy features, presented through a 10-page Streamlit app and Power BI data models.

## 2. Real-World Problem Statement
Breast cancer is the most commonly diagnosed cancer among women globally. Students and learners often see Machine Learning models trained on isolated CSV files without understanding the real clinical context: what breast cancer is, how early screening improves survival, how incidence and mortality differ across age groups and countries, and how pathology/radiology images relate to diagnostic features. This project bridges that gap safely and transparently without making clinical claims.

## 3. Data Sources Used (Strictly Separated)
1. **UCI Breast Cancer Wisconsin Diagnostic Dataset (WDBC):** `569` Fine Needle Aspirate (FNA) biopsy records (`357` Benign, `212` Malignant) with `30` numeric nuclear features (`CC BY 4.0`).
2. **NCI SEER Cancer Stat Facts (`seer.cancer.gov/statfacts/html/breast.html`):** Official U.S. population statistics (`1975–2024`) covering incidence, mortality, 5-year relative survival, age groups, stage at diagnosis, and race/ethnicity (`Public Domain`).
3. **WHO Mortality Database via Our World in Data (`ourworldindata.org`):** Age-standardized breast cancer deaths per 100,000 women across `117` countries/territories (`1950–2024`) plus European mammography screening coverage (`CC BY 4.0` / WHO).
4. **Wikimedia Commons & NCI Medical Images (`dataset/images/`):** `13` verified open-license images (`CC0`, `Public Domain`, `CC BY 4.0`, `CC BY-SA 4.0`) across Normal Tissue, Benign Fibroadenoma, Malignant Carcinoma (IDC, ILC, Mucinous), Mammography/MRI, and Breast Anatomy.

## 4. Data Analysis Methodology
- **Strict Separation:** WDBC patient-level features, real-world SEER/WHO epidemiological rates, and medical images are stored and analyzed separately—never mixed together.
- **Missing Data Honesty:** Unavailable historical years (such as SEER `'-'` entries) are preserved as `NaN` rather than guessed or interpolated artificially.
- **Epidemiological Definitions:**
  - *Incidence:* Rate of newly diagnosed cases per 100,000 women per year.
  - *Prevalence:* Total proportion of people currently living with breast cancer.
  - *Mortality:* Rate of deaths attributed to breast cancer per 100,000 women per year.
- **Correlation vs. Causation:** Observational patterns (such as screening rates vs. mortality across countries) do not prove single-factor causation.

## 5. WDBC Dataset & Preprocessing Explanation
- Loaded raw `wdbc.data` (`569 x 32`), verified `0` missing values and `0` duplicate records, dropped the non-predictive `id` column, and encoded `diagnosis` (`B -> 0`, `M -> 1`).
- Used a stratified **80:20 split** (`455` train / `114` test, `random_state=42`) to preserve the `62.7%` Benign / `37.3%` Malignant ratio.
- Built a Scikit-learn `Pipeline` (`SimpleImputer(strategy="median")` + `StandardScaler()`) fitted **strictly on `X_train`** to prevent data leakage.

## 6. Real-World Breast Cancer Statistics Explanation
- **India-Specific Verified Findings:**
  - **IARC GLOBOCAN 2024 (National Estimate):** `237,231` new female breast cancer cases (`ASIR 31.15/100k`), `96,100` deaths (`ASMR 12.71/100k`), and `596,754` 5-year prevalent cases.
  - **IARC Cancer Over Time (2003–2017 Observed PBCRs):** Observed registry ASIR in 4 Indian PBCRs (Mumbai, Chennai, Barshi, Dindigul Ambilikkai; ~1.5% population coverage) rose from `25.48` (`2003`) to `34.92` per 100k (`2017`). Annual observed national mortality is unavailable for India in WHO Mortality DB, so no artificial annual mortality series is fabricated.
  - **ICMR-NCDIR NCRP (2012–2016 Pooled Period):** Across 28 Indian PBCRs, Hyderabad (`48.0`), Chennai (`42.2`), Bengaluru (`40.5`), and Delhi (`38.6`) reported the highest Age-Adjusted Incidence Rates per 100k females; HBCRs reported `57.0%` locoregional and `10.3%` distant metastasis at presentation vs. `29.0%` localized.
  - **WHO GHO Survival (2021):** India 5-year net survival is `65.74%` vs. `90.94%` in the U.S.
- **U.S. NCI SEER Trends:** Death rates declined from a `1989` peak of `33.25` to `18.65` per 100,000 women in `2024`, while 5-year relative survival climbed from `76.16%` (`1975`) to `93.86%` (`2018`). Stage-specific 5-year survival is `100.0%` (Localized) vs. `33.8%` (Distant).

## 7. Medical Image Dataset Explanation
`src/medical_images.py` downloads 13 curated educational images into `dataset/images/`, logs their dimensions, color modes, file sizes, licenses, and source URLs in `image_metadata.csv`, and summarizes category counts and average resolutions in `reports/image_dataset_summary.csv`. No identifiable patient photographs are used.

## 8. Three Machine Learning Algorithms
1. **Logistic Regression (`96.49%` Test Accuracy):** Linear probabilistic classifier using `StandardScaler` inside its pipeline (`C=1.0`).
2. **Decision Tree (`93.86%` Test Accuracy):** Rule-based tree splitting features by Gini impurity (`max_depth=7`), naturally scale-invariant.
3. **Random Forest (`97.37%` Test Accuracy):** Ensemble of `100` Decision Trees (`max_depth=5`) that reduces overfitting and achieved `100.0%` Precision and `0.9950` ROC-AUC on the test set.

## 9. Evaluation Metrics
- **Accuracy:** Overall percentage of correct predictions (`(TP + TN) / Total`).
- **Precision:** Among predicted Malignant cases, how many were truly Malignant (`TP / (TP + FP)`).
- **Recall (Sensitivity):** Among truly Malignant cases, how many the model detected (`TP / (TP + FN)`). High recall is vital in screening so malignant cases are not missed.
- **F1-Score:** Harmonic mean balancing Precision and Recall.
- **Confusion Matrix & ROC-AUC:** Shows exact `TN`, `FP`, `FN`, `TP` counts and threshold-independent separation (`0.9960` LR, `0.9950` RF).

## 10. Streamlit Application & Power BI Dashboard
- **Streamlit (`app/streamlit_app.py`):** 10-page healthcare UI (white background, navy sidebar `#1B365D`, teal accent `#0F766E`) covering Main Dashboard, 20-topic Awareness, 26-question Searchable FAQ, Real-World Analysis, Medical Image Gallery, WDBC Overview & Preprocessing, EDA, ML + Prediction Demo, Evaluation, and About/References.
- **Power BI (`powerbi/`):** 9 separated CSVs (`5` WDBC + `4` Real-World), DAX measures (`measures.dax`), and a 3-page dashboard build guide (`dashboard_guide.md`).

## 11. Limitations & Medical Disclaimer
- WDBC contains `569` FNA biopsy records from one cohort and does not represent all breast cancer patients or subtypes.
- **Disclaimer:** This project is developed for educational and academic purposes only. It does not provide medical diagnosis, treatment recommendations or clinical decisions. Anyone with health concerns should consult a qualified healthcare professional.

## 12. How to Run the Project
```bash
pip install -r requirements.txt
python -m src.data_loader
python -m src.preprocessing
python -m src.eda
python -m src.train_models
python -m src.real_world_data
python -m src.medical_images
python -m src.evaluate_models
python -m streamlit run app/streamlit_app.py
python -m unittest discover -s tests -v
```

---

# PART II — SEPARATE HINGLISH VIVA GUIDE (COLLEGE VIVA KE LIYE)

## 1. Project Introduction (Viva Opening Answer)
> *"Sir/Ma'am, yeh project sirf ek basic CSV classification model nahi hai—humne ise ek complete **Real-World Breast Cancer Analysis, Awareness & Prediction System** banaya hai. Isme verified WHO/NCI/CDC/NHS awareness content, 26 searchable FAQs, real-world SEER aur WHO epidemiology data, licensed medical images, 3 Machine Learning models (Logistic Regression, Decision Tree, Random Forest), ek 10-page Streamlit app aur Power BI data exports shamil hain."*

## 2. Real-World Data vs. WDBC Dataset (Important Viva Difference)
- **WDBC Dataset (`569 rows`):** Yeh ek **patient-level biopsy feature dataset** hai jisme cell nucleus ke 30 measurements (`radius_mean`, `area_mean`, `concave_points_worst`, etc.) hain. Is par hum ML models train karte hain (`Benign = 0`, `Malignant = 1`).
- **Real-World Data (SEER & WHO/OWID):** Yeh **population-level data** hai jo batata hai ki real world me har saal kitne naye cases aate hain (**Incidence**), kitne deaths hote hain (**Mortality**), kis age group me risk zyada hai (`65–74` peak), aur early stage par survival kitna high hai (**100% Localized vs. 33.8% Distant**).
- **Important Rule:** Humne in dono datasets ko kabhi mix nahi kiya—Power BI aur Streamlit me dono bilkul alag rakhe gaye hain.

## 3. Incidence, Prevalence aur Mortality Mein Farq
- **Incidence:** Ek saal me har 1,00,000 women me kitne *naye* cases diagnose hue.
- **Prevalence:** Is waqt total kitne log us disease ke saath jee rahe hain (purane + naye cases).
- **Mortality:** Ek saal me har 1,00,000 women me kitni deaths is disease ki wajah se hui.

## 4. Data Leakage Prevention Kaise Kiya?
- Pehle humne data ko **80:20 stratified split** (`455` train, `114` test, `random_state=42`) me divide kiya.
- Uske baad `SimpleImputer` aur `StandardScaler` ko **sirf training data (`X_train`)** par `.fit()` kiya, aur test data (`X_test`) par sirf `.transform()` chalaya. Agar poore dataset par pehle scaling karte toh test set ki mean/std training me leak ho jaati—use **data leakage** kehte hain.

## 5. Teeno ML Algorithms Short Me
1. **Logistic Regression (`96.49%`):** Ek fast linear classifier jo probability output deta hai (`0` se `1`). Isse `StandardScaler` ki zaroorat hoti hai.
2. **Decision Tree (`93.86%`):** `if-else` rules ki tarah tree splits banata hai (Gini impurity use karke). Samajhna aasan hai aur scaling ki zaroorat nahi hoti.
3. **Random Forest (`97.37%`):** 100 alag-alag Decision Trees ka ensemble banata hai aur sabke predictions combine karta hai, isliye overfitting kam hoti hai aur accuracy/precision sabse strong aati hai (`100%` precision, `0` false positives).

## 6. Medical Images & Safety Rules
- Gallery me 13 **licensed** images (`CC0`, `Public Domain`, `CC BY 4.0`) hain—Normal tissue, Benign fibroadenoma, Malignant IDC/ILC, Mammogram/MRI, aur Breast Anatomy.
- Hum kisi bhi image ya ML prediction ko **clinical diagnosis** nahi bolte. Har jagah clear disclaimer hai ki yeh **sirf educational college project** hai aur health concerns ke liye qualified doctor se consult karna zaroori hai.
