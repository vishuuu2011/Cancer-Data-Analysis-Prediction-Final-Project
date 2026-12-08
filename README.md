# Real-World Breast Cancer Analysis, Awareness and Prediction

**Project Title:** Real-World Breast Cancer Analysis, Awareness, Medical Imaging Exploration, Classification and Interactive Visualization Using Python, Machine Learning, Streamlit and Power BI

An end-to-end, college-level Healthcare Data Science & Machine Learning system combining:
1. **Verified Breast Cancer Awareness (20 Topics)** & **Searchable FAQ (26 Q&As)** cited from WHO, NCI, CDC, and NHS.
2. **Real-World Epidemiology Analysis** using **NCI SEER Cancer Stat Facts** and the **WHO Mortality Database (via Our World in Data)**.
3. **Curated Open-License Medical Image Gallery & Analysis** (`CC0`, `Public Domain`, `CC BY 4.0`, `CC BY-SA 4.0`) covering normal tissue, benign fibroadenoma, malignant carcinomas, mammography/MRI, and breast anatomy.
4. **WDBC Machine Learning Classification Pipeline** comparing **Logistic Regression**, **Decision Tree**, and **Random Forest** without data leakage.
5. **10-Page Streamlit Healthcare Application** & **Power BI Data Exports / DAX Measures**.

---

## Verified WDBC Test Results (114 Holdout Records)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| **Logistic Regression** | 96.49% | 97.50% | 92.86% | 95.12% | 0.9960 |
| **Decision Tree** | 93.86% | 94.87% | 88.10% | 91.36% | 0.9225 |
| **Random Forest** | **97.37%** | **100.00%** | **92.86%** | **96.30%** | 0.9950 |

---

## Verified Real-World Epidemiology Highlights

- **India National Estimates (IARC GLOBOCAN 2024):** `237,231` new cases (`ASIR 31.15/100k`), `96,100` deaths (`ASMR 12.71/100k`), `596,754` 5-year prevalent cases
- **India Observed Registry ASIR Trend (IARC Cancer Over Time, 2003–2017):** Rose from `25.48` (`2003`) to `34.92` per 100k (`2017`) across 4 Indian PBCRs (~1.5% population coverage)
- **India State / PBCR Registries (ICMR-NCDIR NCRP, 2012–2016):** Highest Age-Adjusted Rate in Hyderabad district (`48.0`), Chennai (`42.2`), Bengaluru (`40.5`), and Delhi (`38.6`)
- **India vs. Peer 5-Year Net Survival (WHO GHO, 2021):** India `65.74%` vs. UK `87.84%` vs. USA `90.94%`
- **U.S. SEER Stage Survival Gap (2016–2022):** **100.0%** (Localized) vs. **87.5%** (Regional) vs. **33.8%** (Distant)

---

## Project Structure

```text
CDAP_Project_Final/
├── dataset/
│   ├── raw/                  # Official UCI WDBC files (wdbc.data, wdbc.names, wdbc_raw.csv)
│   ├── processed/            # Cleaned & 80:20 train/test CSVs
│   ├── real_world/           # Cleaned NCI SEER & WHO/OWID CSVs + DATASET_SOURCES.md
│   └── images/               # 13 licensed medical images + image_metadata.csv
├── notebooks/                # 5 sequential Google Colab / Jupyter notebooks
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── eda.py
│   ├── train_models.py
│   ├── evaluate_models.py
│   ├── prediction.py
│   ├── breast_cancer_knowledge.py
│   ├── real_world_data.py
│   └── medical_images.py
├── models/                   # preprocessing_pipeline.joblib + 3 trained models
├── visualizations/           # WDBC, Real-World, Evaluation & Image PNG charts
├── reports/                  # CSV summaries, project_report.md, real_world_findings.md, QA_TEST_REPORT.md
├── app/
│   ├── streamlit_app.py      # 10-page Streamlit router
│   ├── ui_helpers.py         # Cached loaders & ECharts builders
│   └── pages/                # Pages 01 to 10
├── powerbi/
│   ├── data/                 # 9 separated CSVs (5 WDBC + 4 Real-World)
│   ├── measures.dax
│   └── dashboard_guide.md
├── tests/                    # Automated unittest & AppTest suite
└── docs/
    └── PROJECT_EXPLANATION.md
```

---

## Installation & Execution

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run WDBC pipeline
python -m src.data_loader
python -m src.preprocessing
python -m src.eda
python -m src.train_models

# 3. Prepare real-world statistics & licensed medical images
python -m src.real_world_data
python -m src.medical_images

# 4. Evaluate models & export all Power BI CSVs
python -m src.evaluate_models

# 5. Launch the 10-page Streamlit application
python -m streamlit run app/streamlit_app.py

# 6. Run automated tests
python -m unittest discover -s tests -v
```

---

## Educational & Medical Disclaimer

> This project is developed for educational and academic purposes only. It does not provide medical diagnosis, treatment recommendations or clinical decisions. Anyone with health concerns should consult a qualified healthcare professional.
