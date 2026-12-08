# Real-World Breast Cancer Analysis, Awareness & Prediction — Project Report

## 1. Evaluation Overview (WDBC Diagnostic Dataset)

All three mandatory classification algorithms were evaluated on the exact same held-out
stratified test split (**114 records**: 72 Benign, 42 Malignant) using actual model predictions.

## 2. Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | TN | FP | FN | TP |
|-------|----------|-----------|--------|----------|---------|----|----|----|----|
| Logistic Regression | 0.9649 | 0.9750 | 0.9286 | 0.9512 | 0.9960 | 71 | 1 | 3 | 39 |
| Decision Tree | 0.9386 | 0.9487 | 0.8810 | 0.9136 | 0.9225 | 70 | 2 | 5 | 37 |
| Random Forest | 0.9737 | 1.0000 | 0.9286 | 0.9630 | 0.9950 | 72 | 0 | 3 | 39 |

**Best Performing Model on Test Set:** **Random Forest**
- **Accuracy:** 97.37%
- **Precision (Malignant):** 100.00%
- **Recall (Malignant):** 92.86%
- **F1-Score (Malignant):** 96.30%
- **ROC-AUC:** 0.9950

## 3. Simple English Explanation of Evaluation Metrics

1. **Accuracy:** Out of all 114 test patients, how many did the model classify correctly overall?
2. **Precision (for Malignant):** When the model predicts a tumor is **Malignant (cancerous)**, how often is it actually Malignant? High precision reduces false alarms.
3. **Recall / Sensitivity (for Malignant):** Out of all **truly Malignant** tumors in the test set, how many did the model catch? In healthcare screening, high recall is critical because missing a cancerous case (False Negative) is dangerous.
4. **F1-Score:** The harmonic mean (balance) of Precision and Recall. It is high only when both Precision and Recall are strong.
5. **Confusion Matrix:** A 2x2 table showing TN, FP, FN, and TP outcomes.
6. **ROC-AUC:** Measures how well the model separates Benign vs. Malignant probabilities across all thresholds (`1.0` = perfect separation, `0.5` = random guessing).

## 4. Real-World Breast Cancer & Medical Imaging Integration

- **Real-World Epidemiology (`reports/real_world_findings.md`):** Integrated NCI SEER Cancer Stat Facts (`1975–2024` U.S. incidence, mortality, age groups, stage survival, race rates) and WHO Mortality Database via Our World in Data (`117` countries/territories, `1950–2024`).
- **Curated Medical Images (`reports/image_dataset_summary.csv`):** Integrated 13 verified open-license images (`CC0`, `Public Domain`, `CC BY 4.0`, `CC BY-SA 4.0`) across Normal, Benign, Malignant, Mammography/MRI, and Breast Anatomy categories—kept strictly separate from WDBC tabular features.
- **Educational Awareness & FAQ (`src/breast_cancer_knowledge.py`):** 20 awareness topics and 26 searchable FAQs citing WHO, NCI, CDC, and NHS.

## 5. Limitations & Medical Disclaimer

- The WDBC dataset (569 FNA nuclear feature records) does not represent all real-world breast cancer patients or subtypes.
- This project is developed for educational and academic purposes only. It does not provide medical diagnosis, treatment recommendations or clinical decisions. Anyone with health concerns should consult a qualified healthcare professional.
