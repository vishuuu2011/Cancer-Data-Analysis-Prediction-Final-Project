"""
Page 10 — About Project & References: Objectives, tech stack, workflow,
dataset/medical/image sources, limitations, and mandatory medical disclaimer.
"""

from __future__ import annotations

import streamlit as st

from app.ui_helpers import get_medical_images_bundle, show_medical_disclaimer
from src.breast_cancer_knowledge import OFFICIAL_RESOURCES

st.caption("Comprehensive Real-World Breast Cancer Analysis, Awareness, and Prediction System.")

show_medical_disclaimer()

with st.container(border=True):
    st.subheader("Project objectives", anchor=False)
    st.markdown(
        "- **Breast Cancer Awareness & FAQ:** Present verified plain-English guidance and 26 searchable FAQs from WHO, NCI, CDC, and NHS.\n"
        "- **Real-World Epidemiology:** Analyze population-level incidence, mortality, survival, age distribution, and global comparisons using NCI SEER and WHO/OWID datasets.\n"
        "- **Medical Imaging Exploration:** Showcase open-license normal, benign, malignant, mammography/MRI, and anatomy examples with full attribution.\n"
        "- **WDBC Machine Learning Pipeline:** Clean, explore, train, and evaluate Logistic Regression, Decision Tree, and Random Forest classifiers without data leakage.\n"
        "- **Interactive BI Dashboards:** Deliver both this 10-page Streamlit suite and separated Power BI data exports + DAX measures."
    )

col1, col2 = st.columns(2)
with col1:
    with st.container(border=True, height="stretch"):
        st.subheader("Technologies used", anchor=False)
        st.table(
            {
                "Language": "Python 3.12",
                "Data & parsing": "Pandas, NumPy, BeautifulSoup4, Requests, Pillow",
                "Visualization": "Matplotlib, Seaborn, Apache ECharts",
                "Machine learning": "Scikit-learn, Joblib",
                "Notebooks": "Jupyter Notebook & Google Colab",
                "BI & QA": "Streamlit, Power BI (CSV + DAX), unittest & AppTest",
            },
            border="horizontal",
            alt="Summary of Python, Machine Learning, parsing, visualization, and BI technologies used",
        )

with col2:
    with st.container(border=True, height="stretch"):
        st.subheader("Dataset & scope limitations", anchor=False)
        st.table(
            {
                "WDBC scope": "569 FNA biopsy nuclear measurements; does not represent all patients or cancer subtypes.",
                "Population data": "NCI SEER covers U.S. registries; WHO/OWID covers countries with civil registration systems.",
                "Missing values": "Unavailable historical years remain NaN and are never fabricated.",
                "Correlation vs. causation": "Epidemiological patterns do not prove single-factor causation.",
                "Clinical status": "Educational college project only; never a diagnostic or treatment tool.",
            },
            border="horizontal",
            alt="Key project scope limitations and data governance safeguards",
        )

with st.container(border=True):
    st.subheader("End-to-end project workflow", anchor=False)
    st.mermaid_chart(
        """
        flowchart LR
            A["1. Awareness & FAQ<br/>WHO, NCI, CDC, NHS"] --> B["2. Real-World Data<br/>SEER & WHO/OWID"]
            B --> C["3. Image Gallery<br/>CC0 / Public Domain"]
            C --> D["4. WDBC ML Pipeline<br/>Clean, EDA, 3 Models"]
            D --> E["5. Evaluation<br/>Metrics & Confusion Matrix"]
            E --> F["6. BI Delivery<br/>Streamlit & Power BI"]
        """,
        alt="End-to-end project workflow connecting awareness, real-world epidemiology, licensed medical imaging, WDBC ML, evaluation, and BI dashboards",
    )

with st.container(border=True):
    st.subheader("Dataset & medical references", anchor=False)
    st.markdown(
        "- **UCI WDBC Dataset (CC BY 4.0):** [UCI ML Repository — Breast Cancer Wisconsin Diagnostic](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)\n"
        "- **NCI SEER Cancer Stat Facts (Public Domain):** [Female Breast Cancer Stat Facts](https://seer.cancer.gov/statfacts/html/breast.html)\n"
        "- **WHO Mortality Database via Our World in Data (CC BY 4.0):** [Breast Cancer Death Rate in Women](https://ourworldindata.org/grapher/breast-cancer-death-rate-in-women)\n"
        "- **OECD / Eurostat Screening Coverage via OWID (CC BY 4.0):** [Breast Cancer Screening Coverage in Europe](https://ourworldindata.org/grapher/breast-cancer-screening-coverage-in-europe)"
    )
    for res in OFFICIAL_RESOURCES:
        st.markdown(f"- **{res['organization']}:** [{res['title']}]({res['url']})")

with st.container(border=True):
    st.subheader("Medical image references & licenses", anchor=False)
    img_meta = get_medical_images_bundle()["metadata_df"]
    st.dataframe(
        img_meta[["title", "category", "modality", "author", "license", "source_url"]],
        column_config={
            "source_url": st.column_config.LinkColumn("Source URL"),
        },
        hide_index=True,
        alt="Attribution, license, and source URLs for all curated medical gallery images",
    )
