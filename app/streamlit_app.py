"""
Main Entrypoint for the Upgraded 10-Page Breast Cancer Analysis, Awareness,
and Prediction Streamlit Application.

Uses `st.navigation` with grouped sections in the navy sidebar covering:
- Awareness & Education (Dashboard, Breast Cancer Awareness, Searchable FAQ)
- Real-World & Imaging Data (SEER/WHO Analysis, Medical Image Gallery)
- WDBC Machine Learning Pipeline (Dataset & Preprocessing, EDA, ML Models, Evaluation)
- Documentation (About Project & References)
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(layout="wide")

pages = {
    "Overview & Awareness": [
        st.Page(
            "pages/01_Dashboard.py",
            title="Main dashboard",
            icon=":material/dashboard:",
            default=True,
            help="Overview of WDBC KPIs, real-world SEER/WHO highlights, and ML comparison.",
        ),
        st.Page(
            "pages/02_Breast_Cancer_Awareness.py",
            title="Breast cancer awareness",
            icon=":material/health_and_safety:",
            help="20 plain-English topics covering types, symptoms, screening, staging, and myths.",
        ),
        st.Page(
            "pages/03_Breast_Cancer_FAQ.py",
            title="Breast cancer FAQ",
            icon=":material/quiz:",
            help="Searchable 26-question FAQ with expandable answers and official medical sources.",
        ),
    ],
    "Real-World & Imaging": [
        st.Page(
            "pages/04_Real_World_Data_Analysis.py",
            title="Real-world data analysis",
            icon=":material/public:",
            help="NCI SEER & WHO/OWID analysis by year, age group, stage survival, and country.",
        ),
        st.Page(
            "pages/05_Medical_Image_Gallery.py",
            title="Medical image gallery",
            icon=":material/photo_library:",
            help="Licensed histopathology, mammography, MRI, and anatomy images with analysis.",
        ),
    ],
    "WDBC Machine Learning": [
        st.Page(
            "pages/06_Dataset_Overview_and_Preprocessing.py",
            title="Dataset & preprocessing",
            icon=":material/dataset:",
            help="Inspect WDBC records, missing checks, target encoding, 80:20 split, and scaling.",
        ),
        st.Page(
            "pages/07_EDA_Analysis.py",
            title="EDA analysis",
            icon=":material/bar_chart:",
            help="Explore WDBC feature distributions, outliers, and correlation heatmaps.",
        ),
        st.Page(
            "pages/08_Machine_Learning.py",
            title="Machine learning",
            icon=":material/model_training:",
            help="Compare Logistic Regression, Decision Tree, and Random Forest + prediction demo.",
        ),
        st.Page(
            "pages/09_Model_Evaluation.py",
            title="Model evaluation",
            icon=":material/assessment:",
            help="Inspect Accuracy, Precision, Recall, F1-Score, Confusion Matrix, and ROC-AUC.",
        ),
    ],
    "Documentation": [
        st.Page(
            "pages/10_About_Project_and_References.py",
            title="About & references",
            icon=":material/info:",
            help="Project objectives, workflow, verified sources, limitations, and disclaimer.",
        ),
    ],
}

with st.sidebar:
    st.markdown("### Breast Cancer Suite")
    st.caption("Awareness • Real-World Data • ML")

current_page = st.navigation(pages, position="sidebar", expanded=True)

with st.sidebar:
    st.divider()
    st.caption("Educational college project only.")
    st.caption("Not for clinical diagnosis.")

st.title(current_page.title, icon=current_page.icon, anchor=False)
current_page.run()
