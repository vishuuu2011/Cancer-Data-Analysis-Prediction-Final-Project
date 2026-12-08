"""
Page 3 — Breast Cancer FAQ: Searchable 26-question FAQ with expandable answers
and verified medical references.
"""

from __future__ import annotations

import streamlit as st

from app.ui_helpers import show_medical_disclaimer
from src.breast_cancer_knowledge import FAQ_ITEMS, search_faqs

st.caption(
    "Searchable educational Q&A using verified WHO, NCI, CDC, and NHS information. "
    "General educational information is not personal medical advice."
)

show_medical_disclaimer()

categories = ["All"] + list(dict.fromkeys(item["category"] for item in FAQ_ITEMS))

with st.container(border=True):
    col_search, col_cat = st.columns([1.4, 1])
    with col_search:
        query = st.text_input(
            "Search FAQ questions or keywords",
            placeholder="e.g., mammogram, biopsy, triple-negative, hereditary, stage...",
            key="faq_search_query",
        )
    with col_cat:
        selected_cat = st.selectbox(
            "Filter by category",
            categories,
            index=0,
            key="faq_category_filter",
        )

matches = search_faqs(query=query, category=selected_cat)
st.caption(f"Showing {len(matches)} of {len(FAQ_ITEMS)} verified questions.")

if not matches:
    st.info(
        "No matching questions found. Try clearing the search box or switching to 'All' categories.",
        title="No matches",
        icon=":material/search:",
    )
else:
    for item in matches:
        with st.expander(f"{item['question']}  ({item['category']})", expanded=False):
            st.write(item["answer"])
            st.markdown(
                f"**Medical Reference ({item['source_name']}):** "
                f"[Read official guidance]({item['source_url']})"
            )
