"""
Page 2 — Breast Cancer Awareness: 20 verified educational topics, Myths vs. Facts,
prevention disclaimer, and official WHO/NCI/CDC/NHS source links.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.ui_helpers import show_medical_disclaimer
from src.breast_cancer_knowledge import (
    AWARENESS_TOPICS,
    MYTHS_VS_FACTS,
    OFFICIAL_RESOURCES,
    get_awareness_topics,
)

st.caption(
    "Verified plain-English breast cancer education compiled from WHO, NCI, CDC, and NHS."
)

show_medical_disclaimer()

sections = ["All"] + list(dict.fromkeys(t["section"] for t in AWARENESS_TOPICS))
selected_section = st.segmented_control(
    "Filter awareness topics by section",
    sections,
    default="All",
    required=True,
    key="awareness_section_filter",
)

topics = get_awareness_topics(selected_section)
st.caption(f"Displaying {len(topics)} of {len(AWARENESS_TOPICS)} awareness topics.")

for topic in topics:
    with st.container(border=True):
        st.subheader(topic["title"], anchor=False)
        st.write(topic["summary"])
        for pt in topic["key_points"]:
            st.markdown(f"- {pt}")
        st.markdown(f"**Verified source:** [{topic['source_name']}]({topic['source_url']})")

with st.container(border=True):
    st.subheader("Myths vs. facts", anchor=False)
    st.dataframe(
        pd.DataFrame(MYTHS_VS_FACTS),
        hide_index=True,
        alt="Comparison table separating common breast cancer myths from verified medical facts",
    )

with st.container(border=True):
    st.subheader("Trusted public health & cancer organizations", anchor=False)
    for res in OFFICIAL_RESOURCES:
        st.markdown(
            f"- **{res['organization']}** — [{res['title']}]({res['url']}): {res['description']}"
        )
