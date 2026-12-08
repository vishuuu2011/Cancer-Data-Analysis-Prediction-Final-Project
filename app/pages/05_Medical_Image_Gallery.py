"""
Page 5 — Medical Image Gallery: Verified open-license breast tissue,
histopathology, mammography/MRI, and anatomy images with dataset analysis.
"""

from __future__ import annotations

import streamlit as st

from app.ui_helpers import (
    PROJECT_ROOT,
    VISUALIZATIONS_DIR,
    get_medical_images_bundle,
    show_medical_disclaimer,
)

st.caption(
    "Curated open-license medical images (CC0, Public Domain, CC BY 4.0) for educational "
    "visualization only. Kept strictly separate from the WDBC tabular dataset."
)

show_medical_disclaimer()

bundle = get_medical_images_bundle()
meta_df = bundle["metadata_df"]
summary_df = bundle["summary_df"]

# Filters
col_f1, col_f2 = st.columns(2)
with col_f1:
    categories = ["All"] + sorted(meta_df["category"].unique().tolist())
    sel_cat = st.selectbox("Filter by image category", categories, key="img_cat_filter")
with col_f2:
    modalities = ["All"] + sorted(meta_df["modality"].unique().tolist())
    sel_mod = st.selectbox("Filter by modality", modalities, key="img_mod_filter")

filtered = meta_df.copy()
if sel_cat != "All":
    filtered = filtered[filtered["category"] == sel_cat]
if sel_mod != "All":
    filtered = filtered[filtered["modality"] == sel_mod]

st.caption(f"Showing {len(filtered)} of {len(meta_df)} verified educational images.")

# Display gallery in a 2-column card grid
rows_list = filtered.to_dict(orient="records")
for idx in range(0, len(rows_list), 2):
    cols = st.columns(2)
    for col, item in zip(cols, rows_list[idx : idx + 2]):
        img_path = PROJECT_ROOT / item["relative_path"]
        with col:
            with st.container(border=True, height="stretch"):
                st.markdown(f"**{item['title']}**")
                st.caption(f"Category: {item['category']} | Modality: {item['modality']}")
                if img_path.exists():
                    st.image(
                        str(img_path),
                        caption=item["caption"],
                        alt=f"{item['title']} — {item['caption']}",
                    )
                st.write(item["explanation"])
                st.markdown(
                    f"**Attribution:** {item['author']} • **License:** `{item['license']}` • "
                    f"[Source page]({item['source_url']})"
                )
                st.caption(
                    f"Resolution: {item['width_px']}x{item['height_px']} px | "
                    f"Format: {item['format']} | Size: {item['file_size_kb']} KB"
                )

# Image dataset analysis section
with st.container(border=True):
    st.subheader("Image dataset analysis (counts, modalities & dimensions)", anchor=False)
    a_col1, a_col2 = st.columns([1.2, 1])
    with a_col1:
        st.dataframe(
            summary_df,
            hide_index=True,
            alt="Summary of curated medical image counts, average dimensions, and total size by category and modality",
        )
    with a_col2:
        dist_img = VISUALIZATIONS_DIR / "image_dataset_distribution.png"
        if dist_img.exists():
            st.image(
                str(dist_img),
                alt="Bar chart showing image counts across Normal, Benign, Malignant, Mammography, and Anatomy categories",
            )
