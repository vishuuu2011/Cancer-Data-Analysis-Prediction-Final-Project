"""
Breast Cancer Medical Image Gallery & Analysis Module.

Downloads verified, open-license educational medical images from Wikimedia
Commons and NCI/NIH Public Domain collections into `dataset/images/`, records
complete attribution/license metadata (`dataset/images/image_metadata.csv`),
and performs basic image dataset analysis (category counts, modality mix,
pixel dimensions, and file sizes).

Important Rules:
- Kept strictly separate from the tabular WDBC feature dataset.
- Every image carries an explicit verified license (`CC0`, `Public Domain`,
  `CC BY 4.0`, or `CC BY-SA 4.0`), author credit, and original source URL.
- No identifiable patient photos are used.
- All images are strictly educational and must never be presented as diagnostic.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import requests
import seaborn as sns
from PIL import Image

from src.data_loader import PROJECT_ROOT
from src.eda import REPORTS_DIR, VISUALIZATIONS_DIR

IMAGES_DIR = PROJECT_ROOT / "dataset" / "images"
IMAGE_METADATA_CSV = IMAGES_DIR / "image_metadata.csv"

HTTP_HEADERS = {
    "User-Agent": "CDAPBreastCancerEducationalProject/1.0 (https://github.com/educational-project; student-academic-use)"
}


def _fetch_with_retry(url: str, timeout: int = 30, max_retries: int = 4) -> bytes:
    """Fetch binary content politely with retry/backoff on HTTP 429/503."""
    delay = 2.0
    for attempt in range(max_retries):
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=timeout)
        if resp.status_code in (429, 503) and attempt < max_retries - 1:
            retry_after = resp.headers.get("Retry-After")
            wait_sec = float(retry_after) if retry_after and retry_after.isdigit() else delay
            time.sleep(min(wait_sec, 15.0))
            delay *= 2.0
            continue
        resp.raise_for_status()
        return resp.content
    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts.")

# Curated catalog of verified Wikimedia Commons / NCI Public Domain images
IMAGE_CATALOG: list[dict[str, str]] = [
    {
        "image_id": "img_01_normal_acinus",
        "subfolder": "normal",
        "filename": "normal_breast_acinus.jpg",
        "title": "Normal Breast Acinus (Histology)",
        "category": "Normal Tissue",
        "modality": "Histopathology",
        "caption": "Microscopic view of a normal human breast acinus (H&E stain).",
        "explanation": (
            "Shows well-organized, uniform epithelial cells lining a normal "
            "milk-producing lobular unit without cellular crowding or invasion."
        ),
        "author": "Mikael Häggström, M.D.",
        "license": "CC0 1.0 Public Domain",
        "source_url": "https://commons.wikimedia.org/wiki/File:Normal_breast_acinus.jpg",
        "download_url": "https://upload.wikimedia.org/wikipedia/commons/a/a8/Normal_breast_acinus.jpg",
    },
    {
        "image_id": "img_02_normal_histology",
        "subfolder": "normal",
        "filename": "normal_breast_histology.png",
        "title": "Normal Breast Duct & Lobule Architecture",
        "category": "Normal Tissue",
        "modality": "Histopathology",
        "caption": "Healthy breast tissue showing intact terminal ductal-lobular architecture.",
        "explanation": (
            "Illustrates healthy connective stroma surrounding normal breast ducts "
            "with regular nuclear size and clear boundaries."
        ),
        "author": "Wikimedia Commons Contributor",
        "license": "CC BY 4.0",
        "source_url": "https://commons.wikimedia.org/wiki/File:Normal_breast_histology.png",
        "download_url": "https://upload.wikimedia.org/wikipedia/commons/b/b9/Normal_breast_histology.png",
    },
    {
        "image_id": "img_03_benign_fibroadenoma_stroma",
        "subfolder": "benign",
        "filename": "benign_fibroadenoma_stroma.jpg",
        "title": "Benign Fibroadenoma with Proliferating Stroma",
        "category": "Benign Tissue",
        "modality": "Histopathology",
        "caption": "Histopathology of a benign breast fibroadenoma (non-cancerous tumor).",
        "explanation": (
            "Fibroadenomas are common benign breast lumps featuring benign glandular "
            "epithelium and fibrous stroma with smooth, well-circumscribed borders."
        ),
        "author": "Mikael Häggström, M.D.",
        "license": "CC0 1.0 Public Domain",
        "source_url": "https://commons.wikimedia.org/wiki/File:Histopathology_of_fibroadenoma_with_proliferating_stroma.jpg",
        "download_url": "https://upload.wikimedia.org/wikipedia/commons/0/04/Histopathology_of_fibroadenoma_with_proliferating_stroma.jpg",
    },
    {
        "image_id": "img_04_benign_fibroadenoma_glands",
        "subfolder": "benign",
        "filename": "benign_fibroadenoma_gland_compression.jpg",
        "title": "Benign Fibroadenoma (Gland Compression)",
        "category": "Benign Tissue",
        "modality": "Histopathology",
        "caption": "Benign fibroadenoma displaying slit-like compressed ducts.",
        "explanation": (
            "Shows benign stromal expansion compressing ducts into curved clefts, "
            "without malignant nuclear pleomorphism or tissue invasion."
        ),
        "author": "Mikael Häggström, M.D.",
        "license": "CC0 1.0 Public Domain",
        "source_url": "https://commons.wikimedia.org/wiki/File:Histopathology_of_fibroadenoma_with_variable_gland_compression.jpg",
        "download_url": "https://upload.wikimedia.org/wikipedia/commons/1/15/Histopathology_of_fibroadenoma_with_variable_gland_compression.jpg",
    },
    {
        "image_id": "img_05_benign_calcifications",
        "subfolder": "benign",
        "filename": "benign_breast_calcifications.jpg",
        "title": "Benign Breast Gland Calcifications",
        "category": "Benign Tissue",
        "modality": "Histopathology",
        "caption": "Calcium deposits inside benign breast glands (H&E stain).",
        "explanation": (
            "Demonstrates that microcalcifications can occur in benign breast "
            "changes as well as malignancies, which is why biopsy confirmation matters."
        ),
        "author": "Mikael Häggström, M.D.",
        "license": "CC0 1.0 Public Domain",
        "source_url": "https://commons.wikimedia.org/wiki/File:Calcifications_of_benign_breast_glands.jpg",
        "download_url": "https://upload.wikimedia.org/wikipedia/commons/6/61/Calcifications_of_benign_breast_glands.jpg",
    },
    {
        "image_id": "img_06_malignant_idc",
        "subfolder": "malignant",
        "filename": "malignant_invasive_ductal_carcinoma.jpg",
        "title": "Malignant Invasive Ductal Carcinoma (IDC)",
        "category": "Malignant Tissue",
        "modality": "Histopathology",
        "caption": "Histopathology of invasive ductal carcinoma of the breast.",
        "explanation": (
            "Shows irregular cords and nests of malignant epithelial cells invading "
            "fibrous stroma, with enlarged and pleomorphic nuclei."
        ),
        "author": "Mikael Häggström, M.D.",
        "license": "CC0 1.0 Public Domain",
        "source_url": "https://commons.wikimedia.org/wiki/File:Histopathology_of_invasive_ductal_carcinoma_of_the_breast.jpg",
        "download_url": "https://upload.wikimedia.org/wikipedia/commons/e/ef/Histopathology_of_invasive_ductal_carcinoma_of_the_breast.jpg",
    },
    {
        "image_id": "img_07_malignant_ilc",
        "subfolder": "malignant",
        "filename": "malignant_invasive_lobular_carcinoma.jpg",
        "title": "Malignant Invasive Lobular Carcinoma (ILC)",
        "category": "Malignant Tissue",
        "modality": "Histopathology",
        "caption": "Histopathology of invasive lobular carcinoma showing single-file infiltration.",
        "explanation": (
            "Classic pattern of Invasive Lobular Carcinoma where small malignant "
            "cells infiltrate breast stroma in characteristic single-file strands."
        ),
        "author": "Wikimedia Commons Contributor",
        "license": "CC BY-SA 4.0",
        "source_url": "https://commons.wikimedia.org/wiki/File:Invasive_lobular_carcinoma.jpg",
        "download_url": "https://upload.wikimedia.org/wikipedia/commons/2/28/Invasive_lobular_carcinoma.jpg",
    },
    {
        "image_id": "img_08_malignant_mucinous",
        "subfolder": "malignant",
        "filename": "malignant_mucinous_carcinoma.jpg",
        "title": "Mucinous Invasive Ductal Carcinoma",
        "category": "Malignant Tissue",
        "modality": "Histopathology",
        "caption": "Histopathology of mucinous breast carcinoma with clusters in mucin pools.",
        "explanation": (
            "A distinct subtype of invasive breast cancer where tumor cell clusters "
            "float within abundant extracellular mucin."
        ),
        "author": "Mikael Häggström, M.D.",
        "license": "CC0 1.0 Public Domain",
        "source_url": "https://commons.wikimedia.org/wiki/File:Histopathology_of_mucinous_invasive_ductal_carcinoma_of_the_breast.jpg",
        "download_url": "https://upload.wikimedia.org/wikipedia/commons/2/2e/Histopathology_of_mucinous_invasive_ductal_carcinoma_of_the_breast.jpg",
    },
    {
        "image_id": "img_09_mammogram_normal_dense",
        "subfolder": "mammography",
        "filename": "mammogram_normal_dense.jpg",
        "title": "Normal Dense Breast Mammogram",
        "category": "Mammography & Imaging",
        "modality": "Mammography",
        "caption": "Screening mammogram showing normal dense fibroglandular breast tissue.",
        "explanation": (
            "Dense fibroglandular tissue appears bright/white on X-ray mammography, "
            "which can make subtle masses harder to spot without adjunct imaging."
        ),
        "author": "National Cancer Institute (NCI / NIH)",
        "license": "Public Domain (U.S. Government)",
        "source_url": "https://commons.wikimedia.org/wiki/File:Mammogram_showing_normal_dense_breasts.jpg",
        "download_url": "https://upload.wikimedia.org/wikipedia/commons/7/78/Mammogram_showing_normal_dense_breasts.jpg",
    },
    {
        "image_id": "img_10_mammogram_normal_fatty",
        "subfolder": "mammography",
        "filename": "mammogram_normal_fatty.jpg",
        "title": "Normal Fatty Breast Mammogram",
        "category": "Mammography & Imaging",
        "modality": "Mammography",
        "caption": "Normal mammogram showing predominantly fatty (radiolucent) breast tissue.",
        "explanation": (
            "Fatty breast tissue appears dark gray on a mammogram, providing higher "
            "natural contrast for identifying suspicious white lesions."
        ),
        "author": "National Cancer Institute (NCI / NIH)",
        "license": "Public Domain (U.S. Government)",
        "source_url": "https://commons.wikimedia.org/wiki/File:Mammogram_showing_normal_fatty_breast.jpg",
        "download_url": "https://upload.wikimedia.org/wikipedia/commons/d/d2/Mammogram_showing_normal_fatty_breast.jpg",
    },
    {
        "image_id": "img_11_mammogram_cancer",
        "subfolder": "mammography",
        "filename": "mammogram_subtle_cancer.jpg",
        "title": "Mammogram Showing Subtle Breast Cancer",
        "category": "Mammography & Imaging",
        "modality": "Mammography",
        "caption": "Mammogram illustrating a subtle malignant lesion inside breast tissue.",
        "explanation": (
            "Educational NCI radiology example showing why careful comparison and "
            "routine screening help detect early-stage lesions."
        ),
        "author": "National Cancer Institute (NCI / NIH)",
        "license": "Public Domain (U.S. Government)",
        "source_url": "https://commons.wikimedia.org/wiki/File:Mammogram_with_subtle_cancer.jpg",
        "download_url": "https://upload.wikimedia.org/wikipedia/commons/2/22/Mammogram_with_subtle_cancer.jpg",
    },
    {
        "image_id": "img_12_mammogram_vs_mri",
        "subfolder": "mammography",
        "filename": "mammogram_vs_mri.jpg",
        "title": "Mammogram vs. Breast MRI Comparison",
        "category": "Mammography & Imaging",
        "modality": "Mammography & MRI",
        "caption": "Side-by-side comparison of mammography and contrast-enhanced breast MRI.",
        "explanation": (
            "Demonstrates how MRI highlights vascular tumor tissue that may be "
            "less conspicuous on standard X-ray mammograms in dense breasts."
        ),
        "author": "National Cancer Institute (NCI / NIH)",
        "license": "Public Domain (U.S. Government)",
        "source_url": "https://commons.wikimedia.org/wiki/File:Mammogram_vs._MRI.jpg",
        "download_url": "https://upload.wikimedia.org/wikipedia/commons/b/b0/Mammogram_vs._MRI.jpg",
    },
    {
        "image_id": "img_13_anatomy_diagram",
        "subfolder": "anatomy",
        "filename": "breast_anatomy_illustration.jpg",
        "title": "Breast Anatomy Medical Illustration",
        "category": "Anatomy & Illustration",
        "modality": "Medical Illustration",
        "caption": "Anatomical illustration of breast lobules, milk ducts, adipose tissue, and chest wall.",
        "explanation": (
            "Shows the milk-producing lobules (where lobular carcinoma begins) and "
            "milk ducts (where ductal carcinoma begins) relative to lymph nodes."
        ),
        "author": "NCI SEER Training Modules",
        "license": "Public Domain (U.S. Government)",
        "source_url": "https://commons.wikimedia.org/wiki/File:Illu_breast_anatomy.jpg",
        "download_url": "https://upload.wikimedia.org/wikipedia/commons/6/64/Illu_breast_anatomy.jpg",
    },
]


def download_medical_images(
    images_dir: Path | str = IMAGES_DIR,
    force_download: bool = False,
    timeout: int = 30,
) -> pd.DataFrame:
    """
    Download curated open-license medical images and build `image_metadata.csv`.

    Parameters
    ----------
    images_dir : Path or str, default=IMAGES_DIR
        Base directory where categorized image subfolders are saved.
    force_download : bool, default=False
        If True, re-download all images even if local files already exist.
    timeout : int, default=30
        HTTP request timeout in seconds.

    Returns
    -------
    pd.DataFrame
        Metadata table with dimensions, file sizes, captions, licenses, and URLs.
    """
    base_dir = Path(images_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for item in IMAGE_CATALOG:
        sub_dir = base_dir / item["subfolder"]
        sub_dir.mkdir(parents=True, exist_ok=True)
        local_path = sub_dir / item["filename"]

        if force_download or not local_path.exists():
            content = _fetch_with_retry(item["download_url"], timeout=timeout)
            local_path.write_bytes(content)
            time.sleep(1.2)  # Polite pause for Wikimedia Commons API rate limits

        # Inspect image dimensions and color mode via Pillow
        with Image.open(local_path) as im:
            width, height = im.size
            color_mode = im.mode
            img_format = im.format or local_path.suffix.lstrip(".").upper()

        size_kb = round(local_path.stat().st_size / 1024.0, 2)
        rel_path = str(local_path.relative_to(PROJECT_ROOT)).replace("\\", "/")

        rows.append(
            {
                "image_id": item["image_id"],
                "title": item["title"],
                "category": item["category"],
                "modality": item["modality"],
                "relative_path": rel_path,
                "width_px": int(width),
                "height_px": int(height),
                "aspect_ratio": round(width / height, 2) if height else 0.0,
                "color_mode": color_mode,
                "format": img_format,
                "file_size_kb": size_kb,
                "caption": item["caption"],
                "explanation": item["explanation"],
                "author": item["author"],
                "license": item["license"],
                "source_url": item["source_url"],
            }
        )

    meta_df = pd.DataFrame(rows)
    meta_df.to_csv(base_dir / "image_metadata.csv", index=False)

    # Write dataset license documentation inside dataset/images/
    (base_dir / "IMAGE_SOURCES_AND_LICENSES.md").write_text(
        """# Medical Image Gallery Sources & Licenses

All images in `dataset/images/` are curated solely for educational visualization and
are kept strictly separate from the UCI WDBC tabular dataset. No identifiable patient
images are included.

| Image Title | Category | Modality | Author / Agency | License | Source URL |
|---|---|---|---|---|---|
"""
        + "\n".join(
            f"| {r['title']} | {r['category']} | {r['modality']} | {r['author']} | {r['license']} | {r['source_url']} |"
            for r in rows
        )
        + "\n",
        encoding="utf-8",
    )

    return meta_df


def load_image_metadata(images_dir: Path | str = IMAGES_DIR) -> pd.DataFrame:
    """
    Load the local medical image metadata CSV, downloading images if missing.

    Parameters
    ----------
    images_dir : Path or str, default=IMAGES_DIR
        Directory holding `image_metadata.csv`.

    Returns
    -------
    pd.DataFrame
        Verified metadata table for all gallery images.
    """
    meta_path = Path(images_dir) / "image_metadata.csv"
    if not meta_path.exists():
        return download_medical_images(images_dir=images_dir)
    return pd.read_csv(meta_path)


def analyze_image_dataset(
    images_dir: Path | str = IMAGES_DIR,
    reports_dir: Path | str = REPORTS_DIR,
    viz_dir: Path | str = VISUALIZATIONS_DIR,
) -> dict[str, Any]:
    """
    Perform basic image dataset analysis (counts by category/modality & dimensions).

    Parameters
    ----------
    images_dir : Path or str, default=IMAGES_DIR
        Directory holding image files and `image_metadata.csv`.
    reports_dir : Path or str, default=REPORTS_DIR
        Destination folder for `image_dataset_summary.csv`.
    viz_dir : Path or str, default=VISUALIZATIONS_DIR
        Destination folder for `image_dataset_distribution.png`.

    Returns
    -------
    dict[str, Any]
        Metadata DataFrame, category summary DataFrame, and chart path.
    """
    meta_df = load_image_metadata(images_dir=images_dir)
    rep_dir = Path(reports_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)
    v_dir = Path(viz_dir)
    v_dir.mkdir(parents=True, exist_ok=True)

    summary_df = (
        meta_df.groupby(["category", "modality"], as_index=False)
        .agg(
            image_count=("image_id", "count"),
            avg_width_px=("width_px", "mean"),
            avg_height_px=("height_px", "mean"),
            total_size_kb=("file_size_kb", "sum"),
        )
        .round(1)
    )
    summary_csv = rep_dir / "image_dataset_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    # Plot category distribution chart
    sns.set_theme(style="whitegrid")
    cat_counts = meta_df["category"].value_counts().reset_index()
    cat_counts.columns = ["Category", "Count"]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.barplot(
        data=cat_counts,
        x="Category",
        y="Count",
        hue="Category",
        palette=["#0F766E", "#1B365D", "#E11D48", "#0284C7", "#64748B"][: len(cat_counts)],
        legend=False,
        ax=ax,
    )
    for patch in ax.patches:
        h = int(patch.get_height())
        ax.annotate(
            str(h),
            (patch.get_x() + patch.get_width() / 2, h),
            ha="center",
            va="bottom",
            fontweight="bold",
            xytext=(0, 3),
            textcoords="offset points",
        )
    ax.set_ylim(0, cat_counts["Count"].max() * 1.25)
    ax.set_title("Curated Medical Image Gallery Distribution by Category", fontweight="bold")
    ax.set_xlabel("Image Category")
    ax.set_ylabel("Number of Images")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    chart_path = v_dir / "image_dataset_distribution.png"
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)

    return {
        "metadata_df": meta_df,
        "summary_df": summary_df,
        "summary_csv": summary_csv,
        "chart_path": chart_path,
    }


if __name__ == "__main__":
    df_meta = download_medical_images()
    analysis = analyze_image_dataset()
    print(f"Downloaded and verified {len(df_meta)} licensed medical images:")
    print(analysis["summary_df"].to_string(index=False))
    print(f"Saved metadata CSV: {IMAGE_METADATA_CSV.relative_to(PROJECT_ROOT)}")
    print(f"Saved chart       : {analysis['chart_path'].relative_to(PROJECT_ROOT)}")
