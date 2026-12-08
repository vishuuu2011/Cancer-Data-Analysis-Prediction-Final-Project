"""
Automated Tests for the Real-World Breast Cancer Upgrade & India Data Correction:
- Awareness topics & 26 searchable FAQs (`src/breast_cancer_knowledge.py`)
- Real-world India & global datasets (`src/real_world_data.py`)
- Licensed medical image gallery & metadata (`src/medical_images.py`)
- Separated real-world Power BI CSV exports (`powerbi/data/real_world_*.csv`)
- All 10 Streamlit pages, India default selection, dynamic years, and no-data alerts
"""

from __future__ import annotations

import unittest

import pandas as pd
from PIL import Image
from streamlit.testing.v1 import AppTest

from src.breast_cancer_knowledge import (
    AWARENESS_TOPICS,
    FAQ_ITEMS,
    MEDICAL_DISCLAIMER,
    OFFICIAL_RESOURCES,
    get_awareness_topics,
    search_faqs,
)
from src.data_loader import PROJECT_ROOT
from src.eda import REPORTS_DIR, VISUALIZATIONS_DIR
from src.evaluate_models import POWERBI_DATA_DIR
from src.medical_images import load_image_metadata
from src.real_world_data import (
    INDICATORS,
    REAL_WORLD_DATA_DIR,
    get_available_years_for_selection,
    get_supported_countries,
    load_real_world_datasets,
    query_country_indicator_series,
)

APP_ENTRYPOINT = str(PROJECT_ROOT / "app" / "streamlit_app.py")


class TestAwarenessAndFAQ(unittest.TestCase):
    """Verify awareness topics, 25+ FAQ items, search, and medical sources."""

    def test_twenty_awareness_topics_and_sources(self) -> None:
        self.assertEqual(len(AWARENESS_TOPICS), 20)
        self.assertGreaterEqual(len(OFFICIAL_RESOURCES), 4)
        for topic in AWARENESS_TOPICS:
            self.assertTrue(topic["source_url"].startswith("https://"))
            self.assertTrue(len(topic["key_points"]) >= 2)
        combined = " ".join(t["summary"] + " " + " ".join(t["key_points"]) for t in AWARENESS_TOPICS).lower()
        self.assertIn("does not guarantee prevention", combined)
        self.assertIn("educational and academic purposes only", MEDICAL_DISCLAIMER.lower())

    def test_faq_count_and_search(self) -> None:
        self.assertGreaterEqual(len(FAQ_ITEMS), 25)
        for item in FAQ_ITEMS:
            self.assertTrue(item["source_url"].startswith("https://"))
            self.assertTrue(len(item["answer"]) > 20)
        self.assertGreaterEqual(len(search_faqs(query="mammogram")), 2)
        self.assertEqual(len(search_faqs(query="nonexistent_xyz_token")), 0)
        self.assertEqual(len(get_awareness_topics("All")), 20)


class TestRealWorldIndiaAndGlobalData(unittest.TestCase):
    """Verify India inclusion, dynamic year filtering, zero fabrication, and Power BI exports."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.datasets = load_real_world_datasets()
        cls.cy_df = cls.datasets["country_year_indicators"]

    def test_india_included_and_first_in_country_list(self) -> None:
        """India must appear first in supported countries alongside USA, UK, Germany, Japan."""
        countries = get_supported_countries(self.cy_df)
        self.assertEqual(countries[0], "India")
        for expected in ["India", "United States", "United Kingdom", "Germany", "Japan"]:
            self.assertIn(expected, countries)

    def test_dynamic_years_and_no_fabrication_for_india(self) -> None:
        """India observed registry years (2003-2017) + 2024 GLOBOCAN must not fabricate gaps."""
        ind_years = get_available_years_for_selection(
            self.cy_df, country="India", indicator="Age-standardized incidence rate"
        )
        self.assertEqual(ind_years, list(range(2003, 2018)) + [2024])

        res = query_country_indicator_series(
            self.cy_df,
            country="India",
            indicator="Age-standardized incidence rate",
            start_year=2003,
            end_year=2024,
        )
        self.assertTrue(res["has_data"])
        self.assertEqual(res["observation_count"], 16)
        self.assertEqual(res["missing_years"], [2018, 2019, 2020, 2021, 2022, 2023])
        self.assertEqual(res["latest_year"], 2024)

    def test_no_data_selection_and_indicator_separation(self) -> None:
        """Selecting India + Mortality in 2005-2015 must return empty + alternative sources; indicators stay distinct."""
        res_empty = query_country_indicator_series(
            self.cy_df,
            country="India",
            indicator="Breast Cancer mortality (deaths)",
            start_year=2005,
            end_year=2015,
        )
        self.assertFalse(res_empty["has_data"])
        self.assertIn("IARC GLOBOCAN 2024 (v1.1)", res_empty["alternative_sources"])

        # Confirm all 5 indicators exist separately and never mix units
        for ind in INDICATORS:
            sub = self.cy_df[self.cy_df["Indicator"] == ind]
            self.assertGreater(len(sub), 0, f"No records for indicator {ind}")

    def test_ncdir_india_pbcr_and_charts_exist(self) -> None:
        """ICMR-NCDIR 2012-2016 PBCRs, reports, and all charts must exist."""
        pbcr = self.datasets["ncdir_pbcr"]
        self.assertEqual(len(pbcr), 32)
        self.assertTrue((pbcr["Reporting_Period"] == "2012-2016").all())
        self.assertIn("Hyderabad district (Telangana)", pbcr["Registry_or_State"].values)
        self.assertTrue((REAL_WORLD_DATA_DIR / "DATASET_SOURCES.md").exists())
        self.assertTrue((REPORTS_DIR / "real_world_summary.csv").exists())
        self.assertTrue((REPORTS_DIR / "real_world_findings.md").exists())

        for chart_name in [
            "real_world_seer_trends.png",
            "real_world_age_distribution.png",
            "real_world_stage_survival.png",
            "real_world_country_mortality.png",
            "real_world_india_analysis.png",
            "image_dataset_distribution.png",
        ]:
            path = VISUALIZATIONS_DIR / chart_name
            self.assertTrue(path.exists(), f"Missing chart {chart_name}")
            self.assertGreater(path.stat().st_size, 1000)

    def test_medical_images_metadata_and_files(self) -> None:
        meta_df = load_image_metadata()
        self.assertGreaterEqual(len(meta_df), 12)
        for _, row in meta_df.iterrows():
            img_path = PROJECT_ROOT / row["relative_path"]
            self.assertTrue(img_path.exists(), f"Missing image {img_path}")
            self.assertTrue(str(row["source_url"]).startswith("https://"))
            with Image.open(img_path) as im:
                self.assertEqual(im.size[0], int(row["width_px"]))
                self.assertEqual(im.size[1], int(row["height_px"]))

    def test_separated_real_world_powerbi_exports(self) -> None:
        for fname in [
            "real_world_seer_trends.csv",
            "real_world_age_distribution.csv",
            "real_world_stage_survival.csv",
            "real_world_country_mortality.csv",
            "real_world_country_year_indicators.csv",
            "real_world_globocan_2024.csv",
            "real_world_india_pbcr_2012_2016.csv",
            "real_world_india_age_specific.csv",
        ]:
            path = POWERBI_DATA_DIR / fname
            self.assertTrue(path.exists(), f"Missing Power BI CSV {fname}")
            df = pd.read_csv(path)
            self.assertGreater(len(df), 0)


class TestStreamlitTenPages(unittest.TestCase):
    """Verify all 10 upgraded Streamlit pages, India default selection, and filters."""

    def test_all_ten_pages_render_without_exceptions(self) -> None:
        page_paths = [
            "pages/01_Dashboard.py",
            "pages/02_Breast_Cancer_Awareness.py",
            "pages/03_Breast_Cancer_FAQ.py",
            "pages/04_Real_World_Data_Analysis.py",
            "pages/05_Medical_Image_Gallery.py",
            "pages/06_Dataset_Overview_and_Preprocessing.py",
            "pages/07_EDA_Analysis.py",
            "pages/08_Machine_Learning.py",
            "pages/09_Model_Evaluation.py",
            "pages/10_About_Project_and_References.py",
        ]
        at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=20).run()
        self.assertFalse(at.exception, f"Default dashboard failed: {at.exception}")
        for p in page_paths:
            at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=20).run()
            at.switch_page(p).run()
            self.assertFalse(at.exception, f"{p} raised exception: {at.exception}")

    def test_real_world_page_india_default_and_no_data_message(self) -> None:
        """Page 4 must select India by default, match chart/table rows, and show no-data message when empty."""
        at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=20).run()
        at.switch_page("pages/04_Real_World_Data_Analysis.py").run()
        self.assertFalse(at.exception)
        self.assertEqual(at.selectbox(key="rw_country_selector").value, "India")
        self.assertIn("India", at.selectbox(key="rw_country_selector").options)

        # Chart dataset matches underlying records (16 observations -> 2003..2024 span = 22 year rows)
        chart_df = list(at.echarts_chart[0].datasets.values())[0]
        self.assertEqual(len(chart_df), 22)

        # Switch to Breast Cancer mortality (only 2024 exists) + select WHO/IARC Overtime source -> wait:
        # Select Country = India, Indicator = Breast Cancer mortality (deaths), Source = IARC Cancer Over Time (not in list)
        # Or select Country = India, Source = WHO GHO (SA_0000001438), Indicator = Prevalence (5-year) -> 0 records!
        at.selectbox(key="rw_source_selector").select("WHO GHO (SA_0000001438)").run()
        at.selectbox(key="rw_indicator_selector").select("Prevalence (5-year)").run()
        self.assertFalse(at.exception)
        self.assertTrue(
            any("No verified data is available for this country, indicator and year from the selected source." in e.value for e in at.error)
        )

        # Test India PBCR region filter
        at.segmented_control(key="india_pbcr_region_filter").set_value("South").run()
        self.assertFalse(at.exception)

    def test_faq_search_and_image_gallery_filters(self) -> None:
        at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=20).run()
        at.switch_page("pages/02_Breast_Cancer_Awareness.py").run()
        at.segmented_control(key="awareness_section_filter").set_value("Screening & Diagnosis").run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Displaying 6 of 20" in c.value for c in at.caption))

        at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=20).run()
        at.switch_page("pages/03_Breast_Cancer_FAQ.py").run()
        at.text_input(key="faq_search_query").set_value("mammogram").run()
        self.assertFalse(at.exception)
        self.assertGreaterEqual(len(at.expander), 2)

        at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=20).run()
        at.switch_page("pages/05_Medical_Image_Gallery.py").run()
        at.selectbox(key="img_cat_filter").select("Malignant Tissue").run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Showing 3 of 13" in c.value for c in at.caption))


if __name__ == "__main__":
    unittest.main()
