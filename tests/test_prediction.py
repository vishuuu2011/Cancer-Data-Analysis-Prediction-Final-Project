"""
Unit & UI Tests for Prediction Module (`src/prediction.py`) and the WDBC
Streamlit Pages (`06`–`09`) via `st.testing.v1.AppTest`.
"""

from __future__ import annotations

import unittest

from streamlit.testing.v1 import AppTest

from src.data_loader import FEATURE_COLUMNS, PROJECT_ROOT
from src.eda import load_cleaned_dataset
from src.prediction import predict_diagnosis, validate_feature_input
from src.train_models import MODEL_FILENAMES

APP_ENTRYPOINT = str(PROJECT_ROOT / "app" / "streamlit_app.py")


class TestPredictionModule(unittest.TestCase):
    """Verify input validation and real-model predictions."""

    @classmethod
    def setUpClass(cls) -> None:
        cleaned = load_cleaned_dataset()
        cls.benign_sample = cleaned[cleaned["diagnosis"] == "B"][FEATURE_COLUMNS].median().to_dict()
        cls.malignant_sample = cleaned[cleaned["diagnosis"] == "M"][FEATURE_COLUMNS].median().to_dict()

    def test_benign_and_malignant_predictions_across_models(self) -> None:
        """All 3 models should classify median Benign as Benign and median Malignant as Malignant."""
        for model_name in MODEL_FILENAMES:
            b_res = predict_diagnosis(self.benign_sample, model_name=model_name)
            self.assertEqual(b_res["predicted_class"], 0)
            self.assertEqual(b_res["predicted_label"], "Benign")
            self.assertAlmostEqual(b_res["benign_probability"] + b_res["malignant_probability"], 1.0, places=3)

            m_res = predict_diagnosis(self.malignant_sample, model_name=model_name)
            self.assertEqual(m_res["predicted_class"], 1)
            self.assertEqual(m_res["predicted_label"], "Malignant")
            self.assertAlmostEqual(m_res["benign_probability"] + m_res["malignant_probability"], 1.0, places=3)

    def test_validation_rejects_missing_or_nan_features(self) -> None:
        """Invalid inputs must raise ValueError instead of silently failing."""
        incomplete = {"radius_mean": 14.0}
        with self.assertRaises(ValueError):
            validate_feature_input(incomplete)

        nan_sample = self.benign_sample.copy()
        nan_sample["radius_mean"] = float("nan")
        with self.assertRaises(ValueError):
            validate_feature_input(nan_sample)

        with self.assertRaises(ValueError):
            predict_diagnosis(self.benign_sample, model_name="NonExistentModel")


class TestStreamlitWDBCPages(unittest.TestCase):
    """Verify WDBC Streamlit pages (01, 06, 07, 08, 09, 10) load and interact cleanly."""

    def test_dataset_overview_and_preprocessing_page(self) -> None:
        """Filtering diagnosis and switching to preprocessing on Page 6 must work cleanly."""
        at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=20).run()
        at.switch_page("pages/06_Dataset_Overview_and_Preprocessing.py").run()
        at.segmented_control(key="overview_diag_filter").set_value("Malignant (M)").run()
        self.assertFalse(at.exception)
        self.assertTrue(any("212 matching records" in c.value for c in at.caption))

        at.segmented_control(key="wdbc_overview_prep_section").set_value("Data preprocessing").run()
        self.assertFalse(at.exception)
        self.assertGreaterEqual(len(at.metric), 4)

    def test_eda_section_switching(self) -> None:
        """Switching EDA sections on Page 7 must render charts cleanly."""
        at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=20).run()
        at.switch_page("pages/07_EDA_Analysis.py").run()
        for option in ["Histograms & distributions", "Boxplots & outliers", "Correlation heatmap"]:
            at.segmented_control(key="eda_section_selector").set_value(option).run()
            self.assertFalse(at.exception, f"EDA view '{option}' failed: {at.exception}")

    def test_prediction_form_submission_on_ml_page(self) -> None:
        """Switching profiles and submitting the prediction form on Page 8 must return Benign and Malignant results."""
        at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=20).run()
        at.switch_page("pages/08_Machine_Learning.py").run()

        at.form_submit_button[0].click().run()
        self.assertFalse(at.exception)
        self.assertGreaterEqual(len(at.success), 1)
        self.assertIn("Benign", at.success[0].value)

        at.selectbox(key="ml_pred_profile").select("Typical Malignant Sample (Median)").run()
        self.assertGreater(at.session_state["in_radius_mean"], 16.0)
        at.form_submit_button[0].click().run()
        self.assertFalse(at.exception)
        self.assertGreaterEqual(len(at.error), 1)
        self.assertIn("Malignant", at.error[0].value)

    def test_model_evaluation_selector(self) -> None:
        """Selecting each model on Page 9 must update metrics cleanly."""
        at = AppTest.from_file(APP_ENTRYPOINT, default_timeout=20).run()
        at.switch_page("pages/09_Model_Evaluation.py").run()
        for model_name in ["Logistic Regression", "Decision Tree", "Random Forest"]:
            at.segmented_control(key="eval_model_selector").set_value(model_name).run()
            self.assertFalse(at.exception)
            self.assertGreaterEqual(len(at.metric), 5)


if __name__ == "__main__":
    unittest.main()
