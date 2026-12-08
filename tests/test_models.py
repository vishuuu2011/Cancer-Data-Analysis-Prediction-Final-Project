"""
Unit & Integration Tests for Sections 4, 5, and 6:
- Machine Learning training, loading, reproducibility (`src/train_models.py`)
- Model Evaluation metrics & reports (`src/evaluate_models.py`)
- Power BI CSV exports, DAX measures, and dashboard guide (`powerbi/`)
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from src.data_loader import PROJECT_ROOT
from src.eda import REPORTS_DIR, VISUALIZATIONS_DIR
from src.evaluate_models import POWERBI_DATA_DIR, run_evaluation
from src.prediction import load_trained_model
from src.train_models import MODEL_FILENAMES, load_train_test_splits


class TestModelsEvaluationAndPowerBI(unittest.TestCase):
    """Verify trained models, evaluation reports, visualizations, and Power BI exports."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = load_train_test_splits()
        cls.eval_out = run_evaluation()

    def test_all_three_models_saved_and_predict_valid_classes(self) -> None:
        """All 3 Joblib models must exist, load, and predict only binary classes {0, 1}."""
        for model_name in MODEL_FILENAMES:
            model = load_trained_model(model_name)
            preds = model.predict(self.X_test)
            self.assertEqual(len(preds), len(self.y_test))
            self.assertTrue(set(np.unique(preds)).issubset({0, 1}))
            # Verify predictions are deterministic across repeated calls
            preds_repeat = model.predict(self.X_test)
            self.assertTrue(np.array_equal(preds, preds_repeat))

    def test_evaluation_metrics_match_actual_predictions(self) -> None:
        """Saved comparison metrics must exactly match metrics computed from model.predict()."""
        comp_df = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
        self.assertEqual(set(comp_df["Model"]), set(MODEL_FILENAMES.keys()))

        for _, row in comp_df.iterrows():
            model = load_trained_model(row["Model"])
            y_pred = model.predict(self.X_test)
            tn, fp, fn, tp = [int(v) for v in confusion_matrix(self.y_test, y_pred, labels=[0, 1]).ravel()]

            self.assertAlmostEqual(row["Accuracy"], round(float(accuracy_score(self.y_test, y_pred)), 4), places=4)
            self.assertAlmostEqual(row["Precision"], round(float(precision_score(self.y_test, y_pred)), 4), places=4)
            self.assertAlmostEqual(row["Recall"], round(float(recall_score(self.y_test, y_pred)), 4), places=4)
            self.assertAlmostEqual(row["F1_Score"], round(float(f1_score(self.y_test, y_pred)), 4), places=4)
            self.assertEqual(int(row["TN"]), tn)
            self.assertEqual(int(row["FP"]), fp)
            self.assertEqual(int(row["FN"]), fn)
            self.assertEqual(int(row["TP"]), tp)
            self.assertGreater(row["Accuracy"], 0.90)

    def test_reports_and_visualizations_exist(self) -> None:
        """Mandatory CSVs, Markdown report, and PNG visualizations must exist."""
        for rep in ["eda_summary.csv", "model_comparison.csv", "classification_report.csv", "project_report.md"]:
            self.assertTrue((REPORTS_DIR / rep).exists(), f"Missing report {rep}")

        expected_charts = [
            "diagnosis_distribution.png",
            "mean_feature_comparison.png",
            "feature_histograms.png",
            "feature_boxplots_outliers.png",
            "correlation_heatmap.png",
            "confusion_matrices.png",
            "roc_auc_comparison.png",
            "model_comparison.png",
        ]
        for img in expected_charts:
            path = VISUALIZATIONS_DIR / img
            self.assertTrue(path.exists(), f"Missing visualization {img}")
            self.assertGreater(path.stat().st_size, 1000)

    def test_powerbi_exports_and_docs_valid(self) -> None:
        """Power BI CSVs must exist with expected row counts and zero missing values."""
        expected_csvs = {
            "wdbc_cases.csv": (569, ["case_id", "diagnosis", "diagnosis_label", "target", "split_group", "radius_size_group"]),
            "feature_summary.csv": (30, ["feature", "feature_group", "base_feature", "benign_mean", "malignant_mean", "correlation_with_target"]),
            "model_performance.csv": (3, ["Model", "Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC", "TN", "FP", "FN", "TP"]),
            "test_predictions.csv": (342, ["test_row_id", "Model", "Actual_Class", "Predicted_Class", "Malignant_Probability", "Outcome_Type"]),
            "confusion_matrix_long.csv": (12, ["Model", "Actual_Label", "Predicted_Label", "Outcome_Type", "Case_Count"]),
        }
        for filename, (expected_rows, required_cols) in expected_csvs.items():
            csv_path = POWERBI_DATA_DIR / filename
            self.assertTrue(csv_path.exists(), f"Missing Power BI CSV: {filename}")
            df = pd.read_csv(csv_path)
            self.assertEqual(len(df), expected_rows)
            self.assertEqual(int(df.isnull().sum().sum()), 0)
            for col in required_cols:
                self.assertIn(col, df.columns)

        dax_path = PROJECT_ROOT / "powerbi" / "measures.dax"
        guide_path = PROJECT_ROOT / "powerbi" / "dashboard_guide.md"
        self.assertTrue(dax_path.exists())
        self.assertTrue(guide_path.exists())
        self.assertIn("Total Cases", dax_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
