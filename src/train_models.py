"""
Machine Learning Training Module for the Cancer Data Analysis Project.

This module trains and compares the three mandatory classification algorithms on
the exact same stratified 80:20 train-test split:
1. Logistic Regression (with median imputation + StandardScaler)
2. Decision Tree Classifier (with median imputation)
3. Random Forest Classifier (with median imputation)

Why each algorithm is used:
- Logistic Regression: Fast, interpretable linear baseline model for binary
  classification; requires feature scaling (`StandardScaler`) because gradient
  optimization and regularization depend on feature magnitudes.
- Decision Tree Classifier: Non-linear, rule-based model that splits features
  using Gini impurity; scale-invariant and easy to interpret.
- Random Forest Classifier: Ensemble of multiple Decision Trees trained on
  bootstrap samples; reduces overfitting and improves generalization.

Data Leakage Prevention:
- All preprocessing (`SimpleImputer`, `StandardScaler`) is wrapped inside each
  model's Scikit-learn `Pipeline`, so cross-validation (`StratifiedKFold`) fits
  transformers strictly inside each training fold.
- Lightweight `GridSearchCV` selects reasonable hyperparameters on `X_train`
  only, never touching `X_test`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.data_loader import FEATURE_COLUMNS, PROJECT_ROOT
from src.preprocessing import MODELS_DIR, PROCESSED_DATA_DIR, run_preprocessing

MODEL_FILENAMES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
}


def load_train_test_splits(
    processed_dir: Path | str = PROCESSED_DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Load the saved unscaled train and test CSV splits.

    Runs preprocessing automatically if the processed files do not exist yet.

    Parameters
    ----------
    processed_dir : Path or str, default=PROCESSED_DATA_DIR
        Directory containing `train_data.csv` and `test_data.csv`.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]
        `(X_train, X_test, y_train, y_test)`
    """
    proc_path = Path(processed_dir)
    train_path = proc_path / "train_data.csv"
    test_path = proc_path / "test_data.csv"

    if not train_path.exists() or not test_path.exists():
        run_preprocessing()

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df[FEATURE_COLUMNS].copy()
    y_train = train_df["target"].astype("int64").copy()
    X_test = test_df[FEATURE_COLUMNS].copy()
    y_test = test_df["target"].astype("int64").copy()

    return X_train, X_test, y_train, y_test


def get_model_specs(random_state: int = 42) -> dict[str, dict[str, Any]]:
    """
    Define pipelines and lightweight hyperparameter grids for the 3 models.

    Parameters
    ----------
    random_state : int, default=42
        Random seed ensuring reproducible training.

    Returns
    -------
    dict[str, dict[str, Any]]
        Mapping from display model name to pipeline, param_grid, and filename.
    """
    return {
        "Logistic Regression": {
            "pipeline": Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "classifier",
                        LogisticRegression(max_iter=1000, random_state=random_state),
                    ),
                ]
            ),
            "param_grid": {
                "classifier__C": [0.1, 1.0, 10.0],
            },
            "filename": MODEL_FILENAMES["Logistic Regression"],
        },
        "Decision Tree": {
            "pipeline": Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "classifier",
                        DecisionTreeClassifier(random_state=random_state),
                    ),
                ]
            ),
            "param_grid": {
                "classifier__max_depth": [3, 5, 7, None],
                "classifier__min_samples_split": [2, 5, 10],
            },
            "filename": MODEL_FILENAMES["Decision Tree"],
        },
        "Random Forest": {
            "pipeline": Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "classifier",
                        RandomForestClassifier(random_state=random_state),
                    ),
                ]
            ),
            "param_grid": {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [5, 10, None],
            },
            "filename": MODEL_FILENAMES["Random Forest"],
        },
    }


def train_all_models(
    processed_dir: Path | str = PROCESSED_DATA_DIR,
    models_dir: Path | str = MODELS_DIR,
    random_state: int = 42,
) -> tuple[dict[str, Pipeline], pd.DataFrame]:
    """
    Train, tune (5-fold Stratified CV), save, and summarize all three models.

    Parameters
    ----------
    processed_dir : Path or str, default=PROCESSED_DATA_DIR
        Directory holding train/test CSV datasets.
    models_dir : Path or str, default=MODELS_DIR
        Directory where `.joblib` trained models will be saved.
    random_state : int, default=42
        Random seed for CV splitting and model estimators.

    Returns
    -------
    tuple[dict[str, Pipeline], pd.DataFrame]
        - Dictionary mapping model names to fitted best Pipeline estimators.
        - DataFrame summarizing CV accuracy, train/test accuracy, and best params.
    """
    X_train, X_test, y_train, y_test = load_train_test_splits(processed_dir=processed_dir)
    out_models_dir = Path(models_dir)
    out_models_dir.mkdir(parents=True, exist_ok=True)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    specs = get_model_specs(random_state=random_state)

    trained_models: dict[str, Pipeline] = {}
    summary_rows: list[dict[str, Any]] = []

    for model_name, spec in specs.items():
        grid_search = GridSearchCV(
            estimator=spec["pipeline"],
            param_grid=spec["param_grid"],
            cv=cv,
            scoring="accuracy",
            n_jobs=1,
        )
        grid_search.fit(X_train, y_train)

        best_model: Pipeline = grid_search.best_estimator_
        model_path = out_models_dir / spec["filename"]
        joblib.dump(best_model, model_path)
        trained_models[model_name] = best_model

        train_acc = accuracy_score(y_train, best_model.predict(X_train))
        test_acc = accuracy_score(y_test, best_model.predict(X_test))

        # Clean parameter names for display (strip 'classifier__' prefix)
        clean_params = {
            k.replace("classifier__", ""): v
            for k, v in grid_search.best_params_.items()
        }

        summary_rows.append(
            {
                "Model": model_name,
                "CV_Accuracy": round(float(grid_search.best_score_), 4),
                "Train_Accuracy": round(float(train_acc), 4),
                "Test_Accuracy": round(float(test_acc), 4),
                "Best_Parameters": str(clean_params),
                "Model_File": str(model_path.relative_to(PROJECT_ROOT)),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    return trained_models, summary_df


if __name__ == "__main__":
    models_dict, comparison_df = train_all_models()
    print("=" * 70)
    print("SECTION 4: MACHINE LEARNING TRAINING SUMMARY")
    print("=" * 70)
    print(comparison_df.to_string(index=False))
