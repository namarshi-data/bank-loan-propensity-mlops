"""Train, evaluate, select, and save the final loan propensity model."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    DEFAULT_CLASSIFICATION_THRESHOLD,
    FEATURE_NAMES_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COL,
    TEST_DATA_PATH,
    THRESHOLD_PATH,
    TRAIN_DATA_PATH,
)
from src.evaluate_model import evaluate_classifier
from src.model_selection import score_test_set_once, select_model_and_threshold
from src.utils import ensure_directory


def load_train_test_data(
    train_path: str | Path = TRAIN_DATA_PATH,
    test_path: str | Path = TEST_DATA_PATH,
    target_col: str = TARGET_COL,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load prepared train and test datasets."""
    train_path = Path(train_path)
    test_path = Path(test_path)

    if not train_path.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {train_path}. "
            "Run python -m src.feature_engineering first."
        )
    if not test_path.exists():
        raise FileNotFoundError(
            f"Testing dataset not found: {test_path}. "
            "Run python -m src.feature_engineering first."
        )

    train_data = pd.read_csv(train_path)
    test_data = pd.read_csv(test_path)

    X_train = train_data.drop(columns=[target_col])
    y_train = train_data[target_col].astype(int)
    X_test = test_data.drop(columns=[target_col])
    y_test = test_data[target_col].astype(int)

    return X_train, X_test, y_train, y_test


def get_candidate_models(random_state: int = RANDOM_STATE) -> dict[str, object]:
    """Return baseline and challenger models used during development."""
    return {
        "Dummy Classifier": DummyClassifier(
            strategy="most_frequent",
            random_state=random_state,
        ),
        "Logistic Regression": SklearnPipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, random_state=random_state)),
            ]
        ),
        "Weighted Logistic Regression": SklearnPipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=20,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=10,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        ),
        "Gradient Boosting": build_final_model(random_state=random_state),
    }


def build_final_model(random_state: int = RANDOM_STATE) -> GradientBoostingClassifier:
    """Create the v1.0.0 champion settings, kept for notebook 05."""
    return GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.10,
        max_depth=3,
        random_state=random_state,
    )


def train_and_evaluate_candidates(
    X_train,
    X_test,
    y_train,
    y_test,
    threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Train candidate models and score them on the test set (v1.0.0 method).

    Kept so notebook 05 still runs. Comparing models on the test set is what made
    the v1.0.0 figures optimistic; the pipeline now uses
    ``src.model_selection.select_model_and_threshold`` instead.
    """
    results: list[dict] = []
    fitted_models: dict[str, object] = {}

    for model_name, model in get_candidate_models().items():
        model.fit(X_train, y_train)
        fitted_models[model_name] = model

        results.append(
            evaluate_classifier(
                model,
                X_train,
                X_test,
                y_train,
                y_test,
                model_name,
                threshold=threshold,
            )
        )

    comparison = pd.DataFrame(results).sort_values(
        ["F1 Score", "ROC-AUC"],
        ascending=False,
    )
    return comparison, fitted_models


def save_artifacts(
    model,
    feature_names: list[str],
    threshold: float,
    model_path: str | Path = MODEL_PATH,
    feature_names_path: str | Path = FEATURE_NAMES_PATH,
    threshold_path: str | Path = THRESHOLD_PATH,
) -> None:
    """Save model, feature names, and selected classification threshold."""
    model_path = Path(model_path)
    feature_names_path = Path(feature_names_path)
    threshold_path = Path(threshold_path)

    ensure_directory(model_path.parent)
    ensure_directory(feature_names_path.parent)
    ensure_directory(threshold_path.parent)

    joblib.dump(model, model_path)
    joblib.dump(feature_names, feature_names_path)
    joblib.dump(float(threshold), threshold_path)


def write_reports(selection: dict, test_metrics: dict, reports_dir: str | Path = REPORTS_DIR) -> Path:
    """Save every figure the README quotes, so each one traces to script output."""
    reports_dir = ensure_directory(reports_dir)

    comparison = selection["comparison"].round(4)
    comparison.to_csv(reports_dir / "cv_model_comparison.csv", index=False)
    selection["fold_metrics"].round(4).to_csv(
        reports_dir / "cv_fold_metrics.csv", index=False
    )
    selection["threshold_table"].round(4).to_csv(
        reports_dir / "oof_threshold_scan.csv", index=False
    )

    fold_table = selection["fold_metrics"]
    cv_summary: dict[str, float] = {}
    for metric in ["precision", "recall", "f1", "roc_auc", "pr_auc"]:
        cv_summary[f"{metric}_mean"] = round(float(fold_table[metric].mean()), 4)
        cv_summary[f"{metric}_std"] = round(float(fold_table[metric].std(ddof=0)), 4)
    test_summary = {
        key: round(value, 4) if isinstance(value, float) else value
        for key, value in test_metrics.items()
    }
    results = {
        "selected_model": selection["model_name"],
        "selection_metric": "cross-validated PR-AUC (average precision)",
        "cv_folds": len(fold_table),
        "threshold": selection["threshold"],
        "threshold_rule": "maximises F1 on out-of-fold training predictions",
        "train_customers": int(selection["n_train"]),
        "train_acceptors": int(selection["n_train_positive"]),
        "test_customers": int(selection["n_test"]),
        "test_acceptors": int(selection["n_test_positive"]),
        "cv_at_selected_threshold": cv_summary,
        "test_set_scored_once": test_summary,
    }
    (reports_dir / "results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    return reports_dir


def train_final_model(
    train_path: str | Path = TRAIN_DATA_PATH,
    test_path: str | Path = TEST_DATA_PATH,
    save_model: bool = True,
    reports_dir: str | Path | None = REPORTS_DIR,
    candidates: dict[str, object] | None = None,
):
    """Choose the model and threshold on training data, then score the test set once.

    Every choice (model family, settings, threshold) is made with stratified 5-fold
    cross-validation on the training set. The test set is read only for the final
    scoring call, after those choices are fixed.
    """
    X_train, X_test, y_train, y_test = load_train_test_data(train_path, test_path)

    selection = select_model_and_threshold(X_train, y_train, candidates=candidates)

    # The one and only look at the test set.
    test_metrics = score_test_set_once(
        selection["model"], selection["threshold"], X_test, y_test
    )

    selection.update(
        n_train=len(y_train),
        n_train_positive=int(y_train.sum()),
        n_test=len(y_test),
        n_test_positive=int(y_test.sum()),
    )
    if reports_dir is not None:
        write_reports(selection, test_metrics, reports_dir)

    if save_model:
        save_artifacts(selection["model"], X_train.columns.tolist(), selection["threshold"])

    metrics = {
        "Model": selection["model_name"],
        "Threshold": selection["threshold"],
        **{f"cv_oof_{key}": value for key, value in selection["oof_metrics"].items()},
        **{f"test_{k}": v for k, v in test_metrics.items()},
    }
    return selection["model"], metrics, selection["threshold_table"]

if __name__ == "__main__":
    model, final_metrics, _ = train_final_model()
    print("\nFinal model metrics:")
    print(pd.DataFrame([final_metrics]))
    print(f"\nModel saved to: {MODEL_PATH}")
