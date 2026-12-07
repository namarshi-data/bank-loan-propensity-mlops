"""Explain why this dataset is so easy to separate, using training customers only.

Writes reports/separability.json with:
- the trained model's feature importances,
- acceptance rates by the strongest attributes,
- how well a two-question rule (a depth-2 decision tree) does in the same
  5-fold cross-validation, which shows how little the full model has to learn.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import cross_validate
from sklearn.tree import DecisionTreeClassifier, export_text

from src.config import (
    FEATURE_IMPORTANCE_PLOT_PATH,
    FEATURE_NAMES_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COL,
    TRAIN_DATA_PATH,
)
from src.model_selection import make_folds
from src.utils import ensure_directory


def acceptance_by(train: pd.DataFrame, column: pd.Series | str) -> list[dict]:
    """Acceptance rate and customer count per group."""
    grouped = train.groupby(
        train[column] if isinstance(column, str) else column, observed=True
    )[TARGET_COL].agg(["mean", "size", "sum"])
    return [
        {
            "group": str(group),
            "customers": int(row["size"]),
            "acceptors": int(row["sum"]),
            "acceptance_rate": round(float(row["mean"]), 4),
        }
        for group, row in grouped.iterrows()
    ]


def plot_feature_importance(
    importances: pd.Series, plot_path: str | Path = FEATURE_IMPORTANCE_PLOT_PATH
) -> None:
    """Redraw the README's feature importance chart from the trained model."""
    top = importances.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(top.index, top.values)
    ax.bar_label(bars, labels=[f"{value:.3f}" for value in top.values], padding=3)
    ax.set_xlabel("Feature Importance")
    ax.set_title("Gradient Boosting Feature Importance")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def run_separability_report(
    train_path: str | Path = TRAIN_DATA_PATH,
    model_path: str | Path = MODEL_PATH,
    feature_names_path: str | Path = FEATURE_NAMES_PATH,
    reports_dir: str | Path = REPORTS_DIR,
) -> dict:
    train = pd.read_csv(train_path)
    X, y = train.drop(columns=[TARGET_COL]), train[TARGET_COL]

    model = joblib.load(model_path)
    feature_names = joblib.load(feature_names_path)
    importances = (
        pd.Series(model.feature_importances_, index=feature_names)
        .sort_values(ascending=False)
        .round(4)
    )

    plot_feature_importance(importances)

    rule = DecisionTreeClassifier(max_depth=2, random_state=RANDOM_STATE)
    rule_cv = cross_validate(
        rule,
        X,
        y,
        cv=make_folds(),
        scoring=["precision", "recall", "f1", "roc_auc"],
    )
    rule_text = export_text(rule.fit(X, y), feature_names=list(X.columns))

    spend_bands = pd.cut(
        train["HighestSpend"], bins=[0, 60, 100, 140, train["HighestSpend"].max()]
    )
    report = {
        "data": "training customers only (80% split); the test set is not used",
        "base_acceptance_rate": round(float(y.mean()), 4),
        "feature_importance": importances.to_dict(),
        "acceptance_by_HighestSpend_band": acceptance_by(train, spend_bands),
        "acceptance_by_Level": acceptance_by(train, "Level"),
        "acceptance_by_FixedDepositAccount": acceptance_by(
            train, "FixedDepositAccount"
        ),
        "two_question_rule": {
            "model": "decision tree, max_depth=2, same 5 folds",
            "tree": rule_text,
            **{
                f"cv_{metric}_mean": round(float(rule_cv[f"test_{metric}"].mean()), 4)
                for metric in ["precision", "recall", "f1", "roc_auc"]
            },
        },
    }

    reports_dir = ensure_directory(reports_dir)
    (reports_dir / "separability.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    print(json.dumps(run_separability_report(), indent=2))
