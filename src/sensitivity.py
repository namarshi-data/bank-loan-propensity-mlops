"""Leakage sensitivity check for FixedDepositAccount, on training customers only.

The data doesn't say when FixedDepositAccount was recorded. If customers opened
a fixed deposit together with the loan, the column would leak the outcome. This
check re-runs the champion's cross-validation without the column and without the
two engineered features built from it, and writes
reports/sensitivity_fixed_deposit.json. The test set is not used, so it is
still scored only once, by the main pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.base import clone

from src.config import REPORTS_DIR, TARGET_COL, TRAIN_DATA_PATH
from src.evaluate_model import find_best_threshold
from src.model_selection import (
    get_candidate_grid,
    make_folds,
    out_of_fold_scores,
    per_fold_metrics,
)
from src.utils import ensure_directory

# FixedDepositAccount and the engineered features that contain it.
FIXED_DEPOSIT_FEATURES = [
    "FixedDepositAccount",
    "RelationshipProductCount",
    "ValueSegmentScore",
]

METRICS = ["precision", "recall", "f1", "roc_auc", "pr_auc"]


def cross_validated_summary(model, X, y, folds) -> dict:
    """CV metrics with the threshold chosen on out-of-fold scores, as in the pipeline."""
    oof = out_of_fold_scores(model, X, y, folds)
    threshold, _ = find_best_threshold(y_true=y, y_score=oof, metric="f1")
    fold_table = per_fold_metrics(y, oof, folds, X, threshold)
    summary = {"threshold": float(threshold), "features": int(X.shape[1])}
    for metric in METRICS:
        summary[f"{metric}_mean"] = round(float(fold_table[metric].mean()), 4)
        summary[f"{metric}_std"] = round(float(fold_table[metric].std(ddof=0)), 4)
    return summary


def run_fixed_deposit_sensitivity(
    model_name: str,
    train_path: str | Path = TRAIN_DATA_PATH,
    reports_dir: str | Path = REPORTS_DIR,
) -> dict:
    train = pd.read_csv(train_path)
    X, y = train.drop(columns=[TARGET_COL]), train[TARGET_COL]
    model = clone(get_candidate_grid()[model_name])
    folds = make_folds()

    with_column = cross_validated_summary(model, X, y, folds)
    without_column = cross_validated_summary(
        model, X.drop(columns=FIXED_DEPOSIT_FEATURES), y, folds
    )
    report = {
        "data": "training customers only (80% split); the test set is not used",
        "model": model_name,
        "dropped_features": FIXED_DEPOSIT_FEATURES,
        "with_fixed_deposit": with_column,
        "without_fixed_deposit": without_column,
        "f1_change": round(without_column["f1_mean"] - with_column["f1_mean"], 4),
        "pr_auc_change": round(
            without_column["pr_auc_mean"] - with_column["pr_auc_mean"], 4
        ),
    }

    reports_dir = ensure_directory(reports_dir)
    (reports_dir / "sensitivity_fixed_deposit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    selected = json.loads((REPORTS_DIR / "results.json").read_text(encoding="utf-8"))
    print(
        json.dumps(run_fixed_deposit_sensitivity(selected["selected_model"]), indent=2)
    )
