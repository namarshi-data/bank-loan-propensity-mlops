"""Honest model selection: every choice is made on the training data only.

1. Each candidate model and setting is scored with stratified 5-fold
   cross-validation on the training set, ranked by PR-AUC (average precision),
   which suits a target where only about 1 in 10 customers accepts.
2. The decision threshold is chosen on out-of-fold predictions of the winner:
   each training customer is scored by a model that never saw them.
3. The winner is refit on the whole training set. The test set is scored once,
   by ``score_test_set_once``, after every choice above is fixed.
"""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import CV_FOLDS, RANDOM_STATE
from src.evaluate_model import find_best_threshold, predict_with_threshold

SELECTION_METRIC = "pr_auc"


def _logistic(class_weight=None, random_state: int = RANDOM_STATE):
    return SklearnPipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=1000,
                    class_weight=class_weight,
                    random_state=random_state,
                ),
            ),
        ]
    )


def get_candidate_grid(random_state: int = RANDOM_STATE) -> dict[str, object]:
    """Return every model and setting compared in cross-validation.

    The seven original model families are kept, and the three tree models get a
    small grid of settings around their original values.
    """
    candidates: dict[str, object] = {
        "Dummy (always no)": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": _logistic(random_state=random_state),
        "Logistic regression, class-weighted": _logistic(
            class_weight="balanced", random_state=random_state
        ),
        "Naive Bayes": GaussianNB(),
    }

    for max_depth, min_samples_leaf in product([4, 6, 8], [10, 20]):
        candidates[
            f"Decision tree (max_depth={max_depth}, min_samples_leaf={min_samples_leaf})"
        ] = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )

    for max_depth, min_samples_leaf in product([6, 8, None], [1, 5, 10]):
        candidates[
            f"Random forest (max_depth={max_depth}, min_samples_leaf={min_samples_leaf})"
        ] = RandomForestClassifier(
            n_estimators=300,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        )

    for n_estimators, learning_rate, max_depth in product(
        [100, 200, 300], [0.05, 0.10], [2, 3, 4]
    ):
        candidates[
            "Gradient boosting "
            f"(n_estimators={n_estimators}, learning_rate={learning_rate}, "
            f"max_depth={max_depth})"
        ] = GradientBoostingClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=random_state,
        )

    return candidates


def make_folds(n_splits: int = CV_FOLDS, random_state: int = RANDOM_STATE):
    """Stratified folds shared by every candidate, so they are compared fairly."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def threshold_metrics(y_true, y_score, threshold: float) -> dict[str, float]:
    """Precision, recall, F1, ROC-AUC and PR-AUC at one decision threshold."""
    y_pred = predict_with_threshold(y_score, threshold)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
    }


def out_of_fold_scores(model, X_train, y_train, folds) -> np.ndarray:
    """Score each training customer with a model fitted on the other folds."""
    return cross_val_predict(
        clone(model), X_train, y_train, cv=folds, method="predict_proba"
    )[:, 1]


def per_fold_metrics(
    y_train, oof_scores, folds, X_train, threshold: float
) -> pd.DataFrame:
    """Metrics on each validation fold, from out-of-fold scores."""
    y_array = np.asarray(y_train)
    rows = []
    for fold, (_, valid_idx) in enumerate(folds.split(X_train, y_array), start=1):
        metrics = threshold_metrics(
            y_array[valid_idx], oof_scores[valid_idx], threshold
        )
        metrics["fold"] = fold
        rows.append(metrics)
    return pd.DataFrame(rows)


def compare_candidates(
    X_train,
    y_train,
    candidates: dict[str, object] | None = None,
    folds=None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Cross-validate every candidate on the training data.

    Returns one row per candidate (mean and standard deviation over folds, with
    F1 at the default 0.50 cut-off) and each candidate's out-of-fold scores.
    """
    candidates = candidates if candidates is not None else get_candidate_grid()
    folds = folds if folds is not None else make_folds()

    rows = []
    oof_by_candidate: dict[str, np.ndarray] = {}
    for name, model in candidates.items():
        oof = out_of_fold_scores(model, X_train, y_train, folds)
        oof_by_candidate[name] = oof
        fold_table = per_fold_metrics(y_train, oof, folds, X_train, threshold=0.50)
        row = {"candidate": name}
        for metric in ["pr_auc", "roc_auc", "f1", "precision", "recall"]:
            row[f"cv_{metric}_mean"] = float(fold_table[metric].mean())
            row[f"cv_{metric}_std"] = float(fold_table[metric].std(ddof=0))
        rows.append(row)

    comparison = (
        pd.DataFrame(rows)
        .sort_values(
            [f"cv_{SELECTION_METRIC}_mean", "cv_roc_auc_mean"], ascending=False
        )
        .reset_index(drop=True)
    )
    return comparison, oof_by_candidate


def select_model_and_threshold(
    X_train,
    y_train,
    candidates: dict[str, object] | None = None,
    folds=None,
) -> dict:
    """Make every modelling choice from the training data alone.

    This function never receives the test set.
    """
    candidates = candidates if candidates is not None else get_candidate_grid()
    folds = folds if folds is not None else make_folds()

    comparison, oof_by_candidate = compare_candidates(
        X_train, y_train, candidates, folds
    )
    best_name = comparison.loc[0, "candidate"]
    best_oof = oof_by_candidate[best_name]

    threshold, threshold_table = find_best_threshold(
        y_true=y_train, y_score=best_oof, metric="f1"
    )
    fold_table = per_fold_metrics(y_train, best_oof, folds, X_train, threshold)

    final_model = clone(candidates[best_name]).fit(X_train, y_train)

    return {
        "model_name": best_name,
        "model": final_model,
        "threshold": float(threshold),
        "comparison": comparison,
        "threshold_table": threshold_table,
        "fold_metrics": fold_table,
        "oof_metrics": threshold_metrics(y_train, best_oof, threshold),
    }


def score_test_set_once(model, threshold: float, X_test, y_test) -> dict[str, float]:
    """Score the untouched test set with the already-chosen model and threshold."""
    scores = model.predict_proba(X_test)[:, 1]
    return threshold_metrics(y_test, scores, threshold)
