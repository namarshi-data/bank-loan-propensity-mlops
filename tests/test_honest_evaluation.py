"""Tests for the train/test split and for keeping the test set out of every choice."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.config import BASE_MODEL_FEATURES, TARGET_COL, TEST_SIZE
from src.feature_engineering import run_feature_engineering, split_cleaned_customers
from src.model_selection import score_test_set_once, select_model_and_threshold
from src.train_model import train_final_model


def make_customers(n: int = 500, seed: int = 0) -> pd.DataFrame:
    """Synthetic cleaned customers with about 10% acceptors."""
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(
        {
            "ID": np.arange(1, n + 1),
            "Age": rng.integers(23, 67, n),
            "CustomerSince": rng.integers(0, 40, n),
            "HighestSpend": rng.integers(8, 225, n),
            "ZipCode": rng.integers(90000, 96000, n),
            "HiddenScore": rng.integers(1, 5, n),
            "MonthlyAverageSpend": rng.uniform(0, 10, n).round(1),
            "Level": rng.integers(1, 4, n),
            "Mortgage": rng.integers(0, 400, n) * rng.integers(0, 2, n),
            "Security": rng.integers(0, 2, n),
            "FixedDepositAccount": rng.integers(0, 2, n),
            "InternetBanking": rng.integers(0, 2, n),
            "CreditCard": rng.integers(0, 2, n),
        }
    )
    score = data["HighestSpend"] / 225 + 0.3 * data["FixedDepositAccount"]
    data[TARGET_COL] = (score + rng.normal(0, 0.1, n) > np.quantile(score, 0.9)).astype(
        int
    )
    return data


def test_split_is_stratified_disjoint_and_complete():
    data = make_customers()
    train, test = split_cleaned_customers(data)

    assert set(train["ID"]).isdisjoint(test["ID"])
    assert len(train) + len(test) == len(data)
    assert len(test) == pytest.approx(TEST_SIZE * len(data), abs=1)

    overall_rate = data[TARGET_COL].mean()
    assert train[TARGET_COL].mean() == pytest.approx(overall_rate, abs=0.01)
    assert test[TARGET_COL].mean() == pytest.approx(overall_rate, abs=0.01)


def test_split_is_reproducible():
    data = make_customers()
    first_train, first_test = split_cleaned_customers(data)
    second_train, second_test = split_cleaned_customers(data)
    assert first_test["ID"].tolist() == second_test["ID"].tolist()
    assert first_train["ID"].tolist() == second_train["ID"].tolist()


def test_spend_median_is_learned_from_training_customers_only(tmp_path):
    data = make_customers()
    cleaned_path = tmp_path / "cleaned.csv"
    data.to_csv(cleaned_path, index=False)
    reference_path = tmp_path / "reference.json"

    run_feature_engineering(
        cleaned_data_path=cleaned_path,
        train_output_path=tmp_path / "train.csv",
        test_output_path=tmp_path / "test.csv",
        reference_path=reference_path,
    )

    train, _ = split_cleaned_customers(data)
    saved = json.loads(reference_path.read_text(encoding="utf-8"))
    assert saved["monthly_spend_median"] == pytest.approx(
        train["MonthlyAverageSpend"].median()
    )


def small_candidates():
    return {
        "Logistic regression": LogisticRegression(max_iter=1000),
        "Decision tree": DecisionTreeClassifier(max_depth=3, random_state=0),
    }


def test_choices_do_not_depend_on_the_test_set(tmp_path):
    """Flipping every test label must not change the chosen model or threshold."""
    data = make_customers()
    cleaned_path = tmp_path / "cleaned.csv"
    data.to_csv(cleaned_path, index=False)
    train_path, test_path = tmp_path / "train.csv", tmp_path / "test.csv"
    run_feature_engineering(
        cleaned_data_path=cleaned_path,
        train_output_path=train_path,
        test_output_path=test_path,
        reference_path=tmp_path / "reference.json",
    )

    def run(reports_dir):
        _, metrics, _ = train_final_model(
            train_path=train_path,
            test_path=test_path,
            save_model=False,
            reports_dir=reports_dir,
            candidates=small_candidates(),
        )
        return metrics

    original = run(tmp_path / "original")

    test_data = pd.read_csv(test_path)
    test_data[TARGET_COL] = 1 - test_data[TARGET_COL]
    test_data.to_csv(test_path, index=False)
    flipped = run(tmp_path / "flipped")

    assert flipped["Model"] == original["Model"]
    assert flipped["Threshold"] == original["Threshold"]
    assert flipped["test_f1"] != original["test_f1"]


def test_test_set_is_scored_with_the_chosen_threshold():
    data = make_customers()
    train, test = split_cleaned_customers(data)
    selection = select_model_and_threshold(
        train[BASE_MODEL_FEATURES], train[TARGET_COL], candidates=small_candidates()
    )

    metrics = score_test_set_once(
        selection["model"],
        selection["threshold"],
        test[BASE_MODEL_FEATURES],
        test[TARGET_COL],
    )

    scores = selection["model"].predict_proba(test[BASE_MODEL_FEATURES])[:, 1]
    flagged = int((scores >= selection["threshold"]).sum())
    assert metrics["true_positives"] + metrics["false_positives"] == flagged
    assert metrics["true_positives"] + metrics["false_negatives"] == int(
        test[TARGET_COL].sum()
    )
