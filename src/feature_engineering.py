"""Feature engineering and train-test split utilities.

The feature set is intentionally explainable for a banking marketing use case:
customer tenure, spending behaviour, product relationship indicators, digital
engagement, and mortgage exposure.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    BASE_MODEL_FEATURES,
    CLEANED_DATA_PATH,
    FEATURE_REFERENCE_PATH,
    ID_COL,
    MODEL_FEATURES,
    RANDOM_STATE,
    TARGET_COL,
    TEST_DATA_PATH,
    TEST_SIZE,
    TRAIN_DATA_PATH,
    ZIP_COL,
)
from src.utils import ensure_directory


def load_cleaned_data(file_path: str | Path = CLEANED_DATA_PATH) -> pd.DataFrame:
    """Load cleaned customer data created by data_preprocessing."""
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {file_path}. "
            "Run python -m src.data_preprocessing first."
        )
    return pd.read_csv(file_path)


def engineer_customer_features(
    data: pd.DataFrame,
    monthly_spend_median: float | None = None,
) -> pd.DataFrame:
    """Create explainable customer-level features used for modeling and scoring.

    ``monthly_spend_median`` must be the value saved at training time when scoring new
    customers. If it is None, the median of ``data`` is used, which is only correct for
    the full training dataset: for a single customer it would always be that
    customer's own spend.
    """
    engineered_data = data.copy()

    missing_base_features = [
        column for column in BASE_MODEL_FEATURES if column not in engineered_data.columns
    ]
    if missing_base_features:
        raise ValueError(f"Missing base features: {missing_base_features}")

    engineered_data["CustomerSince"] = engineered_data["CustomerSince"].clip(lower=0)

    spend_median = (
        float(monthly_spend_median)
        if monthly_spend_median is not None
        else float(engineered_data["MonthlyAverageSpend"].median())
    )

    engineered_data["MortgageFlag"] = (engineered_data["Mortgage"] > 0).astype(int)
    engineered_data["RelationshipProductCount"] = engineered_data[
        ["Security", "FixedDepositAccount", "CreditCard"]
    ].sum(axis=1)
    engineered_data["DigitalEngagementFlag"] = engineered_data["InternetBanking"].astype(int)
    engineered_data["SpendPerCustomerYear"] = (
        engineered_data["MonthlyAverageSpend"] / (engineered_data["CustomerSince"] + 1)
    )
    engineered_data["MortgageToHighestSpendRatio"] = (
        engineered_data["Mortgage"] / (engineered_data["HighestSpend"] + 1)
    )
    engineered_data["ValueSegmentScore"] = (
        engineered_data["Level"]
        + engineered_data["FixedDepositAccount"]
        + (engineered_data["MonthlyAverageSpend"] >= spend_median).astype(int)
    )

    return engineered_data


def prepare_modeling_dataset(
    data: pd.DataFrame,
    drop_identifier: bool = True,
    drop_zipcode: bool = True,
    monthly_spend_median: float | None = None,
) -> pd.DataFrame:
    """Prepare cleaned customer data for supervised model training."""
    modeling_data = engineer_customer_features(data, monthly_spend_median=monthly_spend_median)

    columns_to_drop: list[str] = []
    if drop_identifier and ID_COL in modeling_data.columns:
        columns_to_drop.append(ID_COL)
    if drop_zipcode and ZIP_COL in modeling_data.columns:
        columns_to_drop.append(ZIP_COL)
    if columns_to_drop:
        modeling_data = modeling_data.drop(columns=columns_to_drop)

    if TARGET_COL not in modeling_data.columns:
        raise ValueError(f"Target column not found: {TARGET_COL}")

    missing_features = [
        column for column in MODEL_FEATURES if column not in modeling_data.columns
    ]
    if missing_features:
        raise ValueError(f"Missing modeling features: {missing_features}")

    modeling_data[TARGET_COL] = modeling_data[TARGET_COL].astype(int)
    return modeling_data[MODEL_FEATURES + [TARGET_COL]].copy()


def split_features_target(
    data: pd.DataFrame,
    target_col: str = TARGET_COL,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate predictors and target variable."""
    if target_col not in data.columns:
        raise ValueError(f"Target column not found: {target_col}")
    X = data.drop(columns=[target_col]).copy()
    y = data[target_col].copy()
    return X, y


def create_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a stratified train-test split for imbalanced classification."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def save_train_test_data(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    train_path: str | Path = TRAIN_DATA_PATH,
    test_path: str | Path = TEST_DATA_PATH,
    target_col: str = TARGET_COL,
) -> None:
    """Save prepared train and test datasets."""
    train_data = X_train.copy()
    train_data[target_col] = y_train.values

    test_data = X_test.copy()
    test_data[target_col] = y_test.values

    train_path = Path(train_path)
    test_path = Path(test_path)
    ensure_directory(train_path.parent)
    ensure_directory(test_path.parent)

    train_data.to_csv(train_path, index=False)
    test_data.to_csv(test_path, index=False)


def save_feature_reference(
    reference: dict,
    reference_path: str | Path = FEATURE_REFERENCE_PATH,
) -> None:
    """Save feature reference values needed at scoring time."""
    reference_path = Path(reference_path)
    ensure_directory(reference_path.parent)
    reference_path.write_text(json.dumps(reference, indent=2), encoding="utf-8")


def split_cleaned_customers(
    data: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    target_col: str = TARGET_COL,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split cleaned customers into a stratified training set and an untouched test set.

    The split happens before any statistic is learned from the data, so nothing from
    the test customers leaks into the features. With the same seed and row order it
    selects the same customers as the original split, so old and new test numbers are
    computed on the same 996 people.
    """
    train_rows, test_rows = train_test_split(
        data,
        test_size=test_size,
        stratify=data[target_col],
        random_state=random_state,
    )
    return train_rows, test_rows


def run_feature_engineering(
    cleaned_data_path: str | Path = CLEANED_DATA_PATH,
    train_output_path: str | Path = TRAIN_DATA_PATH,
    test_output_path: str | Path = TEST_DATA_PATH,
    reference_path: str | Path = FEATURE_REFERENCE_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split customers, engineer features, and save the train and test datasets."""
    data = load_cleaned_data(cleaned_data_path)
    train_rows, test_rows = split_cleaned_customers(data)

    # Learned from training customers only, and saved so the API scores single
    # customers with the same value. The original version used the median of all
    # customers, test set included.
    monthly_spend_median = float(train_rows["MonthlyAverageSpend"].median())
    save_feature_reference(
        {"monthly_spend_median": monthly_spend_median},
        reference_path=reference_path,
    )

    train_data = prepare_modeling_dataset(
        train_rows, monthly_spend_median=monthly_spend_median
    )
    test_data = prepare_modeling_dataset(
        test_rows, monthly_spend_median=monthly_spend_median
    )
    X_train, y_train = split_features_target(train_data)
    X_test, y_test = split_features_target(test_data)

    save_train_test_data(
        X_train,
        X_test,
        y_train,
        y_test,
        train_output_path,
        test_output_path,
    )
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = run_feature_engineering()
    print(f"Training data shape: {X_train.shape}")
    print(f"Testing data shape : {X_test.shape}")
