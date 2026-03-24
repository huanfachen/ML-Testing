"""
Shared pytest fixtures for the firepredict test suite.

Fixtures are scoped to ``"module"`` so the dataset is downloaded only once
per test file, keeping the overall test run fast.
"""

import pytest

from firepredict import data, train


@pytest.fixture(scope="module")
def dataset_loc() -> str:
    """Return the URL of the LFB 2023 daily callout dataset."""
    return data.DATA_URL


@pytest.fixture(scope="module")
def raw_df(dataset_loc):
    """Load the full raw LFB daily dataset (network call made once per module).

    Returns:
        pd.DataFrame: Raw dataset as returned by :func:`firepredict.data.load_data`.
    """
    return data.load_data(dataset_loc=dataset_loc)


@pytest.fixture(scope="module")
def processed_data(raw_df):
    """Preprocess the raw dataset and return the train/test splits.

    Returns:
        Tuple: ``X_train``, ``X_test``, ``y_train``, ``y_test``.
    """
    X, y = data.preprocess(raw_df)
    X_train, X_test, y_train, y_test = data.get_data_splits(X, y)
    return X_train, X_test, y_train, y_test


@pytest.fixture(scope="module")
def trained_model(processed_data):
    """Return a Random Forest model fitted on the training split.

    Uses a small forest (``n_estimators=10``) so fixtures load quickly
    during testing.

    Returns:
        RandomForestRegressor: Fitted model.
    """
    X_train, _X_test, y_train, _y_test = processed_data
    return train.train_model(X_train, y_train, n_estimators=10, random_state=42)
