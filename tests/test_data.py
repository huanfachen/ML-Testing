"""
Tests for firepredict.data

Covers data loading, preprocessing, and train/test splitting behaviour
expected from the LFB 2023 daily callout dataset.
"""

import pandas as pd
import pytest

from firepredict import data


# ---------------------------------------------------------------------------
# load_data
# ---------------------------------------------------------------------------


def test_load_data_returns_dataframe(dataset_loc):
    """load_data should return a non-empty DataFrame."""
    df = data.load_data(dataset_loc=dataset_loc)
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0


def test_load_data_has_target_column(raw_df):
    """Raw dataset must contain the target column 'IncidentCount'."""
    assert data.TARGET_COL in raw_df.columns


def test_load_data_has_feature_columns(raw_df):
    """Raw dataset must contain all expected feature columns."""
    for col in data.FEATURE_COLS:
        assert col in raw_df.columns, f"Expected column '{col}' not found in dataset."


def test_load_data_no_duplicate_rows(raw_df):
    """Dataset should have no fully duplicated rows."""
    assert raw_df.duplicated().sum() == 0


# ---------------------------------------------------------------------------
# preprocess
# ---------------------------------------------------------------------------


def test_preprocess_returns_tuple(raw_df):
    """preprocess should return a (DataFrame, Series) tuple."""
    result = data.preprocess(raw_df)
    assert isinstance(result, tuple) and len(result) == 2


def test_preprocess_encodes_weekday(raw_df):
    """After one-hot encoding, 'weekday' must not appear as a raw column."""
    X, _ = data.preprocess(raw_df)
    assert "weekday" not in X.columns


def test_preprocess_creates_dummy_columns(raw_df):
    """One-hot encoding should produce at least one 'weekday_*' column."""
    X, _ = data.preprocess(raw_df)
    weekday_dummies = [c for c in X.columns if c.startswith("weekday_")]
    assert len(weekday_dummies) > 0


def test_preprocess_lengths_match(raw_df):
    """X and y must have the same number of rows."""
    X, y = data.preprocess(raw_df)
    assert len(X) == len(y)


def test_preprocess_no_nulls(raw_df):
    """Preprocessed features and target must be free of NaN values."""
    X, y = data.preprocess(raw_df)
    assert not X.isnull().any().any(), "Feature matrix X contains NaN values."
    assert not y.isnull().any(), "Target vector y contains NaN values."


def test_preprocess_target_positive(raw_df):
    """Daily incident counts should be strictly positive integers."""
    _, y = data.preprocess(raw_df)
    assert (y > 0).all()


# ---------------------------------------------------------------------------
# get_data_splits
# ---------------------------------------------------------------------------


def test_get_data_splits_sizes(raw_df):
    """Train + test should equal the full dataset; test should be ~20%."""
    X, y = data.preprocess(raw_df)
    X_train, X_test, y_train, y_test = data.get_data_splits(X, y, test_size=0.2)
    total = len(X_train) + len(X_test)
    assert total == len(X)
    assert abs(len(X_test) / total - 0.2) < 0.05


def test_get_data_splits_columns_match(raw_df):
    """Train and test splits must have identical column sets."""
    X, y = data.preprocess(raw_df)
    X_train, X_test, _, _ = data.get_data_splits(X, y)
    assert list(X_train.columns) == list(X_test.columns)


def test_get_data_splits_reproducible(raw_df):
    """The same random_state should produce identical splits."""
    X, y = data.preprocess(raw_df)
    X_train_a, X_test_a, _, _ = data.get_data_splits(X, y, random_state=42)
    X_train_b, X_test_b, _, _ = data.get_data_splits(X, y, random_state=42)
    assert X_train_a.equals(X_train_b)
    assert X_test_a.equals(X_test_b)


def test_get_data_splits_no_overlap(raw_df):
    """Train and test index sets must be disjoint."""
    X, y = data.preprocess(raw_df)
    X_train, X_test, _, _ = data.get_data_splits(X, y)
    assert len(set(X_train.index) & set(X_test.index)) == 0
