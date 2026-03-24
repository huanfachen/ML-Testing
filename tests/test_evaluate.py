"""
Tests for firepredict.evaluate

Verifies that get_metrics returns correct metric keys and plausible values,
and that get_feature_importance produces a well-formed, sorted Series.
"""

import numpy as np
import pandas as pd
import pytest

from firepredict import evaluate


# ---------------------------------------------------------------------------
# get_metrics – return structure
# ---------------------------------------------------------------------------


def test_get_metrics_returns_dict(trained_model, processed_data):
    """get_metrics must return a dictionary."""
    _, X_test, _, y_test = processed_data
    result = evaluate.get_metrics(trained_model, X_test, y_test)
    assert isinstance(result, dict)


def test_get_metrics_has_expected_keys(trained_model, processed_data):
    """Result must contain exactly the keys 'r2', 'mse', and 'mae'."""
    _, X_test, _, y_test = processed_data
    result = evaluate.get_metrics(trained_model, X_test, y_test)
    assert set(result.keys()) == {"r2", "mse", "mae"}


def test_get_metrics_values_are_finite(trained_model, processed_data):
    """All metric values must be finite numbers."""
    _, X_test, _, y_test = processed_data
    result = evaluate.get_metrics(trained_model, X_test, y_test)
    for key, value in result.items():
        assert np.isfinite(value), f"Metric '{key}' is not finite: {value}"


# ---------------------------------------------------------------------------
# get_metrics – metric plausibility
# ---------------------------------------------------------------------------


def test_get_metrics_mse_non_negative(trained_model, processed_data):
    """MSE must always be >= 0."""
    _, X_test, _, y_test = processed_data
    result = evaluate.get_metrics(trained_model, X_test, y_test)
    assert result["mse"] >= 0


def test_get_metrics_mae_non_negative(trained_model, processed_data):
    """MAE must always be >= 0."""
    _, X_test, _, y_test = processed_data
    result = evaluate.get_metrics(trained_model, X_test, y_test)
    assert result["mae"] >= 0


def test_get_metrics_mae_leq_mse_sqrt(trained_model, processed_data):
    """For typical regression outputs MAE <= sqrt(MSE) (Cauchy-Schwarz)."""
    _, X_test, _, y_test = processed_data
    result = evaluate.get_metrics(trained_model, X_test, y_test)
    assert result["mae"] <= np.sqrt(result["mse"]) + 1e-6


def test_get_metrics_train_r2_geq_test_r2(trained_model, processed_data):
    """A random forest should fit training data at least as well as test data."""
    X_train, X_test, y_train, y_test = processed_data
    train_metrics = evaluate.get_metrics(trained_model, X_train, y_train)
    test_metrics = evaluate.get_metrics(trained_model, X_test, y_test)
    assert train_metrics["r2"] >= test_metrics["r2"]

# ---------------------------------------------------------------------------
# get_feature_importance – return structure
# ---------------------------------------------------------------------------


def test_get_feature_importance_returns_series(trained_model, processed_data):
    """get_feature_importance must return a pd.Series."""
    X_train, _, _, _ = processed_data
    result = evaluate.get_feature_importance(trained_model, list(X_train.columns))
    assert isinstance(result, pd.Series)


def test_get_feature_importance_correct_length(trained_model, processed_data):
    """Series length must equal the number of features."""
    X_train, _, _, _ = processed_data
    result = evaluate.get_feature_importance(trained_model, list(X_train.columns))
    assert len(result) == X_train.shape[1]


def test_get_feature_importance_index_matches_features(trained_model, processed_data):
    """Series index must match the supplied feature names."""
    X_train, _, _, _ = processed_data
    feature_names = list(X_train.columns)
    result = evaluate.get_feature_importance(trained_model, feature_names)
    assert set(result.index) == set(feature_names)


# ---------------------------------------------------------------------------
# get_feature_importance – value correctness
# ---------------------------------------------------------------------------


def test_get_feature_importance_sums_to_one(trained_model, processed_data):
    """Importances must sum to approximately 1.0."""
    X_train, _, _, _ = processed_data
    result = evaluate.get_feature_importance(trained_model, list(X_train.columns))
    assert result.sum() == pytest.approx(1.0, abs=1e-6)


def test_get_feature_importance_all_non_negative(trained_model, processed_data):
    """All feature importances must be >= 0."""
    X_train, _, _, _ = processed_data
    result = evaluate.get_feature_importance(trained_model, list(X_train.columns))
    assert (result >= 0).all()


def test_get_feature_importance_is_sorted_descending(trained_model, processed_data):
    """Importances must be in descending order."""
    X_train, _, _, _ = processed_data
    result = evaluate.get_feature_importance(trained_model, list(X_train.columns))
    assert list(result.values) == sorted(result.values, reverse=True)
