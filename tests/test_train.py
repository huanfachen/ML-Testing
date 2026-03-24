"""
Tests for firepredict.train

Verifies that train_model returns a correctly fitted RandomForestRegressor
and respects the hyperparameters passed by the caller.
"""

import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor

from firepredict import train


# ---------------------------------------------------------------------------
# Return type and fit state
# ---------------------------------------------------------------------------


def test_train_model_returns_random_forest(processed_data):
    """train_model must return a RandomForestRegressor instance."""
    X_train, _, y_train, _ = processed_data
    model = train.train_model(X_train, y_train, n_estimators=10)
    assert isinstance(model, RandomForestRegressor)


def test_train_model_is_fitted(processed_data):
    """Returned model must have been fitted (estimators_ attribute present)."""
    X_train, _, y_train, _ = processed_data
    model = train.train_model(X_train, y_train, n_estimators=10)
    assert hasattr(model, "estimators_"), "Model does not appear to be fitted."


# ---------------------------------------------------------------------------
# Prediction behaviour
# ---------------------------------------------------------------------------


def test_train_model_prediction_length(processed_data):
    """Predictions on X_test must have the same length as y_test."""
    X_train, X_test, y_train, y_test = processed_data
    model = train.train_model(X_train, y_train, n_estimators=10)
    preds = model.predict(X_test)
    assert len(preds) == len(y_test)


def test_train_model_predictions_are_numeric(processed_data):
    """All predictions must be finite numeric values."""
    X_train, X_test, y_train, _ = processed_data
    model = train.train_model(X_train, y_train, n_estimators=10)
    preds = model.predict(X_test)
    assert np.all(np.isfinite(preds)), "Predictions contain non-finite values."


def test_train_model_predictions_positive(processed_data):
    """Predicted incident counts should be positive (reflects domain logic)."""
    X_train, X_test, y_train, _ = processed_data
    model = train.train_model(X_train, y_train, n_estimators=10)
    preds = model.predict(X_test)
    assert np.all(preds > 0), "Some predictions are non-positive."


# ---------------------------------------------------------------------------
# Hyperparameter reflection
# ---------------------------------------------------------------------------


def test_train_model_respects_n_estimators(processed_data):
    """n_estimators passed to train_model must be reflected in the model."""
    X_train, _, y_train, _ = processed_data
    model = train.train_model(X_train, y_train, n_estimators=5)
    assert model.n_estimators == 5


def test_train_model_respects_max_depth(processed_data):
    """max_depth passed to train_model must be reflected in the model."""
    X_train, _, y_train, _ = processed_data
    model = train.train_model(X_train, y_train, n_estimators=10, max_depth=5)
    assert model.max_depth == 5


def test_train_model_respects_min_samples_leaf(processed_data):
    """min_samples_leaf passed to train_model must be reflected in the model."""
    X_train, _, y_train, _ = processed_data
    model = train.train_model(X_train, y_train, n_estimators=10, min_samples_leaf=2)
    assert model.min_samples_leaf == 2


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def test_train_model_reproducible(processed_data):
    """Two models trained with the same random_state must yield identical predictions."""
    X_train, X_test, y_train, _ = processed_data
    model_a = train.train_model(X_train, y_train, n_estimators=10, random_state=0)
    model_b = train.train_model(X_train, y_train, n_estimators=10, random_state=0)
    np.testing.assert_array_equal(model_a.predict(X_test), model_b.predict(X_test))
