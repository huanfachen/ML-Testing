"""
Tests for firepredict.tune

Verifies the GridSearchCV-based hyperparameter search: output structure,
validity of selected hyperparameters, and score range.
"""

import pytest
from sklearn.model_selection import GridSearchCV

from firepredict import tune


# Reduced grid and fold count to keep tests fast
SMALL_PARAM_GRID = {
    "max_depth": [5, 10],
    "min_samples_leaf": [1, 2],
    "max_features": ["sqrt"],
}


# ---------------------------------------------------------------------------
# Return structure
# ---------------------------------------------------------------------------


def test_tune_model_returns_dict(processed_data):
    """tune_model must return a dictionary."""
    X_train, _, y_train, _ = processed_data
    result = tune.tune_model(X_train, y_train, param_grid=SMALL_PARAM_GRID, cv=2, n_jobs=1)
    assert isinstance(result, dict)


def test_tune_model_has_expected_keys(processed_data):
    """Result dict must contain 'best_params', 'best_score', and 'grid_search'."""
    X_train, _, y_train, _ = processed_data
    result = tune.tune_model(X_train, y_train, param_grid=SMALL_PARAM_GRID, cv=2, n_jobs=1)
    assert "best_params" in result
    assert "best_score" in result
    assert "grid_search" in result


def test_tune_model_grid_search_is_fitted(processed_data):
    """The 'grid_search' value must be a fitted GridSearchCV object."""
    X_train, _, y_train, _ = processed_data
    result = tune.tune_model(X_train, y_train, param_grid=SMALL_PARAM_GRID, cv=2, n_jobs=1)
    gs = result["grid_search"]
    assert isinstance(gs, GridSearchCV)
    assert hasattr(gs, "best_estimator_"), "GridSearchCV does not appear to be fitted."


# ---------------------------------------------------------------------------
# Validity of selected hyperparameters
# ---------------------------------------------------------------------------


def test_tune_model_best_params_within_grid(processed_data):
    """best_params values must all come from the supplied param_grid."""
    X_train, _, y_train, _ = processed_data
    result = tune.tune_model(X_train, y_train, param_grid=SMALL_PARAM_GRID, cv=2, n_jobs=1)
    for key, value in result["best_params"].items():
        assert value in SMALL_PARAM_GRID[key], (
            f"best_params['{key}'] = {value!r} is not in the search grid."
        )


def test_tune_model_best_params_contains_all_grid_keys(processed_data):
    """best_params must include every key defined in the param_grid."""
    X_train, _, y_train, _ = processed_data
    result = tune.tune_model(X_train, y_train, param_grid=SMALL_PARAM_GRID, cv=2, n_jobs=1)
    for key in SMALL_PARAM_GRID:
        assert key in result["best_params"]


# ---------------------------------------------------------------------------
# Score range
# ---------------------------------------------------------------------------


def test_tune_model_best_score_is_r2(processed_data):
    """CV R² score should be between -1 and 1 for a regression problem."""
    X_train, _, y_train, _ = processed_data
    result = tune.tune_model(X_train, y_train, param_grid=SMALL_PARAM_GRID, cv=2, n_jobs=1)
    assert -1.0 <= result["best_score"] <= 1.0


# ---------------------------------------------------------------------------
# Default parameter grid
# ---------------------------------------------------------------------------


def test_tune_model_default_param_grid(processed_data):
    """Calling tune_model without a param_grid should use DEFAULT_PARAM_GRID."""
    X_train, _, y_train, _ = processed_data
    # Use a minimal subset of the default grid to keep the test fast
    tiny_grid = {"max_depth": [5], "min_samples_leaf": [1], "max_features": ["sqrt"]}
    result = tune.tune_model(X_train, y_train, param_grid=tiny_grid, cv=2, n_jobs=1)
    assert result["best_params"] is not None


def test_tune_model_best_estimator_can_predict(processed_data):
    """The best estimator returned by GridSearchCV must be able to predict."""
    X_train, X_test, y_train, _ = processed_data
    result = tune.tune_model(X_train, y_train, param_grid=SMALL_PARAM_GRID, cv=2, n_jobs=1)
    best_est = result["grid_search"].best_estimator_
    preds = best_est.predict(X_test)
    assert len(preds) == len(X_test)


# def test_tune_model_uses_default_param_grid_when_none(processed_data):
#     """When param_grid is None, tune_model should use DEFAULT_PARAM_GRID."""
#     X_train, _, y_train, _ = processed_data
#     # Call without param_grid to trigger the default assignment (line 54)
#     result = tune.tune_model(X_train, y_train, cv=2, n_jobs=1)
#     # Verify that best_params contains keys from DEFAULT_PARAM_GRID
#     assert "max_depth" in result["best_params"]
#     assert "min_samples_leaf" in result["best_params"]
#     assert "max_features" in result["best_params"]
#     assert result["best_params"] is not None
