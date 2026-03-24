from typing import Dict, List

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def get_metrics(
    model: RandomForestRegressor,
    X: pd.DataFrame,
    y: pd.Series,
) -> Dict[str, float]:
    """Compute regression metrics for a fitted model on the provided dataset.

    Three standard regression metrics are returned so callers can compare
    train vs. test performance in a single dict, following the same pattern
    as the notebook's ``dt_results`` / ``rf_results`` dictionaries.

    Args:
        model (RandomForestRegressor): A fitted scikit-learn regressor
            (e.g. the output of :func:`firepredict.train.train_model`).
        X (pd.DataFrame): Feature matrix (train or test split).
        y (pd.Series): True target values corresponding to ``X``.

    Returns:
        Dict[str, float]: Dictionary with keys:
            - ``"r2"``  – coefficient of determination.
            - ``"mse"`` – mean squared error.
            - ``"mae"`` – mean absolute error.
    """
    y_pred = model.predict(X)
    return {
        "r2": r2_score(y, y_pred),
        "mse": mean_squared_error(y, y_pred),
        "mae": mean_absolute_error(y, y_pred),
    }


def get_feature_importance(
    model: RandomForestRegressor,
    feature_names: List[str],
) -> pd.Series:
    """Extract and rank feature importances from a fitted Random Forest model.

    Feature importances are the mean decrease in impurity across all trees,
    normalised so they sum to 1.0. The result is sorted in descending order
    so the most informative features appear first.

    Args:
        model (RandomForestRegressor): A fitted Random Forest model.
        feature_names (List[str]): Feature names in the same order as the
            columns used to train the model (e.g. ``list(X_train.columns)``).

    Returns:
        pd.Series: Feature importances indexed by feature name, sorted
        in descending order.
    """
    importances = pd.Series(model.feature_importances_, index=feature_names)
    return importances.sort_values(ascending=False)
