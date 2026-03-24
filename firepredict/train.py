from typing import Optional

import pandas as pd
from sklearn.ensemble import RandomForestRegressor


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_estimators: int = 100,
    max_depth: Optional[int] = None,
    min_samples_leaf: int = 1,
    max_features: str = "sqrt",
    random_state: int = 42,
) -> RandomForestRegressor:
    """Train a Random Forest Regressor to predict daily fire incident counts.

    The model follows the hyperparameter conventions used in the notebook:
    ``max_depth``, ``min_samples_leaf``, and ``max_features`` are the primary
    knobs exposed for tuning.

    Args:
        X_train (pd.DataFrame): Training feature matrix produced by
            :func:`firepredict.data.preprocess`.
        y_train (pd.Series): Training target vector (daily incident counts).
        n_estimators (int): Number of trees in the forest. Defaults to 100.
        max_depth (int, optional): Maximum depth of each tree. ``None`` means
            nodes are expanded until all leaves are pure. Defaults to None.
        min_samples_leaf (int): Minimum number of samples required at a leaf
            node. Defaults to 1.
        max_features (str): Number of features to consider at each split
            (``"sqrt"``, ``"log2"``, a float fraction, or ``1.0`` for all).
            Defaults to ``"sqrt"``.
        random_state (int): Random seed for reproducibility. Defaults to 42.

    Returns:
        RandomForestRegressor: Fitted scikit-learn model.
    """
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model
