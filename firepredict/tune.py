from typing import Any, Dict, Optional

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV

# Default hyperparameter search space (mirrors the notebook)
DEFAULT_PARAM_GRID: Dict[str, Any] = {
    "max_depth": [None, 5, 10, 20],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2", 0.5, 1.0],
}


def tune_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    param_grid: Optional[Dict[str, Any]] = None,
    cv: int = 5,
    scoring: str = "r2",
    n_jobs: int = -1,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Tune a Random Forest Regressor using exhaustive grid search with
    cross-validation.

    Uses the same hyperparameter grid and CV strategy as the notebook
    (``GridSearchCV`` with R² scoring). After the search, the best estimator
    is re-exposed via the returned ``grid_search`` object so callers can
    inspect CV results or refit directly.

    Args:
        X_train (pd.DataFrame): Training feature matrix produced by
            :func:`firepredict.data.preprocess`.
        y_train (pd.Series): Training target vector (daily incident counts).
        param_grid (Dict, optional): Hyperparameter grid to search over.
            Defaults to :data:`DEFAULT_PARAM_GRID`.
        cv (int): Number of cross-validation folds. Defaults to 5.
        scoring (str): Scoring metric for ``GridSearchCV``. Defaults to
            ``"r2"``.
        n_jobs (int): Number of parallel jobs. ``-1`` uses all available CPU
            cores. Defaults to -1.
        random_state (int): Random seed passed to the base estimator. Defaults
            to 42.

    Returns:
        Dict[str, Any]: A dictionary containing:
            - ``"best_params"`` (dict): Hyperparameters of the best model.
            - ``"best_score"`` (float): Mean CV score of the best model.
            - ``"grid_search"`` (GridSearchCV): The fitted search object,
              exposing ``cv_results_`` and ``best_estimator_``.
    """
    if param_grid is None:
        param_grid = DEFAULT_PARAM_GRID

    grid = GridSearchCV(
        estimator=RandomForestRegressor(random_state=random_state),
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=n_jobs,
        return_train_score=True,
    )
    grid.fit(X_train, y_train)

    return {
        "best_params": grid.best_params_,
        "best_score": grid.best_score_,
        "grid_search": grid,
    }
