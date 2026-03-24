from typing import Any, Dict, Optional

import pandas as pd

from firepredict import data, evaluate, train, tune


def run_fire_prediction_workflow(
    dataset_loc: str = data.DATA_URL,
    test_size: float = 0.2,
    random_state: int = 42,
    cv: int = 5,
    n_jobs: int = -1,
    n_estimators: int = 200,
    param_grid: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run the end-to-end firepredict workflow.

    Workflow steps:
    1. Load daily LFB data.
    2. Preprocess features (including one-hot encoding for ``weekday``).
    3. Create train/test split.
    4. Tune Random Forest hyperparameters via GridSearchCV.
    5. Train final model with best hyperparameters.
    6. Evaluate on train and test splits.
    7. Compute ranked feature importances.

    Args:
        dataset_loc (str): Dataset URL or local CSV path.
        test_size (float): Test split size.
        random_state (int): Random seed for reproducibility.
        cv (int): Number of folds for cross-validation.
        n_jobs (int): Number of jobs for grid search.
        n_estimators (int): Number of trees for final model.
        param_grid (Optional[Dict[str, Any]]): Optional custom search grid.

    Returns:
        Dict[str, Any]: Workflow results containing:
            - ``best_params``
            - ``best_cv_r2``
            - ``train_metrics``
            - ``test_metrics``
            - ``feature_importance`` (``pd.Series``)
            - ``model`` (trained estimator)
    """
    # 1) Load
    df = data.load_data(dataset_loc=dataset_loc)

    # 2) Preprocess
    X, y = data.preprocess(df)

    # 3) Split
    X_train, X_test, y_train, y_test = data.get_data_splits(
        X, y, test_size=test_size, random_state=random_state
    )

    # 4) Tune
    tune_results = tune.tune_model(
        X_train=X_train,
        y_train=y_train,
        param_grid=param_grid,
        cv=cv,
        n_jobs=n_jobs,
        random_state=random_state,
    )
    best_params = tune_results["best_params"]

    # 5) Train final model with best hyperparameters
    model = train.train_model(
        X_train=X_train,
        y_train=y_train,
        n_estimators=n_estimators,
        max_depth=best_params.get("max_depth"),
        min_samples_leaf=best_params.get("min_samples_leaf", 1),
        max_features=best_params.get("max_features", "sqrt"),
        random_state=random_state,
    )

    # 6) Evaluate
    train_metrics = evaluate.get_metrics(model=model, X=X_train, y=y_train)
    test_metrics = evaluate.get_metrics(model=model, X=X_test, y=y_test)

    # 7) Feature importance
    feature_importance = evaluate.get_feature_importance(
        model=model,
        feature_names=list(X_train.columns),
    )

    # Optional summary printout for tutorial use
    summary = pd.DataFrame(
        {
            "train": train_metrics,
            "test": test_metrics,
        }
    )
    print("Best hyperparameters:", best_params)
    print(f"Best CV R-squared: {tune_results['best_score']:.3f}")
    print("\nPerformance summary:")
    print(summary.round(3))
    print("\nTop 10 feature importances:")
    print(feature_importance.head(10).round(4))

    return {
        "best_params": best_params,
        "best_cv_r2": tune_results["best_score"],
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "feature_importance": feature_importance,
        "model": model,
    }


if __name__ == "__main__":
    run_fire_prediction_workflow()
