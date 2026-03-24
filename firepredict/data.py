import warnings
from typing import List, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

# Default dataset URL
DATA_URL = "https://raw.githubusercontent.com/huanfachen/DSSS_2025/refs/heads/main/data/LFB_2023_daily_data.csv"

# Default feature columns (weather variables + calendar flags + weekday)
FEATURE_COLS = [
    "TX", "TN", "TG", "SS", "SD", "RR", "QQ", "PP", "HU", "CC",
    "IsWeekend", "IsBankHoliday", "weekday",
]

# Target column: daily incident count
TARGET_COL = "IncidentCount"


def load_data(dataset_loc: str = DATA_URL) -> pd.DataFrame:
    """Load the LFB daily callout dataset from a URL or local path.

    Args:
        dataset_loc (str): URL or file path to the CSV dataset.
            Defaults to the LFB 2023 daily data hosted on GitHub.

    Returns:
        pd.DataFrame: Raw dataset with all original columns.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = pd.read_csv(dataset_loc)
    return df


def preprocess(
    df: pd.DataFrame,
    feature_cols: List[str] = None,
    target_col: str = TARGET_COL,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Preprocess the raw dataframe: select features and one-hot encode
    the categorical ``weekday`` column.

    Args:
        df (pd.DataFrame): Raw dataset as returned by :func:`load_data`.
        feature_cols (List[str], optional): Columns to use as model features.
            Defaults to :data:`FEATURE_COLS`.
        target_col (str): Name of the target column. Defaults to
            :data:`TARGET_COL` (``"IncidentCount"``).

    Returns:
        Tuple[pd.DataFrame, pd.Series]: Feature matrix ``X`` and target
        vector ``y``.
    """
    if feature_cols is None:
        feature_cols = FEATURE_COLS
    X = df[feature_cols].copy()
    y = df[target_col].copy()
    # One-hot encode the weekday column; drop_first avoids multicollinearity
    X = pd.get_dummies(X, columns=["weekday"], drop_first=True)
    return X, y


def get_data_splits(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split feature matrix and target into training and test sets.

    Args:
        X (pd.DataFrame): Feature matrix produced by :func:`preprocess`.
        y (pd.Series): Target vector produced by :func:`preprocess`.
        test_size (float): Proportion of the dataset to include in the
            test split. Defaults to 0.2.
        random_state (int): Random seed for reproducibility. Defaults to 42.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
            ``X_train``, ``X_test``, ``y_train``, ``y_test``.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return X_train, X_test, y_train, y_test
