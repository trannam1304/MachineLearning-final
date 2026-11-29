"""Data loading and preprocessing for Concrete Compressive Strength (UCI #165)."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from configs.config import (
    CONCRETE_COLUMNS,
    DATA_PROCESSED_CSV,
    DATA_RAW_DIR,
    RANDOM_SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)


def fetch_and_save_concrete_csv(csv_path: Path = DATA_PROCESSED_CSV) -> pd.DataFrame:
    """Load Concrete Compressive Strength data and cache as a clean CSV file.

    Priority:
        1. Local cached CSV at `csv_path`.
        2. Local raw Excel `Concrete_Data.xls` if `xlrd` is installed.
        3. OpenML mirror of UCI Concrete Compressive Strength (data_id=4353).

    Args:
        csv_path: Destination CSV path.

    Returns:
        DataFrame with standardized column names defined in `CONCRETE_COLUMNS`.
    """
    if csv_path.exists():
        return pd.read_csv(csv_path)

    raw_xls = DATA_RAW_DIR / "Concrete_Data.xls"
    df: pd.DataFrame | None = None

    if raw_xls.exists():
        try:
            df = pd.read_excel(raw_xls)
        except ImportError:
            df = None

    if df is None:
        dataset = fetch_openml(data_id=4353, as_frame=True, parser="auto")
        df = dataset.frame.copy()

    df.columns = CONCRETE_COLUMNS
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    return df


def load_concrete_data(
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = RANDOM_SEED,
) -> dict[str, object]:
    """Load, preprocess, standardize, and split Concrete dataset into Train/Val/Test.

    Args:
        train_ratio: Proportion of samples for training.
        val_ratio: Proportion of samples for validation.
        test_ratio: Proportion of samples for testing.
        seed: Random seed for reproducible splitting.

    Returns:
        Dictionary containing X_train, y_train, X_val, y_val, X_test, y_test,
        feature_names, scaler, and raw summary statistics.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    df = fetch_and_save_concrete_csv()
    df = df.dropna().reset_index(drop=True)

    feature_names = CONCRETE_COLUMNS[:-1]
    target_name = CONCRETE_COLUMNS[-1]

    X = df[feature_names].to_numpy(dtype=np.float64)
    y = df[target_name].to_numpy(dtype=np.float64).reshape(-1, 1)

    # First split off Test set, then split remaining into Train and Validation
    X_temp, X_test, y_temp, y_test = train_test_split(
        X,
        y,
        test_size=test_ratio,
        random_state=seed,
    )

    val_relative_ratio = val_ratio / (train_ratio + val_ratio)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=val_relative_ratio,
        random_state=seed,
    )

    # Fit StandardScaler strictly on Train set to prevent data leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    return {
        "X_train": X_train_scaled,
        "y_train": y_train,
        "X_val": X_val_scaled,
        "y_val": y_val,
        "X_test": X_test_scaled,
        "y_test": y_test,
        "feature_names": feature_names,
        "scaler": scaler,
        "num_total": len(df),
    }
