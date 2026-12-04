"""Data loading, cleaning, chronological splitting, scaling, and sequence creation for Q2b LSTM."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_CSV_PATH: Path = PROJECT_ROOT / "data" / "raw" / "PJME_hourly.csv"
DEFAULT_KAGGLE_DATASET: str = "robikscube/hourly-energy-consumption"


def ensure_pjm_csv(
    csv_path: str | Path | None = None,
    kaggle_dataset: str = DEFAULT_KAGGLE_DATASET,
) -> Path:
    """Return local PJM CSV path, downloading it via KaggleHub if missing.

    Priority:
        1. Reuse existing local CSV at `csv_path` (default: data/raw/PJME_hourly.csv).
        2. Download the single CSV file from Kaggle via `kagglehub.dataset_download`
           and cache a copy at `csv_path`.

    Args:
        csv_path: Destination CSV path. Defaults to data/raw/PJME_hourly.csv.
        kaggle_dataset: Kaggle dataset handle in '{owner}/{dataset}' format.

    Returns:
        Resolved Path to the local CSV file.

    Raises:
        FileNotFoundError: If the local file does not exist and automatic download
            cannot run or fails.
    """
    resolved_path = Path(csv_path) if csv_path is not None else DEFAULT_CSV_PATH
    if resolved_path.exists():
        return resolved_path

    try:
        import kagglehub
    except ImportError as exc:
        raise FileNotFoundError(
            f"PJM dataset not found at: {resolved_path}. "
            "Install 'kagglehub' (pip install -r requirements.txt) for automatic Kaggle download, "
            f"or manually download '{resolved_path.name}' from "
            f"https://www.kaggle.com/datasets/{kaggle_dataset} and place it at {resolved_path}."
        ) from exc

    try:
        print(f"[Data] Local file missing. Downloading '{resolved_path.name}' from Kaggle ({kaggle_dataset})...")
        downloaded = Path(
            kagglehub.dataset_download(kaggle_dataset, path=resolved_path.name)
        )
        src_file = downloaded / resolved_path.name if downloaded.is_dir() else downloaded
        if not src_file.exists():
            raise FileNotFoundError(
                f"Downloaded Kaggle dataset does not contain '{resolved_path.name}'."
            )
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, resolved_path)
        print(f"[Data] Cached Kaggle dataset -> {resolved_path}")
    except Exception as exc:
        raise FileNotFoundError(
            f"PJM dataset not found at: {resolved_path} and automatic Kaggle download "
            f"from '{kaggle_dataset}' failed ({exc}). Please download '{resolved_path.name}' "
            f"from https://www.kaggle.com/datasets/{kaggle_dataset} and place it at {resolved_path}."
        ) from exc

    return resolved_path


def create_sequences(
    data: np.ndarray,
    seq_len: int,
    target_col_idx: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Create sliding-window sequences (X, y) from a 2D time-series array.

    Args:
        data: Time-series array of shape (total_steps, num_features) or (total_steps,).
        seq_len: Number of historical time steps per input window.
        target_col_idx: Column index of the target variable to predict at step t + seq_len.

    Returns:
        Tuple (X, y) where:
            - X has shape (N, seq_len, num_features) with dtype float32.
            - y has shape (N,) with dtype float32.
    """
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)

    num_total = arr.shape[0]
    if num_total <= seq_len:
        raise ValueError(
            f"Input length ({num_total}) must be strictly greater than seq_len ({seq_len})."
        )

    num_samples = num_total - seq_len
    num_features = arr.shape[1]

    X = np.empty((num_samples, seq_len, num_features), dtype=np.float32)
    y = np.empty((num_samples,), dtype=np.float32)

    for idx in range(num_samples):
        X[idx] = arr[idx : idx + seq_len]
        y[idx] = arr[idx + seq_len, target_col_idx]

    return X, y


def load_timeseries_data(
    seq_len: int = 24,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    csv_path: str | Path | None = None,
    target_col: str = "PJME_MW",
    recent_hours: int | None = 17520,
    kaggle_dataset: str = DEFAULT_KAGGLE_DATASET,
) -> dict[str, object]:
    """Load, clean, chronologically split, scale, and window PJM hourly energy data.

    Split chronologically (NO random shuffle!) and fit scaler ONLY on train set.

    Args:
        seq_len: Number of past hourly observations used to predict the next hour.
        train_ratio: Proportion of chronological observations allocated to training.
        val_ratio: Proportion of chronological observations allocated to validation.
        csv_path: Path to the raw PJM CSV file. Defaults to data/raw/PJME_hourly.csv.
        target_col: Target load column name in Megawatts (MW).
        recent_hours: Optional number of most recent continuous hours to retain after
            full-dataset cleaning (e.g., 26280 hours = 3 years). If None, use full series.
        kaggle_dataset: Kaggle dataset handle used for auto-download if `csv_path` is missing.

    Returns:
        Dictionary containing:
            - 'X_train', 'y_train': Training sequences and targets.
            - 'X_val', 'y_val': Validation sequences and targets.
            - 'X_test', 'y_test': Test sequences and targets.
            - 'scaler': Fitted MinMaxScaler (fit ONLY on training data).
            - 'train_timestamps', 'val_timestamps', 'test_timestamps': Datetime arrays for targets.
            - 'summary': Detailed dataset cleaning and split statistics for reporting.
    """
    resolved_path = ensure_pjm_csv(csv_path=csv_path, kaggle_dataset=kaggle_dataset)

    df_raw = pd.read_csv(resolved_path)
    raw_row_count = int(len(df_raw))

    if "Datetime" not in df_raw.columns or target_col not in df_raw.columns:
        raise ValueError(
            f"CSV must contain 'Datetime' and '{target_col}' columns. Found: {list(df_raw.columns)}"
        )

    df = df_raw[["Datetime", target_col]].copy()
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df.sort_values("Datetime").reset_index(drop=True)

    # 1. Deduplicate duplicate timestamps (caused by DST autumn clock rollback) by averaging
    df_dedup = df.groupby("Datetime", as_index=False)[target_col].mean()
    dedup_row_count = int(len(df_dedup))
    duplicate_count = raw_row_count - dedup_row_count

    # 2. Reindex to a complete continuous hourly grid and interpolate missing DST spring hours
    df_hourly = df_dedup.set_index("Datetime").asfreq("h")
    missing_hours_count = int(df_hourly[target_col].isna().sum())
    df_hourly[target_col] = (
        df_hourly[target_col].interpolate(method="time").ffill().bfill()
    )
    df_clean_full = df_hourly.reset_index()
    clean_full_row_count = int(len(df_clean_full))

    # 3. Select modeling window (recent multi-year continuous window or full series)
    if recent_hours is not None and recent_hours < clean_full_row_count:
        df_model = df_clean_full.tail(int(recent_hours)).reset_index(drop=True)
    else:
        df_model = df_clean_full.copy()

    num_samples = int(len(df_model))
    num_train_raw = int(num_samples * train_ratio)
    num_val_raw = int(num_samples * val_ratio)
    num_test_raw = num_samples - num_train_raw - num_val_raw

    # Chronological split WITHOUT shuffling
    train_df = df_model.iloc[:num_train_raw].reset_index(drop=True)
    val_df = df_model.iloc[num_train_raw : num_train_raw + num_val_raw].reset_index(
        drop=True
    )
    test_df = df_model.iloc[num_train_raw + num_val_raw :].reset_index(drop=True)

    # Fit scaler strictly on Train set only to avoid data leakage
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    train_scaled = scaler.fit_transform(
        train_df[[target_col]].to_numpy(dtype=np.float32)
    )
    val_scaled = scaler.transform(val_df[[target_col]].to_numpy(dtype=np.float32))
    test_scaled = scaler.transform(test_df[[target_col]].to_numpy(dtype=np.float32))

    # Create sliding windows (N, seq_len, 1) and targets (N,)
    X_train, y_train = create_sequences(train_scaled, seq_len=seq_len, target_col_idx=0)
    X_val, y_val = create_sequences(val_scaled, seq_len=seq_len, target_col_idx=0)
    X_test, y_test = create_sequences(test_scaled, seq_len=seq_len, target_col_idx=0)

    train_timestamps = train_df["Datetime"].iloc[seq_len:].to_numpy()
    val_timestamps = val_df["Datetime"].iloc[seq_len:].to_numpy()
    test_timestamps = test_df["Datetime"].iloc[seq_len:].to_numpy()

    def _subset_stats(sub_df: pd.DataFrame, seq_count: int, split_name: str) -> dict[str, object]:
        series = sub_df[target_col]
        return {
            "Split": split_name,
            "Raw_Hours": int(len(sub_df)),
            "Sequence_Samples": int(seq_count),
            "Start_Datetime": str(sub_df["Datetime"].min()),
            "End_Datetime": str(sub_df["Datetime"].max()),
            "Min_MW": float(series.min()),
            "Max_MW": float(series.max()),
            "Mean_MW": float(series.mean()),
            "Std_MW": float(series.std()),
        }

    summary = {
        "raw_total_rows": raw_row_count,
        "dedup_rows": dedup_row_count,
        "duplicate_timestamps_merged": duplicate_count,
        "missing_hours_interpolated": missing_hours_count,
        "clean_full_rows": clean_full_row_count,
        "clean_full_start": str(df_clean_full["Datetime"].min()),
        "clean_full_end": str(df_clean_full["Datetime"].max()),
        "selected_window_rows": num_samples,
        "selected_window_start": str(df_model["Datetime"].min()),
        "selected_window_end": str(df_model["Datetime"].max()),
        "seq_len": int(seq_len),
        "splits": [
            _subset_stats(df_clean_full, clean_full_row_count - seq_len, "Full_Cleaned_Series"),
            _subset_stats(df_model, num_samples - seq_len, "Selected_2Y_Window"),
            _subset_stats(train_df, len(X_train), "Train (70%)"),
            _subset_stats(val_df, len(X_val), "Validation (15%)"),
            _subset_stats(test_df, len(X_test), "Test (15%)"),
        ],
    }

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "scaler": scaler,
        "train_timestamps": train_timestamps,
        "val_timestamps": val_timestamps,
        "test_timestamps": test_timestamps,
        "summary": summary,
    }
