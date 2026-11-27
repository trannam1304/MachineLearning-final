"""Global configuration and hyperparameters for the Final ML Project."""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
FIGURES_DIR: Path = PROJECT_ROOT / "outputs" / "figures"
TABLES_DIR: Path = PROJECT_ROOT / "outputs" / "tables"

RANDOM_SEED: int = 42

# ============================================================================
# Question 2b — Long Short-Term Memory (LSTM) Configuration [Nam - TV3]
# ============================================================================
Q2_LSTM_CONFIG: dict[str, object] = {
    "random_seed": RANDOM_SEED,
    "csv_path": DATA_RAW_DIR / "PJME_hourly.csv",
    "target_col": "PJME_MW",
    # Use recent 2-year continuous hourly window (17,520 hours: Aug 2016 - Aug 2018)
    # for fast, stable CPU training and reproducible comparison across 3 models.
    "recent_hours": 17520,
    "seq_len": 24,
    "train_ratio": 0.70,
    "val_ratio": 0.15,
    "test_ratio": 0.15,
    "batch_size": 128,
    "baseline": {
        "name": "(1) LSTM Baseline",
        "hidden_size": 64,
        "dense_units": 64,
        "dropout_rate": 0.0,
        "l2_reg": 0.0,
        "lr": 2e-3,
        "epochs": 40,
        "use_early_stopping": False,
        "use_lr_scheduler": False,
    },
    "regularized": {
        "name": "(2) LSTM + Giảm Overfitting",
        "hidden_size": 64,
        "dense_units": 64,
        "dropout_rate": 0.1,
        "l2_reg": 1e-6,
        "lr": 2e-3,
        "epochs": 40,
        "use_early_stopping": True,
        "patience": 8,
        "min_delta": 1e-6,
        "use_lr_scheduler": True,
        "lr_factor": 0.5,
        "lr_patience": 4,
    },
    "extended": {
        "name": "(3) Stacked LSTM (2b-c)",
        "hidden_sizes": (64, 64),
        "dense_units": 64,
        "dropout_rate": 0.1,
        "l2_reg": 1e-6,
        "lr": 3e-3,
        "epochs": 40,
        "bidirectional": False,
        "use_early_stopping": True,
        "patience": 8,
        "min_delta": 1e-6,
        "use_lr_scheduler": True,
        "lr_factor": 0.5,
        "lr_patience": 4,
    },
}
