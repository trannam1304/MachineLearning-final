"""Global configuration and hyperparameters for the Final ML Project (Q1 FNN & Q2b LSTM)."""

from pathlib import Path

# ============================================================================
# Shared Project Paths & Reproducibility
# ============================================================================
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_PROCESSED_CSV: Path = DATA_DIR / "concrete_data.csv"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
TABLES_DIR: Path = OUTPUTS_DIR / "tables"

RANDOM_SEED: int = 42
DEFAULT_DPI: int = 300

# ============================================================================
# Question 1 — Feedforward Neural Network (FNN) Configuration [Hào - TV1, Quý - TV2]
# ============================================================================
UCI_CONCRETE_PAGE_URL: str = (
    "https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength"
)
UCI_CONCRETE_ZIP_URL: str = (
    "https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip"
)

CONCRETE_COLUMNS: list[str] = [
    "cement",
    "slag",
    "fly_ash",
    "water",
    "superplasticizer",
    "coarse_agg",
    "fine_agg",
    "age",
    "strength",
]

# Train / Validation / Test split ratios
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15

# FNN architecture & optimization (Input dim = 8; >= 2 hidden layers; Output dim = 1)
HIDDEN_DIMS: list[int] = [128, 64, 32]
ACTIVATION: str = "relu"
LEARNING_RATE: float = 0.003
EPOCHS: int = 1500
BATCH_SIZE: int | None = 32  # Set None for full-batch Gradient Descent

# Early Stopping (1c) & L2 Regularization (1d) hyperparameters
PATIENCE: int = 150
MIN_DELTA: float = 1e-4
LAMBDA_L2: float = 0.05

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
