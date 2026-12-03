"""Training loop and inverse-scaled physical-unit evaluation for Q2b LSTM models."""

from __future__ import annotations

import time

import numpy as np
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def train_forecaster(
    model: tf.keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 100,
    batch_size: int = 128,
    use_early_stopping: bool = False,
    patience: int = 10,
    min_delta: float = 1e-5,
    use_lr_scheduler: bool = False,
    lr_factor: float = 0.5,
    lr_patience: int = 4,
    verbose: int = 0,
) -> dict[str, object]:
    """Train a Keras LSTM forecaster and record loss curves and timing metadata.

    Args:
        model: Compiled tf.keras.Model to train.
        X_train: Training input tensor of shape (N_train, seq_len, num_features).
        y_train: Training target vector of shape (N_train,).
        X_val: Validation input tensor of shape (N_val, seq_len, num_features).
        y_val: Validation target vector of shape (N_val,).
        epochs: Maximum number of training epochs.
        batch_size: Mini-batch size for Adam optimization.
        use_early_stopping: Whether to enable EarlyStopping with best-weight restoration.
        patience: Number of epochs with no val_loss improvement before stopping.
        min_delta: Minimum decrease in val_loss to qualify as an improvement.
        use_lr_scheduler: Whether to enable ReduceLROnPlateau on validation loss.
        lr_factor: Factor by which the learning rate will be reduced on plateau.
        lr_patience: Number of epochs with no improvement before reducing learning rate.
        verbose: Keras fit verbosity level (0 = silent, 1 = progress bar, 2 = one line/epoch).

    Returns:
        Dictionary containing:
            - 'train_loss': Per-epoch PURE training MSE (scaled units, no L2 penalty).
            - 'val_loss': Per-epoch PURE validation MSE (scaled units, no L2 penalty).
            - 'train_total_loss': Per-epoch Keras total training loss (MSE + L2 penalty).
            - 'val_total_loss': Per-epoch Keras total validation loss (MSE + L2 penalty).
            - 'epochs_run': Total epochs executed.
            - 'best_epoch': 1-based epoch index achieving lowest validation loss.
            - 'train_loss_final': Training loss at the final/selected epoch.
            - 'val_loss_best': Minimum validation loss achieved.
            - 'val_loss_final': Validation loss at the last executed epoch.
            - 'train_time_sec': Wall-clock training duration in seconds.
            - 'num_params': Total trainable parameters of the model.
    """
    callbacks: list[tf.keras.callbacks.Callback] = []

    if use_early_stopping:
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor="val_mse",
                patience=patience,
                min_delta=min_delta,
                restore_best_weights=True,
                verbose=0,
            )
        )

    if use_lr_scheduler:
        callbacks.append(
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_mse",
                factor=lr_factor,
                patience=lr_patience,
                min_lr=1e-5,
                verbose=0,
            )
        )

    start_time = time.perf_counter()
    # shuffle=False keeps the chronological order of the training windows inside every epoch.
    # Time-series samples are temporally correlated, so the order is preserved to mimic real
    # forecasting. Windows are already self-contained (each holds its own seq_len history), so
    # no information leaks between samples; the split itself is chronological as well.
    history_obj = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        callbacks=callbacks,
        verbose=verbose,
    )
    elapsed_sec = float(time.perf_counter() - start_time)

    # Pure MSE (metric) is used for curves and model selection; total loss adds the L2 penalty.
    train_loss = [float(v) for v in history_obj.history["mse"]]
    val_loss = [float(v) for v in history_obj.history["val_mse"]]
    train_total_loss = [float(v) for v in history_obj.history["loss"]]
    val_total_loss = [float(v) for v in history_obj.history["val_loss"]]
    best_idx = int(np.argmin(val_loss))
    selected_idx = best_idx if use_early_stopping else (len(val_loss) - 1)

    return {
        "train_loss": train_loss,
        "val_loss": val_loss,
        "train_total_loss": train_total_loss,
        "val_total_loss": val_total_loss,
        "epochs_run": int(len(train_loss)),
        "best_epoch": int(best_idx + 1),
        "selected_epoch": int(selected_idx + 1),
        "train_loss_final": float(train_loss[selected_idx]),
        "val_loss_best": float(val_loss[best_idx]),
        "val_loss_final": float(val_loss[-1]),
        "train_time_sec": elapsed_sec,
        "num_params": int(model.count_params()),
    }


def evaluate_forecaster(
    model: object,
    X_test: np.ndarray,
    y_test: np.ndarray,
    scaler: object | None = None,
) -> dict[str, object]:
    """Inverse-transform predictions if scaler is given, then compute regression metrics.

    Args:
        model: Trained forecaster exposing a .predict(X) method.
        X_test: Test input sequences of shape (N_test, seq_len, num_features).
        y_test: Ground-truth test targets of shape (N_test,) or (N_test, 1).
        scaler: Fitted scaler (e.g., MinMaxScaler) to inverse-transform predictions
            and ground-truth targets back to physical Megawatt (MW) units.

    Returns:
        Dictionary with keys:
            - 'mse': float (Mean Squared Error in MW^2 if scaler provided)
            - 'rmse': float (Root Mean Squared Error in MW)
            - 'mae': float (Mean Absolute Error in MW)
            - 'r2': float (Coefficient of Determination R^2)
            - 'y_true': np.ndarray of shape (N_test,)
            - 'y_pred': np.ndarray of shape (N_test,)
    """
    y_pred_raw = model.predict(X_test, verbose=0)  # type: ignore[union-attr]
    y_pred_2d = np.asarray(y_pred_raw, dtype=np.float64).reshape(-1, 1)
    y_true_2d = np.asarray(y_test, dtype=np.float64).reshape(-1, 1)

    if scaler is not None:
        y_pred_eval = scaler.inverse_transform(y_pred_2d).ravel()  # type: ignore[union-attr]
        y_true_eval = scaler.inverse_transform(y_true_2d).ravel()  # type: ignore[union-attr]
    else:
        y_pred_eval = y_pred_2d.ravel()
        y_true_eval = y_true_2d.ravel()

    mse_val = float(mean_squared_error(y_true_eval, y_pred_eval))
    rmse_val = float(np.sqrt(mse_val))
    mae_val = float(mean_absolute_error(y_true_eval, y_pred_eval))
    r2_val = float(r2_score(y_true_eval, y_pred_eval))

    return {
        "mse": mse_val,
        "rmse": rmse_val,
        "mae": mae_val,
        "r2": r2_val,
        "y_true": y_true_eval,
        "y_pred": y_pred_eval,
    }


def compute_pure_mse(
    model: object,
    X: np.ndarray,
    y: np.ndarray,
    mw_scale: float = 1.0,
    batch_size: int = 1024,
) -> dict[str, float]:
    """Compute the pure MSE (no L2 penalty, no dropout) of a model in inference mode.

    Args:
        model: Trained forecaster exposing a .predict(X) method.
        X: Input sequences of shape (N, seq_len, num_features).
        y: Scaled targets of shape (N,).
        mw_scale: Data range (max - min) of the training target in MW, used to convert the
            scaled MSE to physical MW^2 units: MSE_MW2 = MSE_scaled * mw_scale ** 2.
        batch_size: Prediction batch size.

    Returns:
        Dictionary with 'mse_scaled' (scaled units) and 'mse_mw2' (MW^2).
    """
    y_pred = np.asarray(
        model.predict(X, batch_size=batch_size, verbose=0),  # type: ignore[union-attr]
        dtype=np.float64,
    ).ravel()
    y_true = np.asarray(y, dtype=np.float64).ravel()
    mse_scaled = float(np.mean((y_true - y_pred) ** 2))
    return {"mse_scaled": mse_scaled, "mse_mw2": mse_scaled * float(mw_scale) ** 2}
