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
    epochs: int = 45,
    batch_size: int = 128,
    use_early_stopping: bool = False,
    patience: int = 8,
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
            - 'train_loss': List of training MSE values per epoch.
            - 'val_loss': List of validation MSE values per epoch.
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
                monitor="val_loss",
                patience=patience,
                min_delta=min_delta,
                restore_best_weights=True,
                verbose=0,
            )
        )

    if use_lr_scheduler:
        callbacks.append(
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=lr_factor,
                patience=lr_patience,
                min_lr=1e-5,
                verbose=0,
            )
        )

    start_time = time.perf_counter()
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

    train_loss = [float(v) for v in history_obj.history["loss"]]
    val_loss = [float(v) for v in history_obj.history["val_loss"]]
    best_idx = int(np.argmin(val_loss))
    selected_idx = best_idx if use_early_stopping else (len(val_loss) - 1)

    return {
        "train_loss": train_loss,
        "val_loss": val_loss,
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
