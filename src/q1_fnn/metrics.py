"""Evaluation metrics for regression models in Question 1."""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute MSE, RMSE, MAE, and R2 for regression evaluation.

    Args:
        y_true: Ground-truth target array of shape (N,) or (N, 1).
        y_pred: Predicted target array of shape (N,) or (N, 1).

    Returns:
        Dictionary containing keys 'mse', 'rmse', 'mae', and 'r2'.
    """
    y_true_flat = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred_flat = np.asarray(y_pred, dtype=np.float64).ravel()

    mse = float(mean_squared_error(y_true_flat, y_pred_flat))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true_flat, y_pred_flat))

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": float(r2_score(y_true_flat, y_pred_flat)),
    }
