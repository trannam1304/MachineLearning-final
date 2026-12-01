"""L2 Regularization (Weight Decay) module implemented from scratch with NumPy.

Mathematical convention (consistent with Section 1d of the report):
    L_L2(W) = (lambda / (2 * m)) * sum_{l=1}^{L} ||W^{[l]}||_F^2
    d(L_L2) / dW^{[l]} = (lambda / m) * W^{[l]}

Bias vectors b^{[l]} are excluded from the L2 penalty.

Author: Nguyen Trong Quy (TV2 - MSSV: 52400230)
"""

from __future__ import annotations

import numpy as np


def compute_l2_loss(
    weights: dict[str, np.ndarray],
    lambda_l2: float,
    num_samples: int,
) -> float:
    """Compute L2 penalty term added to MSE objective (apply to W* only, not b*).

    Formula:
        L_L2 = (lambda_l2 / (2 * num_samples)) * sum_{l=1}^{L} ||W^{[l]}||_F^2

    Args:
        weights: Dictionary mapping parameter names ('W1', 'b1', 'W2', 'b2', ...)
            to NumPy arrays. Only keys starting with 'W' are penalized.
        lambda_l2: Non-negative L2 regularization strength (lambda).
        num_samples: Number of samples (m or N) used to normalize the penalty.

    Returns:
        Scalar float representing the L2 regularization loss term.

    Raises:
        ValueError: If `num_samples <= 0` or `lambda_l2 < 0.0`.
    """
    if num_samples <= 0:
        raise ValueError(f"num_samples must be a positive integer, got {num_samples}.")
    if lambda_l2 < 0.0:
        raise ValueError(f"lambda_l2 must be non-negative, got {lambda_l2}.")
    if lambda_l2 == 0.0:
        return 0.0

    squared_norm_sum = 0.0
    for key, param in weights.items():
        if key.startswith("W"):
            squared_norm_sum += float(np.sum(np.square(param)))

    return float((lambda_l2 / (2.0 * num_samples)) * squared_norm_sum)


def compute_l2_grad(
    weight_matrix: np.ndarray,
    lambda_l2: float,
    num_samples: int,
) -> np.ndarray:
    """Compute L2 gradient contribution d(L2)/dW matching the loss definition.

    Formula:
        d(L_L2) / dW^{[l]} = (lambda_l2 / num_samples) * W^{[l]}

    Args:
        weight_matrix: Weight matrix W^{[l]} of shape (n_{l-1}, n_l).
        lambda_l2: Non-negative L2 regularization strength (lambda).
        num_samples: Number of samples (m or N) matching the loss normalization.

    Returns:
        NumPy array of the same shape as `weight_matrix` containing the L2
        gradient contribution.

    Raises:
        ValueError: If `num_samples <= 0` or `lambda_l2 < 0.0`.
    """
    if num_samples <= 0:
        raise ValueError(f"num_samples must be a positive integer, got {num_samples}.")
    if lambda_l2 < 0.0:
        raise ValueError(f"lambda_l2 must be non-negative, got {lambda_l2}.")
    if lambda_l2 == 0.0:
        return np.zeros_like(weight_matrix, dtype=float)

    return (float(lambda_l2) / float(num_samples)) * np.asarray(weight_matrix, dtype=float)


if __name__ == "__main__":
    # Numerical gradient check (finite difference) to verify d(L2)/dW matches L2 loss
    rng = np.random.default_rng(seed=42)
    test_weights = {
        "W1": rng.normal(size=(8, 16)),
        "b1": rng.normal(size=(1, 16)),
        "W2": rng.normal(size=(16, 1)),
        "b2": rng.normal(size=(1, 1)),
    }
    test_lambda = 0.05
    test_m = 64
    eps = 1e-6

    analytical_grad_w1 = compute_l2_grad(test_weights["W1"], test_lambda, test_m)
    numerical_grad_w1 = np.zeros_like(test_weights["W1"])

    for i in range(test_weights["W1"].shape[0]):
        for j in range(test_weights["W1"].shape[1]):
            orig = test_weights["W1"][i, j]
            test_weights["W1"][i, j] = orig + eps
            loss_plus = compute_l2_loss(test_weights, test_lambda, test_m)
            test_weights["W1"][i, j] = orig - eps
            loss_minus = compute_l2_loss(test_weights, test_lambda, test_m)
            test_weights["W1"][i, j] = orig
            numerical_grad_w1[i, j] = (loss_plus - loss_minus) / (2.0 * eps)

    max_diff = float(np.max(np.abs(analytical_grad_w1 - numerical_grad_w1)))
    assert max_diff < 1e-10, f"Gradient check failed! max_diff = {max_diff}"

    # Verify bias b1 does not affect compute_l2_loss
    loss_before = compute_l2_loss(test_weights, test_lambda, test_m)
    test_weights["b1"] += 100.0
    loss_after = compute_l2_loss(test_weights, test_lambda, test_m)
    assert np.isclose(loss_before, loss_after), "Bias b1 must not be penalized by L2!"
    print(f"[OK] regularization.py self-test passed (max grad diff = {max_diff:.2e}).")
