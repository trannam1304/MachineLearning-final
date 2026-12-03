"""Finite-difference gradient verification for FeedforwardNN backpropagation."""

import numpy as np

from src.q1_fnn.fnn_model import FeedforwardNN
from src.q1_fnn.regularization import compute_l2_grad, compute_l2_loss


def verify_gradients(
    activation: str = "tanh", eps: float = 1e-7, lambda_l2: float = 0.0
) -> float:
    """Compare analytical backpropagation gradients against central finite differences.

    Args:
        activation: Activation function to test ('tanh', 'sigmoid', or 'relu').
        eps: Perturbation step size for numerical derivative approximation.

    Returns:
        Maximum relative error across all weight matrices and bias vectors.
    """
    rng = np.random.default_rng(42)
    X_sample = rng.normal(size=(12, 8))
    y_sample = rng.normal(size=(12, 1))

    model = FeedforwardNN(
        layer_dims=[8, 10, 6, 1],
        activation=activation,
        lr=0.01,
        lambda_l2=lambda_l2,
        seed=42,
        l2_loss_fn=compute_l2_loss if lambda_l2 > 0.0 else None,
        l2_grad_fn=compute_l2_grad if lambda_l2 > 0.0 else None,
    )

    _, cache = model._forward_with_cache(X_sample)
    analytical_grads = model.backward(y_sample, cache)

    grad_vec_analytical: list[float] = []
    grad_vec_numerical: list[float] = []

    for key, param in model.weights.items():
        grad_key = f"d{key}"
        analytical_arr = analytical_grads[grad_key]
        it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])

        while not it.finished:
            idx = it.multi_index
            orig_val = float(param[idx])

            param[idx] = orig_val + eps
            loss_plus = model.compute_objective(y_sample, model.forward(X_sample))

            param[idx] = orig_val - eps
            loss_minus = model.compute_objective(y_sample, model.forward(X_sample))

            param[idx] = orig_val
            num_grad = (loss_plus - loss_minus) / (2.0 * eps)

            grad_vec_numerical.append(num_grad)
            grad_vec_analytical.append(float(analytical_arr[idx]))
            it.iternext()

    num_arr = np.asarray(grad_vec_numerical, dtype=np.float64)
    ana_arr = np.asarray(grad_vec_analytical, dtype=np.float64)

    rel_error = float(
        np.linalg.norm(ana_arr - num_arr)
        / (np.linalg.norm(ana_arr) + np.linalg.norm(num_arr) + 1e-12)
    )
    return rel_error


def main() -> None:
    """Run gradient checks across supported activations."""
    for lam in [0.0, 0.5]:
        for act in ["tanh", "sigmoid", "relu"]:
            rel_err = verify_gradients(activation=act, lambda_l2=lam)
            status = "PASS" if rel_err < 1e-7 else "FAIL"
            print(
                f"Gradient check [{act:<7}, lambda_l2={lam:<4}] -> "
                f"relative error = {rel_err:.3e} [{status}]"
            )
            assert rel_err < 1e-7, f"Gradient check failed for {act}, lam={lam}: {rel_err}"


if __name__ == "__main__":
    main()

