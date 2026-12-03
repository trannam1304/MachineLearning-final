"""Feedforward Neural Network (FNN) implemented from scratch using NumPy only."""

from collections.abc import Callable
from typing import Any

import numpy as np

L2LossFn = Callable[[dict[str, np.ndarray], float, int], float]
L2GradFn = Callable[[np.ndarray, float, int], np.ndarray]


class FeedforwardNN:
    """Multi-layer Feedforward Neural Network implemented from scratch with NumPy."""

    def __init__(
        self,
        layer_dims: list[int],
        activation: str = "relu",
        lr: float = 0.01,
        lambda_l2: float = 0.0,
        seed: int = 42,
        l2_loss_fn: L2LossFn | None = None,
        l2_grad_fn: L2GradFn | None = None,
    ) -> None:
        """Initialize network architecture, parameters, and optimization settings.

        Args:
            layer_dims: Layer sizes including input, hidden (>= 2), and output layers.
            activation: Hidden activation function ('relu', 'tanh', or 'sigmoid').
            lr: Learning rate for Gradient Descent updates.
            lambda_l2: L2 regularization strength (0.0 disables regularization).
            seed: Random seed for reproducible weight initialization and shuffling.
            l2_loss_fn: Optional callback computing L2 penalty term (from regularization.py).
            l2_grad_fn: Optional callback computing L2 gradient term (from regularization.py).
        """
        if len(layer_dims) < 4:
            raise ValueError(
                "FNN must have at least 2 hidden layers (len(layer_dims) >= 4)."
            )
        if activation not in {"relu", "tanh", "sigmoid"}:
            raise ValueError(f"Unsupported activation: {activation}")

        self.layer_dims = list(layer_dims)
        self.num_layers = len(layer_dims) - 1
        self.activation = activation
        self.lr = float(lr)
        self.lambda_l2 = float(lambda_l2)
        self.seed = int(seed)
        self.l2_loss_fn = l2_loss_fn
        self.l2_grad_fn = l2_grad_fn

        self.weights: dict[str, np.ndarray] = self._init_parameters()

    def _init_parameters(self) -> dict[str, np.ndarray]:
        """Initialize weight matrices (He/Xavier) and zero bias vectors."""
        rng = np.random.default_rng(self.seed)
        params: dict[str, np.ndarray] = {}

        for layer_idx in range(1, self.num_layers + 1):
            n_in = self.layer_dims[layer_idx - 1]
            n_out = self.layer_dims[layer_idx]

            if layer_idx < self.num_layers and self.activation == "relu":
                scale = np.sqrt(2.0 / n_in)
            else:
                scale = np.sqrt(1.0 / n_in)

            params[f"W{layer_idx}"] = rng.normal(
                loc=0.0, scale=scale, size=(n_in, n_out)
            )
            params[f"b{layer_idx}"] = np.zeros((1, n_out), dtype=np.float64)

        return params

    def get_weights(self) -> dict[str, np.ndarray]:
        """Return deep copy of weights dict {'W1': ..., 'b1': ..., ...}."""
        return {key: val.copy() for key, val in self.weights.items()}

    def set_weights(self, weights: dict[str, np.ndarray]) -> None:
        """Load deep copy of weights dict into model parameters."""
        self.weights = {key: val.copy() for key, val in weights.items()}

    def _activate(self, z: np.ndarray) -> np.ndarray:
        """Apply hidden activation function element-wise."""
        if self.activation == "relu":
            return np.maximum(0.0, z)
        if self.activation == "tanh":
            return np.tanh(z)
        clipped = np.clip(z, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-clipped))

    def _activate_derivative(self, z: np.ndarray, a: np.ndarray) -> np.ndarray:
        """Compute element-wise derivative g'(Z) for hidden layers."""
        if self.activation == "relu":
            return (z > 0.0).astype(np.float64)
        if self.activation == "tanh":
            return 1.0 - a**2
        return a * (1.0 - a)

    def _forward_with_cache(
        self, X: np.ndarray
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Run forward propagation and store intermediate tensors for backprop."""
        cache: dict[str, np.ndarray] = {"A0": X}
        a_prev = X

        for layer_idx in range(1, self.num_layers + 1):
            w = self.weights[f"W{layer_idx}"]
            b = self.weights[f"b{layer_idx}"]
            z = a_prev @ w + b

            if layer_idx < self.num_layers:
                a = self._activate(z)
            else:
                # Linear output layer for regression
                a = z

            cache[f"Z{layer_idx}"] = z
            cache[f"A{layer_idx}"] = a
            a_prev = a

        return a_prev, cache

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Perform forward propagation without exposing cache.

        Args:
            X: Input feature matrix of shape (N, input_dim).

        Returns:
            Predictions of shape (N, output_dim).
        """
        y_pred, _ = self._forward_with_cache(np.asarray(X, dtype=np.float64))
        return y_pred

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict continuous regression targets for input matrix X."""
        return self.forward(X)

    def compute_mse(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute pure Mean Squared Error without regularization penalty."""
        return float(np.mean((y_pred - y_true) ** 2))

    def compute_objective(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute MSE plus optional L2 regularization term."""
        mse = self.compute_mse(y_true, y_pred)
        if self.lambda_l2 > 0.0 and self.l2_loss_fn is not None:
            l2_term = float(
                self.l2_loss_fn(self.weights, self.lambda_l2, len(y_true))
            )
            return mse + l2_term
        return mse

    def backward(
        self,
        y_true: np.ndarray,
        cache: dict[str, np.ndarray],
        l2_num_samples: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Compute gradients of the objective w.r.t. all weights and biases via Chain Rule.

        The L2 term is dW += (lambda_l2 / m_l2) * W with m_l2 = l2_num_samples
        (defaults to the number of rows of y_true). fit() passes the full training
        set size so the gradient matches the penalty used in compute_objective.

        Args:
            y_true: Ground-truth targets of shape (m, 1).
            cache: Forward propagation cache containing A0..AL and Z1..ZL.

        Returns:
            Dictionary mapping 'dW{l}' and 'db{l}' to gradient arrays.
        """
        num_samples = y_true.shape[0]
        l2_m = num_samples if l2_num_samples is None else int(l2_num_samples)
        grads: dict[str, np.ndarray] = {}

        y_pred = cache[f"A{self.num_layers}"]
        # Derivative of MSE = (1/m) * sum((y_pred - y_true)^2) w.r.t. linear output Z_L
        dz = (2.0 / num_samples) * (y_pred - y_true)

        for layer_idx in range(self.num_layers, 0, -1):
            a_prev = cache[f"A{layer_idx - 1}"]
            w = self.weights[f"W{layer_idx}"]

            dw = a_prev.T @ dz
            db = np.sum(dz, axis=0, keepdims=True)

            if self.lambda_l2 > 0.0 and self.l2_grad_fn is not None:
                dw = dw + self.l2_grad_fn(w, self.lambda_l2, l2_m)

            grads[f"dW{layer_idx}"] = dw
            grads[f"db{layer_idx}"] = db

            if layer_idx > 1:
                da_prev = dz @ w.T
                z_prev = cache[f"Z{layer_idx - 1}"]
                a_prev_layer = cache[f"A{layer_idx - 1}"]
                dz = da_prev * self._activate_derivative(z_prev, a_prev_layer)

        return grads

    def _update_parameters(self, grads: dict[str, np.ndarray]) -> None:
        """Update all weights and biases using Gradient Descent."""
        for layer_idx in range(1, self.num_layers + 1):
            self.weights[f"W{layer_idx}"] -= self.lr * grads[f"dW{layer_idx}"]
            self.weights[f"b{layer_idx}"] -= self.lr * grads[f"db{layer_idx}"]

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 500,
        batch_size: int | None = None,
        early_stopping: Any | None = None,
    ) -> dict[str, list[float]]:
        """Train FNN via Gradient Descent and track Training & Validation MSE loss.

        Args:
            X_train: Standardized training features of shape (N_train, d).
            y_train: Training targets of shape (N_train, 1).
            X_val: Standardized validation features of shape (N_val, d).
            y_val: Validation targets of shape (N_val, 1).
            epochs: Maximum number of training epochs.
            batch_size: Mini-batch size; if None, uses full-batch Gradient Descent.
            early_stopping: Optional EarlyStopping instance implementing step/restore_best_weights.

        Returns:
            Dictionary containing per-epoch 'train_loss', 'val_loss', and 'train_objective'.
        """
        if self.lambda_l2 > 0.0 and (self.l2_loss_fn is None or self.l2_grad_fn is None):
            raise ValueError(
                "lambda_l2 > 0 requires l2_loss_fn and l2_grad_fn callbacks."
            )

        X_tr = np.asarray(X_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.float64).reshape(-1, 1)
        X_v = np.asarray(X_val, dtype=np.float64)
        y_v = np.asarray(y_val, dtype=np.float64).reshape(-1, 1)

        rng = np.random.default_rng(self.seed)
        num_train = X_tr.shape[0]
        eff_batch_size = num_train if batch_size is None else int(batch_size)

        history: dict[str, list[float]] = {
            "train_loss": [],
            "val_loss": [],
            "train_objective": [],
        }

        for epoch in range(1, epochs + 1):
            indices = rng.permutation(num_train)
            X_shuffled = X_tr[indices]
            y_shuffled = y_tr[indices]

            for start in range(0, num_train, eff_batch_size):
                end = start + eff_batch_size
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                _, cache = self._forward_with_cache(X_batch)
                grads = self.backward(y_batch, cache, l2_num_samples=num_train)
                self._update_parameters(grads)

            y_train_pred = self.predict(X_tr)
            y_val_pred = self.predict(X_v)

            train_mse = self.compute_mse(y_tr, y_train_pred)
            train_obj = self.compute_objective(y_tr, y_train_pred)
            val_mse = self.compute_mse(y_v, y_val_pred)

            history["train_loss"].append(train_mse)
            history["val_loss"].append(val_mse)
            history["train_objective"].append(train_obj)

            if early_stopping is not None:
                should_stop = early_stopping.step(epoch, val_mse, self.get_weights())
                if should_stop:
                    best_weights = early_stopping.restore_best_weights()
                    if best_weights is not None:
                        self.set_weights(best_weights)
                    break

        if early_stopping is not None:
            best_weights = early_stopping.restore_best_weights()
            if best_weights is not None:
                self.set_weights(best_weights)

        return history
