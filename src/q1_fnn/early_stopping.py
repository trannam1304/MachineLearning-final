"""Early Stopping module implemented from scratch with NumPy for Question 1 (FNN).

Author: Nguyen Trong Quy (TV2 - MSSV: 52400230)
"""

from __future__ import annotations

import numpy as np


class EarlyStopping:
    """Monitor validation loss and store/restore the best model weights.

    Attributes:
        patience: Number of epochs with no meaningful improvement after which
            training will be stopped.
        min_delta: Minimum decrease in monitored validation loss to qualify as
            an improvement.
        best_loss: Best (lowest) validation loss observed so far.
        best_epoch: Epoch index at which the best validation loss occurred.
        counter: Number of consecutive epochs without improvement since best_epoch.
        best_weights: Deep copy of the model weights dictionary at best_epoch.
    """

    def __init__(self, patience: int = 20, min_delta: float = 1e-4) -> None:
        """Initialize the EarlyStopping tracker.

        Args:
            patience: Maximum number of epochs to wait for an improvement before
                stopping. Must be >= 1.
            min_delta: Minimum reduction in validation loss required to reset the
                patience counter. Must be >= 0.0.

        Raises:
            ValueError: If `patience < 1` or `min_delta < 0.0`.
        """
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}.")
        if min_delta < 0.0:
            raise ValueError(f"min_delta must be >= 0.0, got {min_delta}.")

        self.patience: int = int(patience)
        self.min_delta: float = float(min_delta)
        self.best_loss: float = float("inf")
        self.best_epoch: int = 0
        self.counter: int = 0
        self.best_weights: dict[str, np.ndarray] | None = None

    @staticmethod
    def _clone_weights(weights: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Create an independent deep copy of a NumPy weight dictionary.

        Args:
            weights: Dictionary mapping parameter names ('W1', 'b1', ...) to
                NumPy arrays.

        Returns:
            New dictionary with copied NumPy arrays so in-place updates during
            training do not mutate stored weights.
        """
        return {key: np.array(val, dtype=float, copy=True) for key, val in weights.items()}

    def step(
        self,
        epoch: int,
        val_loss: float,
        weights: dict[str, np.ndarray],
    ) -> bool:
        """Update early stopping state on the current epoch's validation loss.

        Saves a deep copy of `weights` if `val_loss < self.best_loss - self.min_delta`.
        Returns True when training should stop (`self.counter >= self.patience`).

        Args:
            epoch: Current epoch index (0-based or 1-based).
            val_loss: Validation loss value computed at the end of `epoch`.
            weights: Current model parameter dictionary {'W1': ..., 'b1': ..., ...}.

        Returns:
            True if the patience threshold has been reached and training should
            terminate; False otherwise.
        """
        current_loss = float(val_loss)
        if current_loss < self.best_loss - self.min_delta:
            self.best_loss = current_loss
            self.best_epoch = int(epoch)
            self.counter = 0
            self.best_weights = self._clone_weights(weights)
            return False

        self.counter += 1
        return self.counter >= self.patience

    def restore_best_weights(self) -> dict[str, np.ndarray] | None:
        """Return a deep copy of the best saved weights.

        Returns:
            Deep copy of `self.best_weights` if at least one improvement was
            recorded, or None if `step` has not recorded valid weights yet.
        """
        if self.best_weights is None:
            return None
        return self._clone_weights(self.best_weights)


if __name__ == "__main__":
    # Self-test for EarlyStopping logic and deep-copy safety
    es = EarlyStopping(patience=3, min_delta=1e-3)
    dummy_weights = {
        "W1": np.array([[1.0, 2.0], [3.0, 4.0]]),
        "b1": np.array([[0.1, 0.2]]),
    }

    simulated_val_losses = [0.5000, 0.4500, 0.4495, 0.4600, 0.4700]
    stop_epoch = -1

    for ep, loss in enumerate(simulated_val_losses, start=1):
        # Simulate in-place parameter update before step
        dummy_weights["W1"] += 1.0
        should_stop = es.step(epoch=ep, val_loss=loss, weights=dummy_weights)
        if should_stop:
            stop_epoch = ep
            break

    restored = es.restore_best_weights()
    assert stop_epoch == 5, f"Expected stop at epoch 5, got {stop_epoch}"
    assert es.best_epoch == 2, f"Expected best_epoch == 2, got {es.best_epoch}"
    assert np.isclose(es.best_loss, 0.4500), f"Expected best_loss == 0.45, got {es.best_loss}"
    assert restored is not None
    # At epoch 2, W1 was incremented twice (+2.0 from initial [[1, 2], [3, 4]])
    expected_w1 = np.array([[3.0, 4.0], [5.0, 6.0]])
    assert np.allclose(restored["W1"], expected_w1), "Deep-copy restoration mismatch!"
    print("[OK] early_stopping.py self-test passed successfully.")
