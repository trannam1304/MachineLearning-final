"""Experiment runner for Question 1: FNN Regression, Early Stopping, and L2 Regularization."""

import pandas as pd

from configs.config import (
    ACTIVATION,
    BATCH_SIZE,
    DEFAULT_DPI,
    EPOCHS,
    FIGURES_DIR,
    HIDDEN_DIMS,
    LAMBDA_L2,
    LEARNING_RATE,
    MIN_DELTA,
    PATIENCE,
    RANDOM_SEED,
    TABLES_DIR,
)
from src.q1_fnn.data_loader import load_concrete_data
from src.q1_fnn.fnn_model import FeedforwardNN
from src.q1_fnn.metrics import compute_regression_metrics
from utils.plotting import (
    plot_learning_curve,
    plot_prediction_comparison,
    plot_q1_metrics_comparison,
    plot_validation_comparison,
)

# Dynamically detect TV2 (Quý) modules once delivered into src/q1_fnn/
try:
    from src.q1_fnn.early_stopping import EarlyStopping
except ImportError:
    EarlyStopping = None

try:
    from src.q1_fnn.regularization import compute_l2_grad, compute_l2_loss
except ImportError:
    compute_l2_loss = None
    compute_l2_grad = None


def evaluate_all_splits(
    model: FeedforwardNN,
    data: dict[str, object],
    config_name: str,
) -> dict[str, object]:
    """Compute Train, Validation, and Test regression metrics for a trained model."""
    train_metrics = compute_regression_metrics(
        data["y_train"], model.predict(data["X_train"])
    )
    val_metrics = compute_regression_metrics(
        data["y_val"], model.predict(data["X_val"])
    )
    test_metrics = compute_regression_metrics(
        data["y_test"], model.predict(data["X_test"])
    )

    return {
        "Config": config_name,
        "Train_MSE": round(train_metrics["mse"], 4),
        "Val_MSE": round(val_metrics["mse"], 4),
        "Test_MSE": round(test_metrics["mse"], 4),
        "Test_RMSE": round(test_metrics["rmse"], 4),
        "Test_MAE": round(test_metrics["mae"], 4),
    }


def main() -> None:
    """Run available Question 1 experiments and save tables and high-DPI figures."""
    data = load_concrete_data()
    input_dim = data["X_train"].shape[1]
    layer_dims = [input_dim, *HIDDEN_DIMS, 1]

    print(
        f"Dataset Concrete (UCI #165): total={data['num_total']} | "
        f"Train={len(data['X_train'])}, Val={len(data['X_val'])}, Test={len(data['X_test'])}"
    )
    print(f"Architecture: {layer_dims} | activation={ACTIVATION} | lr={LEARNING_RATE}")

    experiments: list[dict[str, object]] = [
        {
            "key": "config1_baseline",
            "label": "(i) FNN Baseline",
            "use_es": False,
            "use_l2": False,
        },
        {
            "key": "config2_early_stopping",
            "label": "(ii) FNN + Early Stopping",
            "use_es": True,
            "use_l2": False,
        },
        {
            "key": "config3_l2",
            "label": "(iii) FNN + L2 Regularization",
            "use_es": False,
            "use_l2": True,
        },
        {
            "key": "config4_es_l2",
            "label": "(iv) FNN + Early Stopping + L2",
            "use_es": True,
            "use_l2": True,
        },
    ]

    results: list[dict[str, object]] = []
    histories: dict[str, dict[str, list[float]]] = {}
    test_preds: dict[str, object] = {}

    for exp in experiments:
        use_es = bool(exp["use_es"])
        use_l2 = bool(exp["use_l2"])
        label = str(exp["label"])
        key = str(exp["key"])

        if use_es and EarlyStopping is None:
            print(f"[SKIP] {label} -> Waiting for src/q1_fnn/early_stopping.py (Quý - TV2)")
            continue
        if use_l2 and (compute_l2_loss is None or compute_l2_grad is None):
            print(f"[SKIP] {label} -> Waiting for src/q1_fnn/regularization.py (Quý - TV2)")
            continue

        es_callback = (
            EarlyStopping(patience=PATIENCE, min_delta=MIN_DELTA) if use_es else None
        )
        model = FeedforwardNN(
            layer_dims=layer_dims,
            activation=ACTIVATION,
            lr=LEARNING_RATE,
            lambda_l2=LAMBDA_L2 if use_l2 else 0.0,
            seed=RANDOM_SEED,
            l2_loss_fn=compute_l2_loss if use_l2 else None,
            l2_grad_fn=compute_l2_grad if use_l2 else None,
        )

        history = model.fit(
            data["X_train"],
            data["y_train"],
            data["X_val"],
            data["y_val"],
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            early_stopping=es_callback,
        )
        histories[label] = history

        row = evaluate_all_splits(model, data, label)
        row["Epochs_Ran"] = len(history["train_loss"])
        row["Best_Epoch"] = (
            es_callback.best_epoch if es_callback is not None else len(history["train_loss"])
        )
        results.append(row)

        plot_learning_curve(
            train_loss=history["train_loss"],
            val_loss=history["val_loss"],
            title=f"Learning Curve - {label}",
            save_path=FIGURES_DIR / f"q1_{key}_loss.png",
            best_epoch=es_callback.best_epoch if es_callback is not None else None,
            dpi=DEFAULT_DPI,
        )

        test_preds[label] = model.predict(data["X_test"])

    if (
        "(i) FNN Baseline" in test_preds
        and "(ii) FNN + Early Stopping" in test_preds
        and "(iii) FNN + L2 Regularization" in test_preds
    ):
        plot_prediction_comparison(
            y_true=data["y_test"],
            baseline_pred=test_preds["(i) FNN Baseline"],
            es_pred=test_preds["(ii) FNN + Early Stopping"],
            best_pred=test_preds["(iii) FNN + L2 Regularization"],
            best_label="(iii) FNN + L2 Regularization",
            save_path=FIGURES_DIR / "q1_pred_comparison.png",
            dpi=DEFAULT_DPI,
        )

    if len(histories) > 1:
        plot_validation_comparison(
            histories=histories,
            title="Validation Loss Comparison Across FNN Configurations",
            save_path=FIGURES_DIR / "q1_validation_comparison.png",
            dpi=DEFAULT_DPI,
        )
        plot_q1_metrics_comparison(
            results=results,
            save_path=FIGURES_DIR / "q1_metrics_comparison.png",
            dpi=DEFAULT_DPI,
        )

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    results_df = pd.DataFrame(results)
    results_df.to_csv(TABLES_DIR / "q1_results.csv", index=False)

    print("\n=== Question 1 Results Summary ===")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
