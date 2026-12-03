"""Experiment runner for Question 1: FNN Regression, Early Stopping, and L2 Regularization.

Usage:
    python run_q1.py          # multi-seed experiments with the tuned hyperparameters
    python run_q1.py --tune   # validation-only tuning of lambda_l2, patience, min_delta

All hyperparameter selection uses Validation MSE only; the Test set is never used for tuning.
"""

import argparse

import numpy as np
import pandas as pd

from configs.config import (
    ACTIVATION,
    BATCH_SIZE,
    DEFAULT_DPI,
    EPOCHS,
    FIGURES_DIR,
    HIDDEN_DIMS,
    LEARNING_RATE,
    TABLES_DIR,
)
from src.q1_fnn.data_loader import load_concrete_data
from src.q1_fnn.early_stopping import EarlyStopping
from src.q1_fnn.fnn_model import FeedforwardNN
from src.q1_fnn.metrics import compute_regression_metrics
from src.q1_fnn.regularization import compute_l2_grad, compute_l2_loss
from utils.plotting import (
    plot_learning_curve,
    plot_prediction_comparison,
    plot_q1_metrics_comparison,
    plot_validation_comparison,
)

SEEDS: list[int] = [42, 0, 1, 2, 3]
REPRESENTATIVE_SEED: int = 42

# Hyperparameters selected by `python run_q1.py --tune` (Validation MSE only).
TUNED_LAMBDA_L2: float = 5.0
TUNED_PATIENCE: int = 300
TUNED_MIN_DELTA: float = 0.0

# Tuning grids
LAMBDA_GRID: list[float] = [0.0, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]
PATIENCE_GRID: list[int] = [25, 50, 100, 150, 200, 300]
MIN_DELTA_GRID: list[float] = [0.0, 1e-4, 1e-3, 1e-2]
# Prefer the smallest patience whose mean Val MSE is within this fraction of the best.
PATIENCE_TOLERANCE: float = 0.01

NO_ES = "\u2014"  # em dash marks "not applicable" when Early Stopping is disabled

EXPERIMENTS: list[dict[str, object]] = [
    {"key": "config1_baseline", "label": "(i) FNN Baseline", "use_es": False, "use_l2": False},
    {"key": "config2_early_stopping", "label": "(ii) FNN + Early Stopping", "use_es": True, "use_l2": False},
    {"key": "config3_l2", "label": "(iii) FNN + L2 Regularization", "use_es": False, "use_l2": True},
    {"key": "config4_es_l2", "label": "(iv) FNN + Early Stopping + L2", "use_es": True, "use_l2": True},
]

METRIC_COLS: list[str] = ["Train_MSE", "Val_MSE", "Test_MSE", "Test_RMSE", "Test_MAE", "Test_R2"]


def build_model(layer_dims: list[int], seed: int, lambda_l2: float) -> FeedforwardNN:
    """Create an FNN, attaching the L2 callbacks only when lambda_l2 > 0."""
    use_l2 = lambda_l2 > 0.0
    return FeedforwardNN(
        layer_dims=layer_dims,
        activation=ACTIVATION,
        lr=LEARNING_RATE,
        lambda_l2=lambda_l2,
        seed=seed,
        l2_loss_fn=compute_l2_loss if use_l2 else None,
        l2_grad_fn=compute_l2_grad if use_l2 else None,
    )


def evaluate_all_splits(model: FeedforwardNN, data: dict[str, object]) -> dict[str, float]:
    """Compute Train, Validation, and Test regression metrics for a trained model."""
    train_m = compute_regression_metrics(data["y_train"], model.predict(data["X_train"]))
    val_m = compute_regression_metrics(data["y_val"], model.predict(data["X_val"]))
    test_m = compute_regression_metrics(data["y_test"], model.predict(data["X_test"]))
    return {
        "Train_MSE": train_m["mse"],
        "Val_MSE": val_m["mse"],
        "Test_MSE": test_m["mse"],
        "Test_RMSE": test_m["rmse"],
        "Test_MAE": test_m["mae"],
        "Test_R2": test_m["r2"],
    }


def simulate_early_stopping(
    val_loss: list[float], patience: int, min_delta: float
) -> tuple[float, int, int]:
    """Replay Early Stopping on a recorded validation curve.

    Early Stopping does not change the training trajectory, so replaying it on a full
    history gives the exact stopping epoch, best epoch, and restored Val MSE.

    Returns:
        (restored Val MSE, best epoch, epochs ran)
    """
    stopper = EarlyStopping(patience=patience, min_delta=min_delta)
    dummy_weights = {"W": np.zeros(1)}
    ran = len(val_loss)
    for epoch, loss in enumerate(val_loss, start=1):
        if stopper.step(epoch, loss, dummy_weights):
            ran = epoch
            break
    return float(val_loss[stopper.best_epoch - 1]), stopper.best_epoch, ran


def fit_model(
    data: dict[str, object],
    layer_dims: list[int],
    seed: int,
    lambda_l2: float,
    stopper: EarlyStopping | None,
) -> tuple[FeedforwardNN, dict[str, list[float]]]:
    """Train one FNN with the shared optimization settings."""
    model = build_model(layer_dims, seed, lambda_l2)
    history = model.fit(
        data["X_train"],
        data["y_train"],
        data["X_val"],
        data["y_val"],
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        early_stopping=stopper,
    )
    return model, history


def tune(data: dict[str, object], layer_dims: list[int]) -> None:
    """Select lambda_l2, patience, and min_delta using mean Validation MSE over all seeds."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # Stage 1: lambda_l2 on config (iii) (no Early Stopping), full 1500 epochs.
    lam_rows: list[dict[str, float]] = []
    histories: dict[tuple[float, int], list[float]] = {}
    for lam in LAMBDA_GRID:
        for seed in SEEDS:
            model, hist = fit_model(data, layer_dims, seed, lam, None)
            val_mse = evaluate_all_splits(model, data)["Val_MSE"]
            histories[(lam, seed)] = hist["val_loss"]
            lam_rows.append({"lambda_l2": lam, "seed": seed, "Val_MSE": val_mse})
        sub = [r["Val_MSE"] for r in lam_rows if r["lambda_l2"] == lam]
        print(f"lambda_l2={lam:<5} mean Val MSE={np.mean(sub):.4f} std={np.std(sub, ddof=1):.4f}")
    lam_df = pd.DataFrame(lam_rows)
    lam_summary = lam_df.groupby("lambda_l2")["Val_MSE"].agg(["mean", "std"]).reset_index()
    lam_summary.round(4).to_csv(TABLES_DIR / "q1_tuning_lambda.csv", index=False)
    positive = lam_summary[lam_summary["lambda_l2"] > 0.0]
    best_lam = float(positive.loc[positive["mean"].idxmin(), "lambda_l2"])
    print(f"Selected lambda_l2 = {best_lam}")

    # Stage 2: patience and min_delta, replayed on baseline (lambda=0) and L2 histories.
    es_rows: list[dict[str, float]] = []
    for patience in PATIENCE_GRID:
        for min_delta in MIN_DELTA_GRID:
            for cfg_name, lam in (("ii", 0.0), ("iv", best_lam)):
                vals, bests, rans = [], [], []
                for seed in SEEDS:
                    v, b, r = simulate_early_stopping(histories[(lam, seed)], patience, min_delta)
                    vals.append(v)
                    bests.append(b)
                    rans.append(r)
                es_rows.append(
                    {
                        "patience": patience,
                        "min_delta": min_delta,
                        "config": cfg_name,
                        "Val_MSE_mean": float(np.mean(vals)),
                        "Best_Epoch_mean": float(np.mean(bests)),
                        "Epochs_Ran_mean": float(np.mean(rans)),
                    }
                )
    es_df = pd.DataFrame(es_rows)
    es_df.round(4).to_csv(TABLES_DIR / "q1_tuning_early_stopping.csv", index=False)

    # Joint score: sum of mean Val MSE of configs (ii) and (iv) for a shared (patience, min_delta).
    joint = es_df.groupby(["patience", "min_delta"])["Val_MSE_mean"].sum().reset_index()
    best_score = float(joint["Val_MSE_mean"].min())
    candidates = joint[joint["Val_MSE_mean"] <= best_score * (1.0 + PATIENCE_TOLERANCE)]
    chosen = candidates.sort_values(["patience", "Val_MSE_mean"]).iloc[0]
    print(f"Best joint Val MSE sum = {best_score:.4f}")
    print(
        f"Selected patience = {int(chosen['patience'])}, min_delta = {chosen['min_delta']} "
        f"(smallest patience within {PATIENCE_TOLERANCE:.0%} of best)"
    )


def mean_std_str(values: pd.Series, decimals: int = 4) -> str:
    """Format a series as 'mean +/- std' using the sample standard deviation (ddof=1)."""
    return f"{values.mean():.{decimals}f} \u00b1 {values.std(ddof=1):.{decimals}f}"


def run_experiments(data: dict[str, object], layer_dims: list[int]) -> None:
    """Run all configurations across all seeds, then export tables and figures."""
    rows: list[dict[str, object]] = []
    rep_histories: dict[str, dict[str, list[float]]] = {}
    rep_preds: dict[str, np.ndarray] = {}
    rep_best_epochs: dict[str, int | None] = {}

    for exp in EXPERIMENTS:
        use_es = bool(exp["use_es"])
        lam = TUNED_LAMBDA_L2 if exp["use_l2"] else 0.0
        label = str(exp["label"])

        for seed in SEEDS:
            stopper = (
                EarlyStopping(patience=TUNED_PATIENCE, min_delta=TUNED_MIN_DELTA)
                if use_es
                else None
            )
            model, history = fit_model(data, layer_dims, seed, lam, stopper)

            row: dict[str, object] = {"Config": label, "Seed": seed}
            row.update(evaluate_all_splits(model, data))
            row["Epochs_Ran"] = len(history["train_loss"])
            row["Best_Epoch"] = stopper.best_epoch if stopper is not None else NO_ES
            row["Argmin_Val_Epoch"] = int(np.argmin(history["val_loss"])) + 1
            rows.append(row)
            print(
                f"{label} seed={seed}: Val={row['Val_MSE']:.4f} Test={row['Test_MSE']:.4f} "
                f"epochs={row['Epochs_Ran']} best={row['Best_Epoch']}"
            )

            if seed == REPRESENTATIVE_SEED:
                rep_histories[label] = history
                rep_preds[label] = model.predict(data["X_test"])
                rep_best_epochs[label] = stopper.best_epoch if stopper is not None else None
                plot_learning_curve(
                    train_loss=history["train_loss"],
                    val_loss=history["val_loss"],
                    title=f"Learning Curve - {label} (seed {seed})",
                    save_path=FIGURES_DIR / f"q1_{exp['key']}_loss.png",
                    best_epoch=rep_best_epochs[label],
                    dpi=DEFAULT_DPI,
                )

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    per_seed_df = pd.DataFrame(rows)
    num_cols = METRIC_COLS
    per_seed_out = per_seed_df.copy()
    per_seed_out[num_cols] = per_seed_out[num_cols].round(4)
    per_seed_out.to_csv(TABLES_DIR / "q1_results_per_seed.csv", index=False)

    summary_rows: list[dict[str, object]] = []
    plot_rows: list[dict[str, object]] = []
    for exp in EXPERIMENTS:
        label = str(exp["label"])
        sub = per_seed_df[per_seed_df["Config"] == label]
        out: dict[str, object] = {"Config": label}
        for col in METRIC_COLS:
            out[col] = mean_std_str(sub[col])
        out["Epochs_Ran"] = mean_std_str(sub["Epochs_Ran"].astype(float), 1)
        if bool(exp["use_es"]):
            out["Best_Epoch"] = mean_std_str(sub["Best_Epoch"].astype(float), 1)
        else:
            out["Best_Epoch"] = NO_ES
        out["Argmin_Val_Epoch"] = mean_std_str(sub["Argmin_Val_Epoch"].astype(float), 1)
        summary_rows.append(out)
        plot_rows.append(
            {
                "Config": label,
                **{c: float(sub[c].mean()) for c in ("Test_MSE", "Test_RMSE", "Test_MAE")},
                **{f"{c}_std": float(sub[c].std(ddof=1)) for c in ("Test_MSE", "Test_RMSE", "Test_MAE")},
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(TABLES_DIR / "q1_results.csv", index=False, encoding="utf-8-sig")

    plot_prediction_comparison(
        y_true=data["y_test"],
        baseline_pred=rep_preds["(i) FNN Baseline"],
        es_pred=rep_preds["(ii) FNN + Early Stopping"],
        best_pred=rep_preds["(iii) FNN + L2 Regularization"],
        best_label="(iii) FNN + L2 Regularization",
        save_path=FIGURES_DIR / "q1_pred_comparison.png",
        dpi=DEFAULT_DPI,
    )
    plot_validation_comparison(
        histories=rep_histories,
        title=f"Validation Loss Comparison Across FNN Configurations (seed {REPRESENTATIVE_SEED})",
        save_path=FIGURES_DIR / "q1_validation_comparison.png",
        dpi=DEFAULT_DPI,
    )
    plot_q1_metrics_comparison(
        results=plot_rows,
        save_path=FIGURES_DIR / "q1_metrics_comparison.png",
        dpi=DEFAULT_DPI,
    )

    print(f"\n=== Question 1 Results (Mean \u00b1 Std over seeds {SEEDS}) ===")
    print(summary_df.to_string(index=False))


def main() -> None:
    """Entry point: tuning mode or final multi-seed experiments."""
    parser = argparse.ArgumentParser(description="Question 1 FNN experiments")
    parser.add_argument("--tune", action="store_true", help="Run validation-only tuning")
    args = parser.parse_args()

    data = load_concrete_data()
    layer_dims = [data["X_train"].shape[1], *HIDDEN_DIMS, 1]
    print(
        f"Dataset Concrete (UCI #165): total={data['num_total']} | "
        f"Train={len(data['X_train'])}, Val={len(data['X_val'])}, Test={len(data['X_test'])}"
    )
    print(f"Architecture: {layer_dims} | activation={ACTIVATION} | lr={LEARNING_RATE}")

    if args.tune:
        tune(data, layer_dims)
    else:
        print(
            f"Tuned: lambda_l2={TUNED_LAMBDA_L2}, patience={TUNED_PATIENCE}, "
            f"min_delta={TUNED_MIN_DELTA}"
        )
        run_experiments(data, layer_dims)


if __name__ == "__main__":
    main()
