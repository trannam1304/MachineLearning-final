"""Main entry point to run all 3 LSTM configurations for Question 2b and export figures/tables."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from configs.config import FIGURES_DIR, Q2_LSTM_CONFIG, RANDOM_SEED, TABLES_DIR
from src.q2_lstm.data_loader import load_timeseries_data
from src.q2_lstm.lstm_model import (
    build_baseline_lstm,
    build_extended_lstm,
    build_regularized_lstm,
)
from src.q2_lstm.train_eval import compute_pure_mse, evaluate_forecaster, train_forecaster
from utils.plotting import (
    plot_q2_loss_curves_comparison,
    plot_q2_metrics_comparison,
    plot_q2_pred_vs_actual,
)


def set_global_seed(seed: int = RANDOM_SEED) -> None:
    """Fix random seeds across Python, NumPy, and TensorFlow for strict reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def save_dataset_summary_table(summary: dict[str, object], save_path: Path) -> Path:
    """Save chronological dataset split summary table with 4-decimal rounding."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for item in summary["splits"]:  # type: ignore[index]
        rows.append(
            {
                "Split": item["Split"],
                "Raw_Hours": item["Raw_Hours"],
                "Sequence_Samples": item["Sequence_Samples"],
                "Start_Datetime": item["Start_Datetime"],
                "End_Datetime": item["End_Datetime"],
                "Min_MW": f"{float(item['Min_MW']):.4f}",
                "Max_MW": f"{float(item['Max_MW']):.4f}",
                "Mean_MW": f"{float(item['Mean_MW']):.4f}",
                "Std_MW": f"{float(item['Std_MW']):.4f}",
            }
        )
    pd.DataFrame(rows).to_csv(save_path, index=False)
    return save_path


def build_model_from_config(
    kind: str, cfg: dict[str, object], input_shape: tuple[int, int]
) -> tf.keras.Model:
    """Build one of the three Q2 models from its configuration dictionary."""
    if kind == "baseline":
        return build_baseline_lstm(
            input_shape=input_shape,
            hidden_size=int(cfg["hidden_size"]),  # type: ignore[arg-type]
            dropout_rate=float(cfg["dropout_rate"]),  # type: ignore[arg-type]
            l2_reg=float(cfg["l2_reg"]),  # type: ignore[arg-type]
            lr=float(cfg["lr"]),  # type: ignore[arg-type]
            dense_units=int(cfg["dense_units"]),  # type: ignore[arg-type]
        )
    if kind == "regularized":
        return build_regularized_lstm(
            input_shape=input_shape,
            hidden_size=int(cfg["hidden_size"]),  # type: ignore[arg-type]
            dropout_rate=float(cfg["dropout_rate"]),  # type: ignore[arg-type]
            l2_reg=float(cfg["l2_reg"]),  # type: ignore[arg-type]
            lr=float(cfg["lr"]),  # type: ignore[arg-type]
            dense_units=int(cfg["dense_units"]),  # type: ignore[arg-type]
        )
    return build_extended_lstm(
        input_shape=input_shape,
        hidden_sizes=tuple(cfg["hidden_sizes"]),  # type: ignore[arg-type]
        dropout_rate=float(cfg["dropout_rate"]),  # type: ignore[arg-type]
        l2_reg=float(cfg["l2_reg"]),  # type: ignore[arg-type]
        lr=float(cfg["lr"]),  # type: ignore[arg-type]
        bidirectional=bool(cfg["bidirectional"]),
        dense_units=int(cfg["dense_units"]),  # type: ignore[arg-type]
    )


def run_q2_experiments() -> dict[str, object]:
    """Execute the 3 LSTM configurations for Question 2b and export CSV tables and 300-DPI plots."""
    set_global_seed(RANDOM_SEED)

    seq_len = int(Q2_LSTM_CONFIG["seq_len"])  # type: ignore[arg-type]
    batch_size = int(Q2_LSTM_CONFIG["batch_size"])  # type: ignore[arg-type]

    print("=" * 78)
    print("QUESTION 2B - LONG SHORT-TERM MEMORY (LSTM) ON PJM HOURLY ENERGY CONSUMPTION")
    print("=" * 78)

    data_bundle = load_timeseries_data(
        seq_len=seq_len,
        train_ratio=float(Q2_LSTM_CONFIG["train_ratio"]),  # type: ignore[arg-type]
        val_ratio=float(Q2_LSTM_CONFIG["val_ratio"]),  # type: ignore[arg-type]
        csv_path=Q2_LSTM_CONFIG["csv_path"],  # type: ignore[arg-type]
        target_col=str(Q2_LSTM_CONFIG["target_col"]),
        recent_hours=int(Q2_LSTM_CONFIG["recent_hours"]),  # type: ignore[arg-type]
        kaggle_dataset=str(
            Q2_LSTM_CONFIG.get("kaggle_dataset", "robikscube/hourly-energy-consumption")
        ),
    )

    X_train: np.ndarray = data_bundle["X_train"]  # type: ignore[assignment]
    y_train: np.ndarray = data_bundle["y_train"]  # type: ignore[assignment]
    X_val: np.ndarray = data_bundle["X_val"]  # type: ignore[assignment]
    y_val: np.ndarray = data_bundle["y_val"]  # type: ignore[assignment]
    X_test: np.ndarray = data_bundle["X_test"]  # type: ignore[assignment]
    y_test: np.ndarray = data_bundle["y_test"]  # type: ignore[assignment]
    scaler = data_bundle["scaler"]
    test_timestamps: np.ndarray = data_bundle["test_timestamps"]  # type: ignore[assignment]
    summary: dict[str, object] = data_bundle["summary"]  # type: ignore[assignment]

    # Scaled MSE -> MW^2 conversion factor (MinMax range of the training target, in MW)
    mw_scale = float(scaler.data_range_[0])  # type: ignore[union-attr]

    summary_csv_path = save_dataset_summary_table(
        summary, TABLES_DIR / "q2_dataset_summary.csv"
    )
    print(f"[Data] Raw records: {summary['raw_total_rows']} | Deduped: {summary['dedup_rows']} "
          f"(merged {summary['duplicate_timestamps_merged']} duplicates) | "
          f"Interpolated missing hours: {summary['missing_hours_interpolated']}")
    print(f"[Data] Selected window: {summary['selected_window_rows']} hours "
          f"({summary['selected_window_start']} -> {summary['selected_window_end']})")
    print(f"[Data] Shapes: X_train={X_train.shape}, X_val={X_val.shape}, X_test={X_test.shape}")
    print(f"[Data] MW scale (train max - min) = {mw_scale:.4f} MW")
    print(f"[Data] Saved dataset summary table -> {summary_csv_path}")

    input_shape = (X_train.shape[1], X_train.shape[2])

    experiments = [
        ("baseline", Q2_LSTM_CONFIG["baseline"]),
        ("regularized", Q2_LSTM_CONFIG["regularized"]),
        ("extended", Q2_LSTM_CONFIG["extended"]),
    ]

    histories_map: dict[str, dict[str, object]] = {}
    predictions_map: dict[str, np.ndarray] = {}
    raw_results: list[dict[str, object]] = []
    y_true_mw: np.ndarray | None = None

    for kind, cfg_obj in experiments:
        cfg: dict[str, object] = cfg_obj  # type: ignore[assignment]
        name = str(cfg["name"])

        # Same seed for every model so differences come from the setup, not from initialization.
        set_global_seed(RANDOM_SEED)
        model = build_model_from_config(kind, cfg, input_shape)
        print(f"\n[Train] {name} ...")
        hist = train_forecaster(
            model=model,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            epochs=int(cfg["epochs"]),  # type: ignore[arg-type]
            batch_size=batch_size,
            use_early_stopping=bool(cfg["use_early_stopping"]),
            patience=int(cfg.get("patience", 10)),  # type: ignore[arg-type]
            min_delta=float(cfg.get("min_delta", 1e-5)),  # type: ignore[arg-type]
            use_lr_scheduler=bool(cfg["use_lr_scheduler"]),
            lr_factor=float(cfg.get("lr_factor", 0.5)),  # type: ignore[arg-type]
            lr_patience=int(cfg.get("lr_patience", 4)),  # type: ignore[arg-type]
            verbose=0,
        )
        ev = evaluate_forecaster(model, X_test, y_test, scaler=scaler)

        # Pure MSE (no L2 penalty, no dropout) of the final weights on Train and Val,
        # measured identically for all models so the comparison is fair.
        train_pure = compute_pure_mse(model, X_train, y_train, mw_scale)
        val_pure = compute_pure_mse(model, X_val, y_val, mw_scale)

        print(f"        epochs_run={hist['epochs_run']} best_epoch={hist['best_epoch']} "
              f"train_mse={train_pure['mse_scaled']:.6f} val_mse={val_pure['mse_scaled']:.6f}")

        histories_map[name] = hist
        predictions_map[name] = ev["y_pred"]  # type: ignore[assignment]
        if y_true_mw is None:
            y_true_mw = ev["y_true"]  # type: ignore[assignment]

        raw_results.append(
            {
                "Model": name,
                "Num_Params": int(hist["num_params"]),  # type: ignore[arg-type]
                "Max_Epochs": int(cfg["epochs"]),  # type: ignore[arg-type]
                "Epochs_Run": int(hist["epochs_run"]),  # type: ignore[arg-type]
                "Best_Epoch": int(hist["best_epoch"]),  # type: ignore[arg-type]
                "Train_Time_Sec": float(hist["train_time_sec"]),  # type: ignore[arg-type]
                "Train_MSE_Scaled": train_pure["mse_scaled"],
                "Val_MSE_Scaled": val_pure["mse_scaled"],
                "Val_MSE_Best_Scaled": float(hist["val_loss_best"]),  # type: ignore[arg-type]
                "Val_MSE_LastEpoch_Scaled": float(hist["val_loss_final"]),  # type: ignore[arg-type]
                "Train_MSE_MW2": train_pure["mse_mw2"],
                "Val_MSE_MW2": val_pure["mse_mw2"],
                "Test_MSE": float(ev["mse"]),  # type: ignore[arg-type]
                "Test_RMSE": float(ev["rmse"]),  # type: ignore[arg-type]
                "Test_MAE": float(ev["mae"]),  # type: ignore[arg-type]
                "Test_R2": float(ev["r2"]),  # type: ignore[arg-type]
            }
        )

    # -------------------------------------------------------------------------
    # Save results table: scaled MSE with 6 decimals, MW^2 / MW metrics with 4 decimals
    # -------------------------------------------------------------------------
    six_dec_cols = [
        "Train_MSE_Scaled",
        "Val_MSE_Scaled",
        "Val_MSE_Best_Scaled",
        "Val_MSE_LastEpoch_Scaled",
    ]
    formatted_rows: list[dict[str, object]] = []
    for row in raw_results:
        out: dict[str, object] = {}
        for key, value in row.items():
            if key in six_dec_cols:
                out[key] = f"{float(value):.6f}"  # type: ignore[arg-type]
            elif isinstance(value, float):
                out[key] = f"{value:.4f}"
            else:
                out[key] = value
        formatted_rows.append(out)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    results_csv_path = TABLES_DIR / "q2_results_comparison.csv"
    df_results = pd.DataFrame(formatted_rows)
    df_results.to_csv(results_csv_path, index=False)

    print("\n" + "=" * 78)
    print("EXPERIMENTAL RESULTS SUMMARY (PURE MSE; TEST SET IN ORIGINAL MW UNITS)")
    print("=" * 78)
    print(df_results.to_string(index=False))
    print(f"\n[Table] Saved comparison results -> {results_csv_path}")

    # -------------------------------------------------------------------------
    # Generate 300-DPI publication figures
    # -------------------------------------------------------------------------
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig_loss_path = plot_q2_loss_curves_comparison(
        histories_map, FIGURES_DIR / "q2_loss_curves_comparison.png"
    )
    fig_pred_path = plot_q2_pred_vs_actual(
        timestamps=test_timestamps,
        y_true=y_true_mw,  # type: ignore[arg-type]
        predictions=predictions_map,
        save_path=FIGURES_DIR / "q2_pred_vs_actual_test.png",
        num_hours=168,
    )
    fig_bar_path = plot_q2_metrics_comparison(
        raw_results, FIGURES_DIR / "q2_metrics_bar_comparison.png"
    )

    print(f"[Figure] Saved loss curves -> {fig_loss_path}")
    print(f"[Figure] Saved predictions vs actual -> {fig_pred_path}")
    print(f"[Figure] Saved metrics bar chart -> {fig_bar_path}")

    return {
        "summary": summary,
        "results": raw_results,
        "histories": histories_map,
        "predictions": predictions_map,
        "y_true": y_true_mw,
        "test_timestamps": test_timestamps,
    }


if __name__ == "__main__":
    run_q2_experiments()
