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
from src.q2_lstm.train_eval import evaluate_forecaster, train_forecaster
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
    df_summary = pd.DataFrame(rows)
    df_summary.to_csv(save_path, index=False)
    return save_path


def run_q2_experiments() -> dict[str, object]:
    """Execute the 3 LSTM configurations for Question 2b and export CSV tables and 300-DPI plots."""
    set_global_seed(RANDOM_SEED)

    seq_len = int(Q2_LSTM_CONFIG["seq_len"])  # type: ignore[arg-type]
    batch_size = int(Q2_LSTM_CONFIG["batch_size"])  # type: ignore[arg-type]

    print("=" * 78)
    print("QUESTION 2B — LONG SHORT-TERM MEMORY (LSTM) ON PJM HOURLY ENERGY CONSUMPTION")
    print("=" * 78)

    data_bundle = load_timeseries_data(
        seq_len=seq_len,
        train_ratio=float(Q2_LSTM_CONFIG["train_ratio"]),  # type: ignore[arg-type]
        val_ratio=float(Q2_LSTM_CONFIG["val_ratio"]),  # type: ignore[arg-type]
        csv_path=Q2_LSTM_CONFIG["csv_path"],  # type: ignore[arg-type]
        target_col=str(Q2_LSTM_CONFIG["target_col"]),
        recent_hours=int(Q2_LSTM_CONFIG["recent_hours"]),  # type: ignore[arg-type]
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

    summary_csv_path = save_dataset_summary_table(
        summary, TABLES_DIR / "q2_dataset_summary.csv"
    )
    print(f"[Data] Raw records: {summary['raw_total_rows']} | Deduped: {summary['dedup_rows']} "
          f"(merged {summary['duplicate_timestamps_merged']} duplicates) | "
          f"Interpolated missing hours: {summary['missing_hours_interpolated']}")
    print(f"[Data] Selected window: {summary['selected_window_rows']} hours "
          f"({summary['selected_window_start']} -> {summary['selected_window_end']})")
    print(f"[Data] Shapes: X_train={X_train.shape}, X_val={X_val.shape}, X_test={X_test.shape}")
    print(f"[Data] Saved dataset summary table -> {summary_csv_path}")

    input_shape = (X_train.shape[1], X_train.shape[2])

    # -------------------------------------------------------------------------
    # Configuration 1: (1) LSTM Baseline (No Dropout, No L2, No Early Stopping)
    # -------------------------------------------------------------------------
    cfg_base: dict[str, object] = Q2_LSTM_CONFIG["baseline"]  # type: ignore[assignment]
    set_global_seed(RANDOM_SEED)
    model_base = build_baseline_lstm(
        input_shape=input_shape,
        hidden_size=int(cfg_base["hidden_size"]),  # type: ignore[arg-type]
        dropout_rate=float(cfg_base["dropout_rate"]),  # type: ignore[arg-type]
        l2_reg=float(cfg_base["l2_reg"]),  # type: ignore[arg-type]
        lr=float(cfg_base["lr"]),  # type: ignore[arg-type]
        dense_units=int(cfg_base["dense_units"]),  # type: ignore[arg-type]
    )
    print(f"\n[Train] {cfg_base['name']} ...")
    hist_base = train_forecaster(
        model=model_base,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        epochs=int(cfg_base["epochs"]),  # type: ignore[arg-type]
        batch_size=batch_size,
        use_early_stopping=bool(cfg_base["use_early_stopping"]),
        use_lr_scheduler=bool(cfg_base["use_lr_scheduler"]),
        verbose=0,
    )
    eval_base = evaluate_forecaster(model_base, X_test, y_test, scaler=scaler)

    # -------------------------------------------------------------------------
    # Configuration 2: (2) LSTM + Giảm Overfitting (Dropout + L2 + EarlyStopping)
    # -------------------------------------------------------------------------
    cfg_reg: dict[str, object] = Q2_LSTM_CONFIG["regularized"]  # type: ignore[assignment]
    set_global_seed(RANDOM_SEED)
    model_reg = build_regularized_lstm(
        input_shape=input_shape,
        hidden_size=int(cfg_reg["hidden_size"]),  # type: ignore[arg-type]
        dropout_rate=float(cfg_reg["dropout_rate"]),  # type: ignore[arg-type]
        l2_reg=float(cfg_reg["l2_reg"]),  # type: ignore[arg-type]
        lr=float(cfg_reg["lr"]),  # type: ignore[arg-type]
        dense_units=int(cfg_reg["dense_units"]),  # type: ignore[arg-type]
    )
    print(f"[Train] {cfg_reg['name']} ...")
    hist_reg = train_forecaster(
        model=model_reg,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        epochs=int(cfg_reg["epochs"]),  # type: ignore[arg-type]
        batch_size=batch_size,
        use_early_stopping=bool(cfg_reg["use_early_stopping"]),
        patience=int(cfg_reg["patience"]),  # type: ignore[arg-type]
        min_delta=float(cfg_reg["min_delta"]),  # type: ignore[arg-type]
        use_lr_scheduler=bool(cfg_reg["use_lr_scheduler"]),
        lr_factor=float(cfg_reg["lr_factor"]),  # type: ignore[arg-type]
        lr_patience=int(cfg_reg["lr_patience"]),  # type: ignore[arg-type]
        verbose=0,
    )
    eval_reg = evaluate_forecaster(model_reg, X_test, y_test, scaler=scaler)

    # -------------------------------------------------------------------------
    # Configuration 3: (3) Stacked LSTM (2b-c Extended Model)
    # -------------------------------------------------------------------------
    cfg_ext: dict[str, object] = Q2_LSTM_CONFIG["extended"]  # type: ignore[assignment]
    set_global_seed(RANDOM_SEED)
    model_ext = build_extended_lstm(
        input_shape=input_shape,
        hidden_sizes=tuple(cfg_ext["hidden_sizes"]),  # type: ignore[arg-type]
        dropout_rate=float(cfg_ext["dropout_rate"]),  # type: ignore[arg-type]
        l2_reg=float(cfg_ext["l2_reg"]),  # type: ignore[arg-type]
        lr=float(cfg_ext["lr"]),  # type: ignore[arg-type]
        bidirectional=bool(cfg_ext["bidirectional"]),
        dense_units=int(cfg_ext["dense_units"]),  # type: ignore[arg-type]
    )
    print(f"[Train] {cfg_ext['name']} ...")
    hist_ext = train_forecaster(
        model=model_ext,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        epochs=int(cfg_ext["epochs"]),  # type: ignore[arg-type]
        batch_size=batch_size,
        use_early_stopping=bool(cfg_ext["use_early_stopping"]),
        patience=int(cfg_ext["patience"]),  # type: ignore[arg-type]
        min_delta=float(cfg_ext["min_delta"]),  # type: ignore[arg-type]
        use_lr_scheduler=bool(cfg_ext["use_lr_scheduler"]),
        lr_factor=float(cfg_ext["lr_factor"]),  # type: ignore[arg-type]
        lr_patience=int(cfg_ext["lr_patience"]),  # type: ignore[arg-type]
        verbose=0,
    )
    eval_ext = evaluate_forecaster(model_ext, X_test, y_test, scaler=scaler)

    # -------------------------------------------------------------------------
    # Summarize results & save CSV table (rounded to 4 decimals)
    # -------------------------------------------------------------------------
    runs = [
        (str(cfg_base["name"]), hist_base, eval_base),
        (str(cfg_reg["name"]), hist_reg, eval_reg),
        (str(cfg_ext["name"]), hist_ext, eval_ext),
    ]

    raw_results: list[dict[str, object]] = []
    formatted_rows: list[dict[str, str | int]] = []

    for model_name, hist, ev in runs:
        row_num = {
            "Model": model_name,
            "Num_Params": int(hist["num_params"]),
            "Epochs_Run": int(hist["epochs_run"]),
            "Best_Epoch": int(hist["best_epoch"]),
            "Train_Time_Sec": float(hist["train_time_sec"]),
            "Train_Loss_Final": float(hist["train_loss_final"]),
            "Val_Loss_Best": float(hist["val_loss_best"]),
            "Val_Loss_Final": float(hist["val_loss_final"]),
            "Test_MSE": float(ev["mse"]),
            "Test_RMSE": float(ev["rmse"]),
            "Test_MAE": float(ev["mae"]),
            "Test_R2": float(ev["r2"]),
        }
        raw_results.append(row_num)
        formatted_rows.append(
            {
                "Model": model_name,
                "Num_Params": int(hist["num_params"]),
                "Epochs_Run": int(hist["epochs_run"]),
                "Best_Epoch": int(hist["best_epoch"]),
                "Train_Time_Sec": f"{float(hist['train_time_sec']):.4f}",
                "Train_Loss_Final": f"{float(hist['train_loss_final']):.4f}",
                "Val_Loss_Best": f"{float(hist['val_loss_best']):.4f}",
                "Val_Loss_Final": f"{float(hist['val_loss_final']):.4f}",
                "Test_MSE": f"{float(ev['mse']):.4f}",
                "Test_RMSE": f"{float(ev['rmse']):.4f}",
                "Test_MAE": f"{float(ev['mae']):.4f}",
                "Test_R2": f"{float(ev['r2']):.4f}",
            }
        )

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    results_csv_path = TABLES_DIR / "q2_results_comparison.csv"
    df_results = pd.DataFrame(formatted_rows)
    df_results.to_csv(results_csv_path, index=False)

    print("\n" + "=" * 78)
    print("EXPERIMENTAL RESULTS SUMMARY (TEST SET IN ORIGINAL MW UNITS)")
    print("=" * 78)
    print(df_results.to_string(index=False))
    print(f"\n[Table] Saved comparison results -> {results_csv_path}")

    # -------------------------------------------------------------------------
    # Generate 300-DPI publication figures
    # -------------------------------------------------------------------------
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    histories_map = {
        str(cfg_base["name"]): hist_base,
        str(cfg_reg["name"]): hist_reg,
        str(cfg_ext["name"]): hist_ext,
    }
    fig_loss_path = plot_q2_loss_curves_comparison(
        histories_map, FIGURES_DIR / "q2_loss_curves_comparison.png"
    )

    predictions_map = {
        str(cfg_base["name"]): eval_base["y_pred"],  # type: ignore[dict-item]
        str(cfg_reg["name"]): eval_reg["y_pred"],  # type: ignore[dict-item]
        str(cfg_ext["name"]): eval_ext["y_pred"],  # type: ignore[dict-item]
    }
    fig_pred_path = plot_q2_pred_vs_actual(
        timestamps=test_timestamps,
        y_true=eval_base["y_true"],  # type: ignore[arg-type]
        predictions=predictions_map,  # type: ignore[arg-type]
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
        "y_true": eval_base["y_true"],
        "test_timestamps": test_timestamps,
    }


if __name__ == "__main__":
    run_q2_experiments()
