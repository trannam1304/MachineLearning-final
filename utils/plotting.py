"""Unified Matplotlib plotting utilities conforming to CODING_GUIDELINES.md (300 DPI)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_DPI: int = 300
DEFAULT_FIGSIZE: tuple[float, float] = (8.0, 5.0)

COLOR_TRAIN: str = "#1F77B4"      # Blue
COLOR_VAL_PRED: str = "#D62728"   # Red
COLOR_BASELINE: str = "#7F7F7F"   # Gray
COLOR_EXTENDED: str = "#2CA02C"   # Green


def apply_plot_style() -> None:
    """Apply consistent font sizes and grid styles across all project figures."""
    plt.rcParams.update(
        {
            "figure.dpi": DEFAULT_DPI,
            "savefig.dpi": DEFAULT_DPI,
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
        }
    )


def plot_q2_loss_curves_comparison(
    histories: dict[str, dict[str, object]],
    save_path: str | Path,
) -> Path:
    """Plot Train vs. Validation Loss curves for the 3 LSTM configurations.

    Args:
        histories: Mapping from model display name to train_forecaster output dict.
        save_path: Destination PNG path.

    Returns:
        Resolved Path of the saved 300-DPI PNG figure.
    """
    apply_plot_style()
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    model_names = list(histories.keys())

    # Compute y-axis upper bound from epoch 3 onward so convergence details are not squashed by epoch 1
    tail_vals: list[float] = []
    for name in model_names:
        hist = histories[name]
        tr = hist["train_loss"]
        va = hist["val_loss"]
        tail_vals.extend(tr[2:] if len(tr) > 2 else tr)
        tail_vals.extend(va[2:] if len(va) > 2 else va)
    y_upper = max(tail_vals) * 1.15 if tail_vals else None

    for idx, name in enumerate(model_names):
        ax = axes[idx]
        hist = histories[name]
        train_loss = hist["train_loss"]
        val_loss = hist["val_loss"]
        epochs = np.arange(1, len(train_loss) + 1)
        best_ep = int(hist["best_epoch"])

        ax.plot(
            epochs,
            train_loss,
            color=COLOR_TRAIN,
            linewidth=2.0,
            label="Train Loss (MSE)",
        )
        ax.plot(
            epochs,
            val_loss,
            color=COLOR_VAL_PRED,
            linewidth=2.0,
            linestyle="-",
            label="Validation Loss (MSE)",
        )
        ax.axvline(
            best_ep,
            color=COLOR_EXTENDED,
            linestyle="--",
            linewidth=1.3,
            label=f"Best Val (Epoch {best_ep})",
        )

        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=11)
        if idx == 0:
            ax.set_ylabel("Scaled MSE Loss", fontsize=11)
        if y_upper is not None:
            ax.set_ylim(0.0, y_upper)
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle(
        "So sánh Learning Curves (Train Loss vs. Validation Loss) — 3 Cấu hình LSTM",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=DEFAULT_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_q2_pred_vs_actual(
    timestamps: np.ndarray,
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    save_path: str | Path,
    num_hours: int = 168,
) -> Path:
    """Plot predicted vs. actual hourly power consumption (MW) on a 168-hour test window.

    Args:
        timestamps: Array of datetime timestamps for the test set.
        y_true: Ground-truth hourly load in MW.
        predictions: Dictionary mapping model name to predicted load array in MW.
        save_path: Destination PNG path.
        num_hours: Number of consecutive hours to visualize (default 168h = 7 days).

    Returns:
        Resolved Path of the saved 300-DPI PNG figure.
    """
    apply_plot_style()
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    slice_len = min(num_hours, len(y_true))
    ts_window = timestamps[:slice_len]
    true_window = y_true[:slice_len]

    fig, ax = plt.subplots(figsize=DEFAULT_FIGSIZE)
    ax.plot(
        ts_window,
        true_window,
        color=COLOR_TRAIN,
        linewidth=2.2,
        label="Thực tế (Actual MW)",
    )

    style_specs = [
        (COLOR_BASELINE, "--", 1.6),
        (COLOR_VAL_PRED, "-.", 1.8),
        (COLOR_EXTENDED, "-", 2.0),
    ]

    for idx, (model_name, y_pred) in enumerate(predictions.items()):
        color, linestyle, lw = style_specs[idx % len(style_specs)]
        ax.plot(
            ts_window,
            y_pred[:slice_len],
            color=color,
            linestyle=linestyle,
            linewidth=lw,
            label=model_name,
        )

    ax.set_title(
        f"Dự báo Phụ tải Điện PJM (PJME_MW) trên Tập Test ({slice_len} giờ liên tiếp)",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Thời gian (Datetime)", fontsize=11)
    ax.set_ylabel("Phụ tải tiêu thụ điện (MW)", fontsize=11)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate(rotation=25)
    ax.legend(loc="upper right", fontsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=DEFAULT_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_q2_metrics_comparison(
    results: list[dict[str, object]],
    save_path: str | Path,
) -> Path:
    """Plot bar charts comparing Test RMSE (MW), MAE (MW), and R^2 across the 3 LSTM models.

    Args:
        results: List of evaluation summary dicts for each configuration.
        save_path: Destination PNG path.

    Returns:
        Resolved Path of the saved 300-DPI PNG figure.
    """
    apply_plot_style()
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    labels = [str(r["Model"]) for r in results]
    rmse_vals = [float(r["Test_RMSE"]) for r in results]
    mae_vals = [float(r["Test_MAE"]) for r in results]
    r2_vals = [float(r["Test_R2"]) for r in results]
    colors = [COLOR_BASELINE, COLOR_VAL_PRED, COLOR_EXTENDED]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
    x = np.arange(len(labels))

    metric_specs = [
        (axes[0], rmse_vals, "Test RMSE (MW) ↓", "{:.1f}"),
        (axes[1], mae_vals, "Test MAE (MW) ↓", "{:.1f}"),
        (axes[2], r2_vals, "Test R² Score ↑", "{:.4f}"),
    ]

    for ax, vals, title, fmt in metric_specs:
        bars = ax.bar(x, vals, color=colors[: len(labels)], width=0.55, edgecolor="black")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9.5)
        if "R²" in title:
            min_r2 = max(0.0, min(vals) - 0.03)
            ax.set_ylim(min_r2, min(1.0, max(vals) + 0.015))
        else:
            ax.set_ylim(0, max(vals) * 1.18)

        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                fmt.format(val),
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

    fig.suptitle(
        "So sánh Hiệu năng trên Tập Test (Đơn vị gốc MW) — 3 Cấu hình LSTM",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=DEFAULT_DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path
