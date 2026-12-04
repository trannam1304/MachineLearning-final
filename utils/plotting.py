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

# Aliases used by Question 1 plotting utilities
COLOR_VAL: str = COLOR_VAL_PRED
COLOR_REF: str = COLOR_BASELINE
COLOR_BEST: str = COLOR_EXTENDED
CONFIG_COLORS: list[str] = ["#1F77B4", "#FF7F0E", "#2CA02C", "#D62728"]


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


# ============================================================================
# Question 1 — FNN Regression Plotting Functions [Hào - TV1]
# ============================================================================
def plot_learning_curve(
    train_loss: list[float],
    val_loss: list[float],
    title: str,
    save_path: str | Path,
    best_epoch: int | None = None,
    dpi: int = DEFAULT_DPI,
) -> Path:
    """Plot Training Loss vs Validation Loss (full and zoomed views) as a high-DPI PNG.

    Args:
        train_loss: Per-epoch training MSE history.
        val_loss: Per-epoch validation MSE history.
        title: Chart title.
        save_path: Output PNG file path.
        best_epoch: Optional 1-based epoch index where Early Stopping saved best weights.
        dpi: Output resolution in dots per inch.

    Returns:
        Resolved Path of the saved PNG figure.
    """
    apply_plot_style()
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(1, len(train_loss) + 1)

    zoom_start = min(30, max(1, len(train_loss) // 5))
    has_zoom = len(train_loss) > zoom_start + 5

    if has_zoom:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        ax_full, ax_zoom = axes[0], axes[1]
    else:
        fig, ax_full = plt.subplots(figsize=DEFAULT_FIGSIZE)
        ax_zoom = None

    panels = (
        [
            (ax_full, 0, "Full Training Curve"),
            (ax_zoom, zoom_start - 1, f"Zoomed (Epoch >= {zoom_start})"),
        ]
        if ax_zoom is not None
        else [(ax_full, 0, "Training & Validation Curve")]
    )

    for ax, start_idx, sub_title in panels:
        ep_slice = epochs[start_idx:]
        tr_slice = train_loss[start_idx:]
        va_slice = val_loss[start_idx:]

        ax.plot(ep_slice, tr_slice, label="Training Loss", color=COLOR_TRAIN, linewidth=1.8)
        ax.plot(ep_slice, va_slice, label="Validation Loss", color=COLOR_VAL, linewidth=1.8)

        if best_epoch is not None and ep_slice[0] <= best_epoch <= ep_slice[-1]:
            ax.axvline(
                x=best_epoch,
                color=COLOR_BEST,
                linestyle="--",
                linewidth=1.5,
                label=f"Best Epoch ({best_epoch})",
            )

        ax.set_title(sub_title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=11)
        ax.set_ylabel("MSE Loss", fontsize=11)
        ax.tick_params(axis="both", labelsize=10)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=10, loc="best")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_validation_comparison(
    histories: dict[str, dict[str, list[float]]],
    title: str,
    save_path: str | Path,
    dpi: int = DEFAULT_DPI,
) -> Path:
    """Plot Validation Loss curves across multiple FNN configurations.

    Args:
        histories: Mapping from configuration label to history dict containing 'val_loss'.
        title: Chart title.
        save_path: Output PNG file path.
        dpi: Output resolution in dots per inch.

    Returns:
        Resolved Path of the saved PNG figure.
    """
    apply_plot_style()
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax_full, ax_zoom = axes[0], axes[1]

    for idx, (label, hist) in enumerate(histories.items()):
        val_loss = hist["val_loss"]
        epochs = np.arange(1, len(val_loss) + 1)
        color = CONFIG_COLORS[idx % len(CONFIG_COLORS)]
        start = min(30, max(0, len(val_loss) // 10))

        # Keep Baseline semi-transparent wider line beneath dashed Early Stopping so both remain visible
        if idx == 0:
            lw, ls, al, zo = 2.3, "-", 0.55, 2
        elif idx == 1:
            lw, ls, al, zo = 1.6, "--", 0.90, 4
        elif idx == 2:
            lw, ls, al, zo = 1.6, "-", 0.80, 3
        else:
            lw, ls, al, zo = 1.5, "-.", 0.85, 5

        ax_full.plot(epochs, val_loss, label=label, color=color, linewidth=lw, linestyle=ls, alpha=al, zorder=zo)
        ax_zoom.plot(epochs[start:], val_loss[start:], label=label, color=color, linewidth=lw, linestyle=ls, alpha=al, zorder=zo)

    ax_full.set_title("Full Validation Curves", fontsize=11, fontweight="bold")
    ax_zoom.set_title("Zoomed Convergence Region", fontsize=11, fontweight="bold")

    for ax in (ax_full, ax_zoom):
        ax.set_xlabel("Epoch", fontsize=11)
        ax.set_ylabel("Validation MSE Loss", fontsize=11)
        ax.tick_params(axis="both", labelsize=10)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=9.0, loc="best")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_prediction_scatter(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    save_path: str | Path,
    dpi: int = DEFAULT_DPI,
) -> Path:
    """Plot predicted vs actual regression values against the y = x reference line.

    Args:
        y_true: Ground-truth targets of shape (N,) or (N, 1).
        y_pred: Predicted targets of shape (N,) or (N, 1).
        title: Chart title.
        save_path: Output PNG file path.
        dpi: Output resolution in dots per inch.

    Returns:
        Resolved Path of the saved PNG figure.
    """
    apply_plot_style()
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    y_t = np.asarray(y_true, dtype=np.float64).ravel()
    y_p = np.asarray(y_pred, dtype=np.float64).ravel()

    min_val = float(min(y_t.min(), y_p.min()))
    max_val = float(max(y_t.max(), y_p.max()))

    fig, ax = plt.subplots(figsize=DEFAULT_FIGSIZE)
    ax.scatter(y_t, y_p, alpha=0.65, color=COLOR_TRAIN, edgecolors="white", linewidth=0.5)
    ax.plot(
        [min_val, max_val],
        [min_val, max_val],
        color=COLOR_REF,
        linestyle="--",
        linewidth=1.5,
        label="Ideal (y = y_hat)",
    )

    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Actual Compressive Strength (MPa)", fontsize=11)
    ax.set_ylabel("Predicted Compressive Strength (MPa)", fontsize=11)
    ax.tick_params(axis="both", labelsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=10, loc="best")

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_prediction_comparison(
    y_true: np.ndarray,
    baseline_pred: np.ndarray,
    es_pred: np.ndarray,
    best_pred: np.ndarray,
    best_label: str,
    save_path: str | Path,
    dpi: int = DEFAULT_DPI,
) -> Path:
    """Compare Test Predictions against FNN Baseline using equal-size translucent circle dots.

    Creates a two-panel scatter figure:
      - Left panel: (i) FNN Baseline vs. (ii) FNN + Early Stopping
      - Right panel: (i) FNN Baseline vs. Best Model ((iii) FNN + L2 Regularization)
    Baseline uses lighter sky-blue circle dots and the compared model uses equal-size
    darker crimson translucent dots so overlapping and shifted samples are both clearly visible.
    """
    apply_plot_style()
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    y_t = np.asarray(y_true, dtype=np.float64).ravel()
    b_p = np.asarray(baseline_pred, dtype=np.float64).ravel()
    e_p = np.asarray(es_pred, dtype=np.float64).ravel()
    best_p = np.asarray(best_pred, dtype=np.float64).ravel()

    base_mse = float(np.mean((b_p - y_t) ** 2))
    base_rmse = float(np.sqrt(base_mse))
    es_mse = float(np.mean((e_p - y_t) ** 2))
    es_rmse = float(np.sqrt(es_mse))
    best_mse = float(np.mean((best_p - y_t) ** 2))
    best_rmse = float(np.sqrt(best_mse))

    min_val = float(min(y_t.min(), b_p.min(), e_p.min(), best_p.min()))
    max_val = float(max(y_t.max(), b_p.max(), e_p.max(), best_p.max()))
    pad = 2.0

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), sharex=True, sharey=True)

    comparisons = [
        (
            axes[0],
            e_p,
            f"(ii) FNN + Early Stopping (RMSE = {es_rmse:.2f})",
            "(i) FNN Baseline vs. (ii) Early Stopping",
            f"Baseline RMSE: {base_rmse:.2f} MPa\nEarly Stopping: {es_rmse:.2f} MPa (+{es_rmse - base_rmse:.2f})",
        ),
        (
            axes[1],
            best_p,
            f"{best_label} [Best] (RMSE = {best_rmse:.2f})",
            f"(i) FNN Baseline vs. {best_label}",
            f"Baseline RMSE: {base_rmse:.2f} MPa\n{best_label.split(') ')[-1]}: {best_rmse:.2f} MPa ({(best_rmse - base_rmse) / base_rmse * 100:.2f}%)",
        ),
    ]

    dot_size = 46
    for ax, comp_p, comp_leg, sub_title, badge_txt in comparisons:
        ax.plot(
            [min_val - pad, max_val + pad],
            [min_val - pad, max_val + pad],
            color="#475569",
            linestyle="--",
            linewidth=1.4,
            label="Ideal (y = y_hat)",
            zorder=2,
        )
        # Equal-size circle dots: Baseline lighter sky-blue, compared model darker crimson translucent
        ax.scatter(
            y_t,
            b_p,
            s=dot_size,
            color="#38BDF8",
            alpha=0.72,
            edgecolors="#0284C7",
            linewidths=0.45,
            label=f"(i) FNN Baseline (RMSE = {base_rmse:.2f})",
            zorder=3,
        )
        ax.scatter(
            y_t,
            comp_p,
            s=dot_size,
            color="#DC2626",
            alpha=0.52,
            edgecolors="none",
            label=comp_leg,
            zorder=4,
        )

        ax.text(
            0.97,
            0.05,
            badge_txt,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=9.0,
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "alpha": 0.92},
            zorder=5,
        )
        ax.set_title(sub_title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Actual Compressive Strength (MPa)", fontsize=11)
        ax.tick_params(axis="both", labelsize=10)
        ax.set_xlim(min_val - pad, max_val + pad)
        ax.set_ylim(min_val - pad, max_val + pad)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8.6, loc="upper left")

    axes[0].set_ylabel("Predicted Compressive Strength (MPa)", fontsize=11)
    fig.suptitle(
        "Test Predictions Comparison Against FNN Baseline (155 Test Samples)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_q1_metrics_comparison(
    results: list[dict[str, object]],
    save_path: str | Path,
    dpi: int = DEFAULT_DPI,
) -> Path:
    """Plot bar charts comparing Test MSE, RMSE, and MAE across the 4 FNN configurations.

    Args:
        results: List of evaluation summary dicts for each configuration.
        save_path: Destination PNG path.
        dpi: Output resolution in dots per inch.

    Returns:
        Resolved Path of the saved PNG figure.
    """
    apply_plot_style()
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    labels = [str(r["Config"]) for r in results]
    mse_vals = [float(r["Test_MSE"]) for r in results]
    rmse_vals = [float(r["Test_RMSE"]) for r in results]
    mae_vals = [float(r["Test_MAE"]) for r in results]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    x = np.arange(len(labels))

    metric_specs = [
        (axes[0], mse_vals, "Test MSE (MPa²) ↓", "{:.2f}"),
        (axes[1], rmse_vals, "Test RMSE (MPa) ↓", "{:.2f}"),
        (axes[2], mae_vals, "Test MAE (MPa) ↓", "{:.2f}"),
    ]

    std_keys = ["Test_MSE_std", "Test_RMSE_std", "Test_MAE_std"]
    for (ax, vals, title, fmt), std_key in zip(metric_specs, std_keys):
        errs = [float(r.get(std_key, 0.0)) for r in results]
        bars = ax.bar(
            x,
            vals,
            yerr=errs if any(e > 0 for e in errs) else None,
            capsize=4,
            color=CONFIG_COLORS[: len(labels)],
            width=0.55,
            edgecolor="black",
            linewidth=0.7,
        )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=9)
        top_max = max((v + e for v, e in zip(vals, errs)), default=1.0)
        offset = top_max * 0.025
        ax.set_ylim(0, top_max * 1.25)

        for bar, val, err in zip(bars, vals, errs):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + err + offset,
                fmt.format(val),
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

    fig.suptitle(
        "Test Set Performance Across 4 FNN Configurations (Concrete UCI, Mean +/- Std over 5 seeds)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ============================================================================
# Question 2b — LSTM Time-Series Plotting Functions [Nam - TV3]
# ============================================================================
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

    # Use all positive values across epochs to set clean log-scale y-axis limits
    pos_vals: list[float] = []
    for name in model_names:
        hist = histories[name]
        for key in ("train_loss", "val_loss"):
            pos_vals.extend(float(v) for v in hist[key] if float(v) > 0.0)  # type: ignore[union-attr]
    y_lower = min(pos_vals) * 0.8 if pos_vals else None
    y_upper = max(pos_vals) * 1.35 if pos_vals else None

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

        ax.set_yscale("log")
        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=11)
        if idx == 0:
            ax.set_ylabel("Scaled MSE Loss (log scale)", fontsize=11)
        if y_lower is not None and y_upper is not None:
            ax.set_ylim(y_lower, y_upper)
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
