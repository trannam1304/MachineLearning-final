"""Question 2b - Long Short-Term Memory (LSTM) time-series forecasting package."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "create_sequences": ("src.q2_lstm.data_loader", "create_sequences"),
    "ensure_pjm_csv": ("src.q2_lstm.data_loader", "ensure_pjm_csv"),
    "load_timeseries_data": ("src.q2_lstm.data_loader", "load_timeseries_data"),
    "build_baseline_lstm": ("src.q2_lstm.lstm_model", "build_baseline_lstm"),
    "build_regularized_lstm": ("src.q2_lstm.lstm_model", "build_regularized_lstm"),
    "build_extended_lstm": ("src.q2_lstm.lstm_model", "build_extended_lstm"),
    "train_forecaster": ("src.q2_lstm.train_eval", "train_forecaster"),
    "evaluate_forecaster": ("src.q2_lstm.train_eval", "evaluate_forecaster"),
    "compute_pure_mse": ("src.q2_lstm.train_eval", "compute_pure_mse"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
