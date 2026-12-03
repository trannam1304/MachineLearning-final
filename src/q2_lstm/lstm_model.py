"""Keras LSTM architectures for Question 2b: Baseline, Regularized, and Extended (Stacked/BiLSTM)."""

from __future__ import annotations

import tensorflow as tf


def build_baseline_lstm(
    input_shape: tuple[int, int],
    hidden_size: int = 64,
    dropout_rate: float = 0.0,
    l2_reg: float = 0.0,
    lr: float = 2e-3,
    dense_units: int = 64,
) -> tf.keras.Model:
    """Build single-layer Keras LSTM baseline model compiled with MSE loss.

    Args:
        input_shape: Input sequence shape (seq_len, num_features).
        hidden_size: Number of hidden units in the LSTM layer.
        dropout_rate: Dropout probability applied after the LSTM and intermediate Dense layer.
        l2_reg: L2 weight decay coefficient (lambda_l2) applied to kernel weights.
        lr: Learning rate for the Adam optimizer.
        dense_units: Number of hidden units in the intermediate projection layer.

    Returns:
        Compiled tf.keras.Model ready for training.
    """
    kernel_reg = tf.keras.regularizers.l2(l2_reg) if l2_reg > 0.0 else None

    layers: list[tf.keras.layers.Layer] = [
        tf.keras.layers.Input(shape=input_shape, name="input_sequence"),
        tf.keras.layers.LSTM(
            units=hidden_size,
            return_sequences=False,
            kernel_regularizer=kernel_reg,
            name="lstm_layer_1",
        ),
    ]
    if dropout_rate > 0.0:
        layers.append(tf.keras.layers.Dropout(rate=dropout_rate, name="dropout_1"))

    if dense_units > 0:
        layers.append(
            tf.keras.layers.Dense(
                units=dense_units,
                activation="relu",
                kernel_regularizer=kernel_reg,
                name="dense_hidden",
            )
        )

    layers.append(tf.keras.layers.Dense(units=1, activation="linear", name="output_mw"))

    model = tf.keras.Sequential(layers, name="LSTM_SingleLayer")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="mse",
        metrics=[
            # Pure MSE without the L2 penalty (the Keras total loss includes regularization).
            tf.keras.metrics.MeanSquaredError(name="mse"),
            tf.keras.metrics.MeanAbsoluteError(name="mae"),
        ],
    )
    return model


def build_regularized_lstm(
    input_shape: tuple[int, int],
    hidden_size: int = 64,
    dropout_rate: float = 0.2,
    l2_reg: float = 1e-5,
    lr: float = 2e-3,
    dense_units: int = 64,
) -> tf.keras.Model:
    """Build single-layer LSTM with Dropout and L2 Regularization to mitigate overfitting.

    Args:
        input_shape: Input sequence shape (seq_len, num_features).
        hidden_size: Number of hidden units in the LSTM layer.
        dropout_rate: Dropout probability after the LSTM layer.
        l2_reg: L2 regularization factor (lambda_l2) on kernel weights.
        lr: Learning rate for the Adam optimizer.
        dense_units: Number of units in the intermediate ReLU Dense layer.

    Returns:
        Compiled regularized tf.keras.Model.
    """
    return build_baseline_lstm(
        input_shape=input_shape,
        hidden_size=hidden_size,
        dropout_rate=dropout_rate,
        l2_reg=l2_reg,
        lr=lr,
        dense_units=dense_units,
    )


def build_extended_lstm(
    input_shape: tuple[int, int],
    hidden_sizes: tuple[int, int] = (64, 64),
    dropout_rate: float = 0.2,
    l2_reg: float = 1e-5,
    lr: float = 3e-3,
    bidirectional: bool = False,
    dense_units: int = 64,
) -> tf.keras.Model:
    """Build extended LSTM model (Stacked 2-layer LSTM or Bidirectional LSTM) for 2b-c.

    Args:
        input_shape: Input sequence shape (seq_len, num_features).
        hidden_sizes: Tuple of (layer1_units, layer2_units) for the two stacked LSTM layers.
        dropout_rate: Dropout rate applied after each LSTM block to control overfitting.
        l2_reg: L2 regularization factor (lambda_l2) applied to kernel weights.
        lr: Learning rate for the Adam optimizer.
        bidirectional: If True, wrap each LSTM layer in tf.keras.layers.Bidirectional
            operating strictly within the historical window [t - seq_len, ..., t - 1].
        dense_units: Number of units in the post-LSTM Dense ReLU head.

    Returns:
        Compiled extended tf.keras.Model.
    """
    kernel_reg = tf.keras.regularizers.l2(l2_reg) if l2_reg > 0.0 else None
    units_1, units_2 = hidden_sizes

    lstm_1 = tf.keras.layers.LSTM(
        units=units_1,
        return_sequences=True,
        kernel_regularizer=kernel_reg,
        name="stacked_lstm_1",
    )
    lstm_2 = tf.keras.layers.LSTM(
        units=units_2,
        return_sequences=False,
        kernel_regularizer=kernel_reg,
        name="stacked_lstm_2",
    )

    layer_1: tf.keras.layers.Layer = (
        tf.keras.layers.Bidirectional(lstm_1, name="bilstm_1")
        if bidirectional
        else lstm_1
    )
    layer_2: tf.keras.layers.Layer = (
        tf.keras.layers.Bidirectional(lstm_2, name="bilstm_2")
        if bidirectional
        else lstm_2
    )

    layers: list[tf.keras.layers.Layer] = [
        tf.keras.layers.Input(shape=input_shape, name="input_sequence"),
        layer_1,
        layer_2,
    ]
    if dropout_rate > 0.0:
        layers.append(tf.keras.layers.Dropout(rate=dropout_rate, name="dropout_2"))

    if dense_units > 0:
        layers.append(
            tf.keras.layers.Dense(
                units=dense_units,
                activation="relu",
                kernel_regularizer=kernel_reg,
                name="dense_hidden",
            )
        )

    layers.append(tf.keras.layers.Dense(units=1, activation="linear", name="output_mw"))

    model_name = "BiLSTM_Extended" if bidirectional else "Stacked_LSTM_Extended"
    model = tf.keras.Sequential(layers, name=model_name)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="mse",
        metrics=[
            # Pure MSE without the L2 penalty (the Keras total loss includes regularization).
            tf.keras.metrics.MeanSquaredError(name="mse"),
            tf.keras.metrics.MeanAbsoluteError(name="mae"),
        ],
    )
    return model
