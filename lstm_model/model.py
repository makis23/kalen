"""Keras LSTM that forecasts the next trading day's log return."""

from __future__ import annotations

import random

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_lstm(lookback: int, n_features: int, learning_rate: float = 1e-3) -> keras.Model:
    """Two LSTM layers. Smaller than the original three-layer net, with the same dropout.

    The original notebook used three LSTM(50) layers on a 4-day window and always
    trained for 25 epochs. Two layers plus early stopping is the overfitting control.
    Gradient clipping limits the exploding-gradient failures called out in the brief.
    """
    inputs = keras.Input(shape=(lookback, n_features))
    x = layers.LSTM(64, return_sequences=True)(inputs)
    x = layers.Dropout(0.2)(x)
    x = layers.LSTM(32)(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(1)(x)
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0),
        loss="mse",
    )
    return model


def train_lstm(
    model: keras.Model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    batch_size: int,
) -> keras.callbacks.History:
    """Early stopping watches validation loss only. The test set is not in this loop."""
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-5,
        ),
    ]
    return model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        callbacks=callbacks,
        verbose=2,
    )


def predict_returns(model: keras.Model, x_scaled: np.ndarray, scalers) -> np.ndarray:
    raw = model.predict(x_scaled, verbose=0).reshape(-1)
    return scalers.inverse_y(raw)
