"""Small causal 1D-CNN for the three pattern classes."""

from __future__ import annotations

import random

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from cnn_model.data import CLASSES


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def class_weight_map(y: np.ndarray) -> dict[int, float]:
    """Inverse-frequency weights so a common class does not own the loss."""
    weights = {idx: 1.0 for idx in range(len(CLASSES))}
    n = len(y)
    present, counts = np.unique(y, return_counts=True)
    k = max(len(present), 1)
    for label, count in zip(present, counts):
        weights[int(label)] = float(n / (k * count))
    return weights


def build_cnn(lookback: int, n_features: int, learning_rate: float = 1e-3) -> keras.Model:
    """Two causal convolutions. Causal padding keeps each step from seeing later steps in the window."""
    inputs = keras.Input(shape=(lookback, n_features))
    x = layers.Conv1D(32, 3, padding="causal", activation="relu")(inputs)
    x = layers.Conv1D(32, 3, padding="causal", activation="relu")(x)
    x = layers.GlobalMaxPooling1D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation="relu")(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax")(x)
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_cnn(
    model: keras.Model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    batch_size: int,
) -> keras.callbacks.History:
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
        class_weight=class_weight_map(y_train),
        callbacks=callbacks,
        verbose=2,
    )


def predict_proba(model: keras.Model, x_scaled: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict(x_scaled, verbose=0), dtype=np.float64)
