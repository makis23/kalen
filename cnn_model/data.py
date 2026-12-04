"""Causal pattern windows for the 1D-CNN.

Features at day t use prices through the close of t. The label uses the close
five sessions later, and only as a target. A flat recent trend with no range
exit is left unlabeled, because continuation and reversal are undefined there.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from lstm_model.data import download_ohlcv

FEATURE_COLS = ["log_return", "hl_range", "body", "log_volume_change", "channel_pos"]
CLASSES = ("continuation", "reversal", "breakout")
CONTINUATION = 0
REVERSAL = 1
BREAKOUT = 2

HORIZON = 5
TREND_LOOKBACK = 10
CHANNEL = 20
VOL_LOOKBACK = 20
MIN_TREND = 0.01
MOVE_MULT = 0.5
LOOKBACK = 20


def build_pattern_frame(df: pd.DataFrame) -> pd.DataFrame:
    """One row per session. `label` is -1 when that session is not used for training."""
    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    opened = df["Open"].astype(float)
    volume = df["Volume"].astype(float).clip(lower=0)

    log_close = np.log(close.where(close > 0))
    log_return = log_close.diff()
    log_volume = np.log(volume.where(volume > 0))
    prior_high = high.rolling(CHANNEL, min_periods=CHANNEL).max()
    prior_low = low.rolling(CHANNEL, min_periods=CHANNEL).min()
    span = (prior_high - prior_low).where(lambda s: s > 0)
    daily_vol = log_return.rolling(VOL_LOOKBACK, min_periods=VOL_LOOKBACK).std()
    past_return = log_close - log_close.shift(TREND_LOOKBACK)
    forward_close = close.shift(-HORIZON)
    forward_return = np.log(forward_close.where(forward_close > 0)) - log_close
    typical_move = MOVE_MULT * daily_vol * np.sqrt(HORIZON)

    finite = (
        np.isfinite(past_return)
        & np.isfinite(forward_return)
        & np.isfinite(typical_move)
        & np.isfinite(prior_high)
        & np.isfinite(prior_low)
    )
    outside = (forward_close > prior_high) | (forward_close < prior_low)
    moved = np.abs(forward_return) >= typical_move
    trend = np.abs(past_return) >= MIN_TREND
    same_sign = np.sign(forward_return) == np.sign(past_return)
    opposite = (np.sign(forward_return) != np.sign(past_return)) & (np.sign(forward_return) != 0)

    label = np.full(len(df), -1, dtype=np.int64)
    breakout = finite & outside & moved
    continuation = finite & ~breakout & trend & moved & same_sign
    reversal = finite & ~breakout & trend & moved & opposite
    label[breakout.to_numpy()] = BREAKOUT
    label[continuation.to_numpy()] = CONTINUATION
    label[reversal.to_numpy()] = REVERSAL

    frame = pd.DataFrame(
        {
            "close": close,
            "log_return": log_return,
            "hl_range": (high - low) / close.where(close > 0),
            "body": (close - opened) / opened.where(opened > 0),
            "log_volume_change": log_volume.diff(),
            "channel_pos": (close - prior_low) / span,
            "past_return": past_return,
            "forward_return": forward_return,
            "label": label,
        },
        index=df.index,
    )
    return frame


@dataclass
class WindowSet:
    x: np.ndarray
    y: np.ndarray
    dates: pd.DatetimeIndex
    channel_pos: np.ndarray
    past_return: np.ndarray


def make_windows(frame: pd.DataFrame, lookback: int = LOOKBACK) -> WindowSet:
    if lookback < 2:
        raise ValueError("lookback must be at least 2.")
    features = frame[FEATURE_COLS].to_numpy(dtype=np.float64)
    labels = frame["label"].to_numpy(dtype=np.int64)
    channel = frame["channel_pos"].to_numpy(dtype=np.float64)
    past = frame["past_return"].to_numpy(dtype=np.float64)

    xs: list[np.ndarray] = []
    ys: list[int] = []
    dts: list[pd.Timestamp] = []
    channels: list[float] = []
    pasts: list[float] = []
    for i in range(lookback - 1, len(frame)):
        window = features[i - lookback + 1 : i + 1]
        if labels[i] < 0 or not np.isfinite(window).all():
            continue
        if not np.isfinite(channel[i]) or not np.isfinite(past[i]):
            continue
        xs.append(window)
        ys.append(int(labels[i]))
        dts.append(pd.Timestamp(frame.index[i]))
        channels.append(float(channel[i]))
        pasts.append(float(past[i]))
    if not xs:
        raise RuntimeError("No labeled windows. Need a longer history.")
    return WindowSet(
        x=np.stack(xs).astype(np.float64),
        y=np.asarray(ys, dtype=np.int64),
        dates=pd.DatetimeIndex(dts),
        channel_pos=np.asarray(channels, dtype=np.float64),
        past_return=np.asarray(pasts, dtype=np.float64),
    )


def _slice_windows(windows: WindowSet, sl: slice) -> WindowSet:
    return WindowSet(
        x=windows.x[sl],
        y=windows.y[sl],
        dates=windows.dates[sl],
        channel_pos=windows.channel_pos[sl],
        past_return=windows.past_return[sl],
    )


@dataclass
class Split:
    train: WindowSet
    val: WindowSet
    test: WindowSet


def chronological_split(
    windows: WindowSet,
    test_fraction: float = 0.2,
    val_fraction: float = 0.15,
) -> Split:
    if not 0.05 <= test_fraction <= 0.4:
        raise ValueError("test_fraction must be between 0.05 and 0.4.")
    if not 0.05 <= val_fraction <= 0.4:
        raise ValueError("val_fraction must be between 0.05 and 0.4.")
    n = len(windows.y)
    n_test = max(1, int(round(n * test_fraction)))
    n_trainval = n - n_test
    n_val = max(1, int(round(n_trainval * val_fraction)))
    n_train = n_trainval - n_val
    if n_train < 50:
        raise RuntimeError(
            f"Only {n_train} training windows after the split. Use a longer history."
        )
    train = _slice_windows(windows, slice(0, n_train))
    val = _slice_windows(windows, slice(n_train, n_train + n_val))
    test = _slice_windows(windows, slice(n_train + n_val, n))
    if train.dates.max() >= val.dates.min() or val.dates.max() >= test.dates.min():
        raise RuntimeError("Split overlapped in time. Refusing to train.")
    return Split(train=train, val=val, test=test)


@dataclass
class Scaler:
    x_scaler: StandardScaler

    def transform_x(self, x: np.ndarray) -> np.ndarray:
        n, lookback, n_features = x.shape
        flat = self.x_scaler.transform(x.reshape(-1, n_features))
        return flat.reshape(n, lookback, n_features).astype(np.float32)


def fit_scaler(train: WindowSet) -> Scaler:
    scaler = StandardScaler()
    scaler.fit(train.x.reshape(-1, train.x.shape[-1]))
    return Scaler(x_scaler=scaler)


def latest_window(frame: pd.DataFrame, lookback: int = LOOKBACK) -> tuple[np.ndarray, pd.Timestamp, float, float]:
    """Last complete feature window, including sessions that do not have a label yet."""
    features = frame[FEATURE_COLS].to_numpy(dtype=np.float64)
    channel = frame["channel_pos"].to_numpy(dtype=np.float64)
    past = frame["past_return"].to_numpy(dtype=np.float64)
    for i in range(len(frame) - 1, lookback - 2, -1):
        window = features[i - lookback + 1 : i + 1]
        if np.isfinite(window).all() and np.isfinite(channel[i]) and np.isfinite(past[i]):
            return window.astype(np.float64), pd.Timestamp(frame.index[i]), float(channel[i]), float(past[i])
    raise RuntimeError("Could not build a pattern window from the latest rows.")


def class_counts(y: np.ndarray) -> dict[str, int]:
    counts = {name: int(np.sum(y == idx)) for idx, name in enumerate(CLASSES)}
    counts["total"] = int(len(y))
    return counts


def pattern_rule(channel_pos: np.ndarray, past_return: np.ndarray) -> np.ndarray:
    """Pressed against the 20-day high or low means breakout. Otherwise follow the recent trend."""
    pred = np.where(np.asarray(past_return) >= 0, CONTINUATION, REVERSAL).astype(np.int64)
    edge = (np.asarray(channel_pos) >= 0.8) | (np.asarray(channel_pos) <= 0.2)
    pred[edge] = BREAKOUT
    return pred


def majority_class(y: np.ndarray) -> int:
    values, counts = np.unique(y, return_counts=True)
    return int(values[np.argmax(counts)])
