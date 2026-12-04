"""Download prices, build causal features, and split them in time order.

Scaling statistics are fit on the training windows only. A test window may
contain recent prices that were already known on the decision date. It never
contributes those rows to the scaler, and its label is never used for training.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = ["log_return", "rvol_20", "log_volume_change", "dist_sma_20"]
TARGET_COL = "target_return"
OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]


def flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse the MultiIndex that current yfinance builds around one ticker."""
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        level0 = list(out.columns.get_level_values(0))
        level1 = list(out.columns.get_level_values(1))
        if "Close" in level0:
            out.columns = level0
        elif "Close" in level1:
            out.columns = level1
        else:
            raise RuntimeError(f"Could not find Close in columns {out.columns.tolist()}.")
    if out.columns.duplicated().any():
        out = out.loc[:, ~out.columns.duplicated()]
    return out


def download_ohlcv(ticker: str, start: str, end: str | None = None) -> pd.DataFrame:
    """Daily OHLCV from Yahoo Finance. `end` is exclusive, matching yfinance."""
    df = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if df is None or len(df) == 0:
        raise RuntimeError(f"No price data returned for {ticker}.")
    df = flatten_columns(df)
    missing = [col for col in OHLCV_COLS if col not in df.columns]
    if missing:
        raise RuntimeError(f"Missing columns {missing} for {ticker}. Got {list(df.columns)}.")
    df = df[OHLCV_COLS].apply(pd.to_numeric, errors="coerce").dropna()
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    if len(df) < 120:
        raise RuntimeError(f"Only {len(df)} rows for {ticker}. Need at least 120 trading days.")
    return df


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Features known at the close of day t, and the return that happens on day t+1.

    Rolling windows end at t. Nothing here reads the close after t except the
    target columns, which are the labels.
    """
    close = df["Close"].astype(float)
    volume = df["Volume"].astype(float).clip(lower=0)
    log_close = np.log(close.where(close > 0))
    log_return = log_close.diff()
    log_volume = np.log(volume.where(volume > 0))
    sma_20 = close.rolling(20, min_periods=20).mean()
    frame = pd.DataFrame(
        {
            "close": close,
            "log_return": log_return,
            "rvol_20": log_return.rolling(20, min_periods=20).std(),
            "log_volume_change": log_volume.diff(),
            "dist_sma_20": close / sma_20 - 1.0,
            "target_return": log_return.shift(-1),
            "target_close": close.shift(-1),
        },
        index=df.index,
    )
    return frame


@dataclass
class WindowSet:
    x: np.ndarray
    y: np.ndarray
    close_t: np.ndarray
    target_close: np.ndarray
    dates: pd.DatetimeIndex


def make_windows(frame: pd.DataFrame, lookback: int) -> WindowSet:
    """One sample per decision date. The label is the next trading day's return."""
    if lookback < 2:
        raise ValueError("lookback must be at least 2.")
    features = frame[FEATURE_COLS].to_numpy(dtype=np.float64)
    target = frame[TARGET_COL].to_numpy(dtype=np.float64)
    close_t = frame["close"].to_numpy(dtype=np.float64)
    target_close = frame["target_close"].to_numpy(dtype=np.float64)
    dates = frame.index

    xs: list[np.ndarray] = []
    ys: list[float] = []
    closes: list[float] = []
    tcloses: list[float] = []
    dts: list[pd.Timestamp] = []
    for i in range(lookback - 1, len(frame) - 1):
        window = features[i - lookback + 1 : i + 1]
        if not np.isfinite(window).all() or not np.isfinite(target[i]):
            continue
        xs.append(window)
        ys.append(float(target[i]))
        closes.append(float(close_t[i]))
        tcloses.append(float(target_close[i]))
        dts.append(pd.Timestamp(dates[i]))
    if not xs:
        raise RuntimeError("No supervised windows. Use a longer history or a shorter lookback.")
    return WindowSet(
        x=np.stack(xs).astype(np.float64),
        y=np.asarray(ys, dtype=np.float64),
        close_t=np.asarray(closes, dtype=np.float64),
        target_close=np.asarray(tcloses, dtype=np.float64),
        dates=pd.DatetimeIndex(dts),
    )


def _slice_windows(windows: WindowSet, sl: slice) -> WindowSet:
    return WindowSet(
        x=windows.x[sl],
        y=windows.y[sl],
        close_t=windows.close_t[sl],
        target_close=windows.target_close[sl],
        dates=windows.dates[sl],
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
    """Train, then validation, then test. No shuffle, no shared dates."""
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
            f"Only {n_train} training windows after the split. "
            "Download a longer history or shorten the lookback."
        )

    train = _slice_windows(windows, slice(0, n_train))
    val = _slice_windows(windows, slice(n_train, n_train + n_val))
    test = _slice_windows(windows, slice(n_train + n_val, n))
    if train.dates.max() >= val.dates.min() or val.dates.max() >= test.dates.min():
        raise RuntimeError("Split overlapped in time. Refusing to train.")
    return Split(train=train, val=val, test=test)


@dataclass
class Scalers:
    x_scaler: StandardScaler
    y_mean: float
    y_std: float
    return_clip: float

    def transform_x(self, x: np.ndarray) -> np.ndarray:
        n, lookback, n_features = x.shape
        flat = self.x_scaler.transform(x.reshape(-1, n_features))
        return flat.reshape(n, lookback, n_features).astype(np.float32)

    def transform_y(self, y: np.ndarray) -> np.ndarray:
        return ((y - self.y_mean) / self.y_std).astype(np.float32)

    def inverse_y(self, y_scaled: np.ndarray) -> np.ndarray:
        raw = np.asarray(y_scaled, dtype=np.float64) * self.y_std + self.y_mean
        return np.clip(raw, -self.return_clip, self.return_clip)


def fit_scalers(train: WindowSet) -> Scalers:
    """Fit on training windows only. Clip forecasts at five training-return standard deviations."""
    scaler = StandardScaler()
    scaler.fit(train.x.reshape(-1, train.x.shape[-1]))
    y_std = float(train.y.std())
    if y_std < 1e-8:
        y_std = 1.0
    return Scalers(
        x_scaler=scaler,
        y_mean=float(train.y.mean()),
        y_std=y_std,
        return_clip=5.0 * y_std,
    )


def latest_window(frame: pd.DataFrame, lookback: int) -> tuple[np.ndarray, pd.Timestamp]:
    """Last complete feature window. Used for the live next-day forecast."""
    features = frame[FEATURE_COLS].to_numpy(dtype=np.float64)
    for i in range(len(frame) - 1, lookback - 2, -1):
        window = features[i - lookback + 1 : i + 1]
        if np.isfinite(window).all():
            return window.astype(np.float64), pd.Timestamp(frame.index[i])
    raise RuntimeError("Could not build a forecast window from the latest rows.")
