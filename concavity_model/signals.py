"""Trailing-window curvature, turn labels, and the calculus baseline.

The smoother is a Savitzky-Golay polynomial fit on a window that ends at the
decision bar. Derivatives are taken at that right edge, so a later price cannot
move today's slope or curvature. Centered Savitzky-Golay is not used.

The label looks at the next few bars only. It is the target, not an input.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

NO_TURN = 0
LOCAL_HIGH = 1
LOCAL_LOW = 2
INFLECTION = 3
CLASSES = ("no_turn", "local_high", "local_low", "inflection")

FEATURE_COLS = (
    "sg_slope",
    "sg_curvature",
    "sg_slope_change",
    "sg_curv_change",
    "ret_window",
    "rvol",
    "channel_pos",
)

# horizon: bars after the decision used only for the label
# window: trailing bars used for the polynomial and the other features
TIMEFRAMES = {
    "daily": {"rule": None, "horizon": 10, "window": 11, "train": True},
    "weekly": {"rule": "W-FRI", "horizon": 4, "window": 7, "train": True},
    "monthly": {"rule": "ME", "horizon": 3, "window": 5, "train": True},
    "quarterly": {"rule": "QE", "horizon": 2, "window": 5, "train": False},
}
POLYORDER = 2
MARGIN_MULT = 0.75
TRAIN_MIN = 40
TURN_MIN = 8


def edge_derivatives(y: np.ndarray, polyorder: int = POLYORDER) -> tuple[float, float]:
    """Slope and curvature at the last point of `y`, in units per bar and per bar squared."""
    values = np.asarray(y, dtype=float)
    if len(values) <= polyorder or not np.isfinite(values).all():
        return float("nan"), float("nan")
    centered = np.arange(len(values), dtype=float) - (len(values) - 1)
    coef = np.polyfit(centered, values, polyorder)
    slope = float(coef[-2]) if polyorder >= 1 else 0.0
    curvature = float(2.0 * coef[-3]) if polyorder >= 2 else 0.0
    return slope, curvature


def classify_future(close_now: float, future: np.ndarray, margin_log: float) -> int:
    """Label the path after the decision close.

    A local high is an interior peak that stands above both the decision close
    and the close at the end of the horizon, by at least `margin_log`. A local
    low is the same test upside down. If both fire, the larger excursion wins.
    An inflection is a bend: the first half and the second half move opposite
    ways, each by at least half the margin, without clearing the extremum test.
    """
    path = np.asarray(future, dtype=float)
    if close_now <= 0 or len(path) < 2 or not np.isfinite(path).all() or np.any(path <= 0):
        return -1
    if not np.isfinite(margin_log) or margin_log < 0:
        return -1
    log_now = float(np.log(close_now))
    log_path = np.log(path)
    log_end = float(log_path[-1])
    interior = log_path[:-1]
    above_both = float(interior.max() - max(log_now, log_end))
    below_both = float(min(log_now, log_end) - interior.min())
    is_high = above_both > 0 and above_both >= margin_log
    is_low = below_both > 0 and below_both >= margin_log
    if is_high or is_low:
        if is_high and (not is_low or above_both >= below_both):
            return LOCAL_HIGH
        return LOCAL_LOW
    mid = len(log_path) // 2
    first = float(log_path[mid - 1] - log_now)
    second = float(log_path[-1] - log_path[mid - 1])
    half = 0.5 * margin_log
    if abs(first) >= half and abs(second) >= half and np.sign(first) != np.sign(second):
        return INFLECTION
    return NO_TURN


def calculus_rule(slope: np.ndarray, curvature: np.ndarray, curv_change: np.ndarray) -> np.ndarray:
    """Rising and bending down means a high is forming. Falling and bending up means a low.

    A curvature sign change that is not already one of those two calls is an inflection.
    """
    slope = np.asarray(slope, dtype=float)
    curvature = np.asarray(curvature, dtype=float)
    previous = curvature - np.asarray(curv_change, dtype=float)
    pred = np.full(len(slope), NO_TURN, dtype=np.int64)
    pred[(slope > 0) & (curvature < 0)] = LOCAL_HIGH
    pred[(slope < 0) & (curvature > 0)] = LOCAL_LOW
    flipped = (np.sign(curvature) != np.sign(previous)) & (np.sign(curvature) != 0) & (np.sign(previous) != 0)
    pred[flipped & (pred == NO_TURN)] = INFLECTION
    return pred


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """One bar per period, stamped with the last session that actually printed.

    Pandas period-end labels would call an unfinished November bar 30 November
    and an unfinished quarter 31 December. The stamp here is the last row inside
    the bin.
    """
    grouped = (
        df.resample(rule)
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
        .dropna(how="any")
    )
    last_session = df["Close"].resample(rule).apply(lambda series: series.index.max() if len(series) else pd.NaT)
    last_session = last_session.reindex(grouped.index)
    grouped.index = pd.DatetimeIndex(last_session)
    grouped = grouped[~grouped.index.isna()]
    grouped = grouped[~grouped.index.duplicated(keep="last")]
    return grouped.sort_index()


def prices_for_timeframe(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    spec = TIMEFRAMES[timeframe]
    if spec["rule"] is None:
        return df
    return resample_ohlcv(df, spec["rule"])


def build_concavity_frame(
    df: pd.DataFrame,
    timeframe: str,
    margin_mult: float = MARGIN_MULT,
) -> pd.DataFrame:
    spec = TIMEFRAMES[timeframe]
    horizon = int(spec["horizon"])
    window = int(spec["window"])
    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    n = len(df)

    raw_slope = np.full(n, np.nan)
    raw_curv = np.full(n, np.nan)
    close_values = close.to_numpy(dtype=float)
    for i in range(window - 1, n):
        raw_slope[i], raw_curv[i] = edge_derivatives(close_values[i - window + 1 : i + 1])

    safe_close = close.where(close > 0)
    sg_slope = pd.Series(raw_slope, index=df.index) / safe_close
    sg_curvature = pd.Series(raw_curv, index=df.index) / safe_close
    sg_slope_change = sg_slope.diff()
    sg_curv_change = sg_curvature.diff()
    ret_window = np.log(safe_close) - np.log(safe_close.shift(window - 1))
    rvol = np.log(safe_close).diff().rolling(window, min_periods=window).std()

    channel = np.full(n, np.nan)
    high_values = high.to_numpy(dtype=float)
    low_values = low.to_numpy(dtype=float)
    for i in range(window - 1, n):
        hi = float(np.max(high_values[i - window + 1 : i + 1]))
        lo = float(np.min(low_values[i - window + 1 : i + 1]))
        span = hi - lo
        if span > 0 and np.isfinite(close_values[i]):
            channel[i] = (close_values[i] - lo) / span

    labels = np.full(n, -1, dtype=np.int64)
    rvol_values = rvol.to_numpy(dtype=float)
    for i in range(n - horizon):
        vol = rvol_values[i]
        if not np.isfinite(vol) or vol < 0 or not np.isfinite(raw_slope[i]):
            continue
        future = close_values[i + 1 : i + 1 + horizon]
        labels[i] = classify_future(float(close_values[i]), future, float(margin_mult * vol * np.sqrt(horizon)))

    frame = pd.DataFrame(
        {
            "close": close,
            "sg_slope": sg_slope,
            "sg_curvature": sg_curvature,
            "sg_slope_change": sg_slope_change,
            "sg_curv_change": sg_curv_change,
            "ret_window": ret_window,
            "rvol": rvol,
            "channel_pos": channel,
            "label": labels,
        },
        index=df.index,
    )
    return frame


@dataclass
class WindowSet:
    x: np.ndarray
    y: np.ndarray
    dates: pd.DatetimeIndex
    slope: np.ndarray
    curvature: np.ndarray
    curv_change: np.ndarray
    close: np.ndarray


def make_windows(frame: pd.DataFrame) -> WindowSet:
    features = frame.loc[:, FEATURE_COLS]
    valid = features.notna().all(axis=1) & (frame["label"] >= 0)
    kept = frame.loc[valid]
    if kept.empty:
        raise RuntimeError("No labeled concavity windows.")
    return WindowSet(
        x=kept.loc[:, FEATURE_COLS].to_numpy(dtype=np.float64),
        y=kept["label"].to_numpy(dtype=np.int64),
        dates=pd.DatetimeIndex(kept.index),
        slope=kept["sg_slope"].to_numpy(dtype=np.float64),
        curvature=kept["sg_curvature"].to_numpy(dtype=np.float64),
        curv_change=kept["sg_curv_change"].to_numpy(dtype=np.float64),
        close=kept["close"].to_numpy(dtype=np.float64),
    )


def _slice(windows: WindowSet, sl: slice) -> WindowSet:
    return WindowSet(
        x=windows.x[sl],
        y=windows.y[sl],
        dates=windows.dates[sl],
        slope=windows.slope[sl],
        curvature=windows.curvature[sl],
        curv_change=windows.curv_change[sl],
        close=windows.close[sl],
    )


@dataclass
class Split:
    train: WindowSet
    test: WindowSet


def chronological_split(windows: WindowSet, test_fraction: float = 0.2) -> Split:
    if not 0.05 <= test_fraction <= 0.4:
        raise ValueError("test_fraction must be between 0.05 and 0.4.")
    n = len(windows.y)
    n_test = max(1, int(round(n * test_fraction)))
    n_train = n - n_test
    if n_train < 1:
        raise RuntimeError("Split left no training rows.")
    train = _slice(windows, slice(0, n_train))
    test = _slice(windows, slice(n_train, n))
    if len(train.dates) and len(test.dates) and train.dates.max() >= test.dates.min():
        raise RuntimeError("Split overlapped in time. Refusing to train.")
    return Split(train=train, test=test)


def class_counts(y: np.ndarray) -> dict[str, int]:
    counts = {name: int(np.sum(np.asarray(y) == idx)) for idx, name in enumerate(CLASSES)}
    counts["total"] = int(len(y))
    return counts


def latest_feature_row(frame: pd.DataFrame) -> pd.Series:
    features = frame.loc[:, FEATURE_COLS]
    valid = features.notna().all(axis=1)
    if not valid.any():
        raise RuntimeError("No complete curvature row.")
    return frame.loc[valid].iloc[-1]
