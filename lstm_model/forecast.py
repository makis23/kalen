"""Holdout metrics, the recursive multi-day path, and the charts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay

from lstm_model.data import Scalers, build_feature_frame, latest_window

_US_SESSION = CustomBusinessDay(calendar=USFederalHolidayCalendar())


def _next_us_session():
    """One NYSE-style session. Skips weekends and US federal holidays such as Veterans Day."""
    return _US_SESSION


def price_from_return(close_t: np.ndarray, log_return: np.ndarray) -> np.ndarray:
    return close_t * np.exp(log_return)


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual = np.asarray(actual, dtype=np.float64).reshape(-1)
    predicted = np.asarray(predicted, dtype=np.float64).reshape(-1)
    if len(actual) != len(predicted):
        raise ValueError(f"Length mismatch: {len(actual)} actual vs {len(predicted)} predicted.")
    error = predicted - actual
    denom = np.where(np.abs(actual) < 1e-8, np.nan, actual)
    mape = float(np.nanmean(np.abs(error / denom)) * 100.0)
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mape": mape,
    }


def directional_accuracy(actual_return: np.ndarray, predicted_return: np.ndarray) -> dict[str, float]:
    actual_return = np.asarray(actual_return, dtype=np.float64).reshape(-1)
    predicted_return = np.asarray(predicted_return, dtype=np.float64).reshape(-1)
    mask = np.sign(actual_return) != 0
    if mask.sum() == 0:
        accuracy = float("nan")
    else:
        accuracy = float(np.mean(np.sign(actual_return[mask]) == np.sign(predicted_return[mask])))
    up_rate = float(np.mean(actual_return > 0))
    majority = float(max(up_rate, 1.0 - up_rate))
    return {
        "directional_accuracy": accuracy,
        "up_day_rate": up_rate,
        "majority_class_accuracy": majority,
    }


def one_step_frame(
    dates: pd.DatetimeIndex,
    close_t: np.ndarray,
    actual_return: np.ndarray,
    predicted_return: np.ndarray,
    target_close: np.ndarray,
) -> pd.DataFrame:
    predicted_close = price_from_return(close_t, predicted_return)
    naive_close = close_t.copy()
    return pd.DataFrame(
        {
            "decision_date": dates,
            "close_t": close_t,
            "actual_return": actual_return,
            "predicted_return": predicted_return,
            "actual_close": target_close,
            "predicted_close": predicted_close,
            "naive_close": naive_close,
        }
    )


def recursive_forecast(
    history: pd.DataFrame,
    model,
    scalers: Scalers,
    lookback: int,
    horizon: int,
    future_index: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Feed each predicted close back in and forecast the next trading day.

    Future volume is unknown, so each synthetic bar keeps the last observed
    volume. High and low are set to the predicted close because this model does
    not forecast the intraday range. That is a stated limit of the loop.
    """
    hist = history.copy()
    rows: list[dict] = []
    for step in range(horizon):
        frame = build_feature_frame(hist)
        window, decision_date = latest_window(frame, lookback)
        x = scalers.transform_x(window[np.newaxis, ...])
        pred_return = float(predict_one(model, x, scalers))
        last_close = float(hist["Close"].iloc[-1])
        next_close = float(last_close * np.exp(pred_return))
        if future_index is not None:
            next_day = pd.Timestamp(future_index[step])
        else:
            next_day = pd.Timestamp(hist.index[-1]) + _next_us_session()
        volume = float(hist["Volume"].iloc[-1])
        synthetic = pd.DataFrame(
            {
                "Open": next_close,
                "High": next_close,
                "Low": next_close,
                "Close": next_close,
                "Volume": volume,
            },
            index=pd.DatetimeIndex([next_day]),
        )
        hist = pd.concat([hist, synthetic])
        rows.append(
            {
                "date": next_day,
                "origin_date": decision_date,
                "step": step + 1,
                "predicted_return": pred_return,
                "predicted_close": next_close,
            }
        )
    return pd.DataFrame(rows)


def predict_one(model, x_scaled: np.ndarray, scalers: Scalers) -> float:
    raw = model.predict(x_scaled, verbose=0).reshape(-1)[0]
    return float(scalers.inverse_y(np.array([raw]))[0])


def backtest_recursive(
    df: pd.DataFrame,
    model,
    scalers: Scalers,
    lookback: int,
    horizon: int,
    origins: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Replay the loop from past decision dates and compare with the closes that followed."""
    records: list[dict] = []
    for origin in origins:
        loc = df.index.get_loc(pd.Timestamp(origin))
        if isinstance(loc, slice) or not isinstance(loc, (int, np.integer)):
            continue
        loc = int(loc)
        future = df.iloc[loc + 1 : loc + 1 + horizon]
        if len(future) < horizon:
            continue
        path = recursive_forecast(
            df.iloc[: loc + 1],
            model,
            scalers,
            lookback,
            horizon,
            future_index=pd.DatetimeIndex(future.index),
        )
        for row, actual_close in zip(path.itertuples(index=False), future["Close"].to_numpy()):
            records.append(
                {
                    "origin": pd.Timestamp(origin),
                    "date": row.date,
                    "horizon": int(row.step),
                    "predicted_close": float(row.predicted_close),
                    "actual_close": float(actual_close),
                }
            )
    if not records:
        raise RuntimeError("Recursive backtest produced no rows. The test window may be shorter than the horizon.")
    return pd.DataFrame(records)


def horizon_mae(backtest: pd.DataFrame) -> dict[int, float]:
    scores: dict[int, float] = {}
    for horizon, group in backtest.groupby("horizon"):
        scores[int(horizon)] = float(np.mean(np.abs(group["predicted_close"] - group["actual_close"])))
    return scores


def signal_strength(predicted_return: float, recent_volatility: float) -> float:
    """How large the call is relative to recent daily movement. Not a probability."""
    vol = max(float(recent_volatility), 1e-4)
    return float(np.clip(abs(predicted_return) / vol, 0.0, 3.0) / 3.0)


def save_charts(
    test_frame: pd.DataFrame,
    history: pd.DataFrame,
    forward: pd.DataFrame,
    ticker: str,
    path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    view = test_frame.tail(180)
    axes[0].plot(view["decision_date"], view["actual_close"], color="black", linewidth=1.2, label="Actual next close")
    axes[0].plot(view["decision_date"], view["predicted_close"], color="green", linewidth=1.0, label="LSTM next close")
    axes[0].plot(view["decision_date"], view["naive_close"], color="gray", linewidth=0.8, linestyle="--", label="Naive (no change)")
    axes[0].set_title(f"{ticker} holdout: one-step close forecast")
    axes[0].set_ylabel("Price")
    axes[0].legend(loc="upper left")
    axes[0].grid(True, alpha=0.3)

    context = history.tail(20)
    axes[1].plot(context.index, context["Close"], color="black", marker="o", linewidth=1.2, label="Last 20 closes")
    axes[1].plot(
        forward["date"],
        forward["predicted_close"],
        color="green",
        marker="s",
        linestyle="--",
        linewidth=1.2,
        label="Recursive forecast",
    )
    axes[1].axvline(context.index[-1], color="gray", linestyle=":", linewidth=1)
    axes[1].set_title(f"{ticker} recursive path from the latest close")
    axes[1].set_ylabel("Price")
    axes[1].legend(loc="upper left")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
