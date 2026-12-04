"""Turn a live chain into a rank. The score is fixed. It is not fit to option profits.

score = -(implied vol - realized vol) - spread fraction

A higher score is an implied vol closer to, or below, the stock's recent
realized vol, and a tighter bid-ask. A contract with no bid is not scored.
Yahoo's feed often sends a zero bid and a zero ask while the US cash session
is closed. Those rows stay in the chain file and stay out of the ranking.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from options_model.pricing import DIVIDEND_YIELD, RISK_FREE_RATE, black_scholes

RV_WINDOW = 20
TRADING_DAYS = 252
MIN_DTE = 14
MAX_DTE = 60
MIN_IV = 0.05
MAX_IV = 2.0
MAX_SPREAD = 0.50
MIN_MID = 0.05
MIN_VOLUME = 1.0
MIN_OPEN_INTEREST = 20.0
MIN_ABS_DELTA = 0.15
MAX_ABS_DELTA = 0.55
MIN_QUOTABLE_FOR_OPEN_BOOK = 5


def realized_vol(close: pd.Series, window: int = RV_WINDOW) -> float:
    """Annualized sample standard deviation of the last `window` daily log returns."""
    log_return = np.log(close.astype(float).where(close.astype(float) > 0)).diff().dropna()
    sample = log_return.iloc[-window:]
    if len(sample) < window:
        raise RuntimeError(f"Need {window} daily returns to estimate realized vol. Got {len(sample)}.")
    return float(sample.std(ddof=1) * np.sqrt(TRADING_DAYS))


def _greeks_for_row(row: pd.Series, spot: float) -> dict[str, float]:
    empty = {"bs_price": np.nan, "delta": np.nan, "gamma": np.nan, "vega": np.nan}
    if not bool(row["quotable"]):
        return empty
    iv = float(row["implied_vol"])
    years = float(row["dte"]) / 365.0
    if not (MIN_IV <= iv <= MAX_IV) or years <= 0:
        return empty
    priced = black_scholes(spot, float(row["strike"]), years, iv, str(row["right"]), RISK_FREE_RATE, DIVIDEND_YIELD)
    return {
        "bs_price": priced["price"],
        "delta": priced["delta"],
        "gamma": priced["gamma"],
        "vega": priced["vega"],
    }


def annotate_side(
    raw: pd.DataFrame,
    right: str,
    expiry: str,
    spot: float,
    asof: pd.Timestamp,
    realized: float,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "contract": raw["contractSymbol"].astype(str),
            "right": right,
            "expiry": pd.Timestamp(expiry).strftime("%Y-%m-%d"),
            "strike": raw["strike"].astype(float),
            "bid": raw["bid"].astype(float),
            "ask": raw["ask"].astype(float),
            "last": raw["lastPrice"].astype(float),
            "volume": raw["volume"].fillna(0).astype(float),
            "open_interest": raw["openInterest"].fillna(0).astype(float),
            "implied_vol": raw["impliedVolatility"].astype(float),
        }
    )
    frame["dte"] = (pd.Timestamp(expiry).normalize() - pd.Timestamp(asof).normalize()).days
    frame["spot"] = float(spot)
    frame["realized_vol"] = float(realized)
    quotable = (frame["bid"] > 0) & (frame["ask"] >= frame["bid"])
    frame["quotable"] = quotable
    frame["vol_gap"] = np.where(quotable, frame["implied_vol"] - float(realized), np.nan)
    frame["mid"] = np.where(quotable, (frame["bid"] + frame["ask"]) / 2.0, np.nan)
    frame["spread_pct"] = np.where(quotable & (frame["mid"] > 0), (frame["ask"] - frame["bid"]) / frame["mid"], np.nan)

    greeks = frame.apply(lambda row: _greeks_for_row(row, spot), axis=1, result_type="expand")
    frame = pd.concat([frame, greeks], axis=1)
    frame["price_residual"] = frame["mid"] - frame["bs_price"]
    return frame


def assign_score(frame: pd.DataFrame) -> pd.DataFrame:
    """Score only a two-sided market inside the pre-set delta, tenor, and liquidity band."""
    out = frame.copy()
    liquid = (
        out["quotable"]
        & out["dte"].between(MIN_DTE, MAX_DTE)
        & out["implied_vol"].between(MIN_IV, MAX_IV)
        & out["spread_pct"].le(MAX_SPREAD)
        & out["mid"].ge(MIN_MID)
        & out["volume"].ge(MIN_VOLUME)
        & out["open_interest"].ge(MIN_OPEN_INTEREST)
        & out["delta"].abs().between(MIN_ABS_DELTA, MAX_ABS_DELTA)
    )
    out["in_band"] = liquid.fillna(False)
    out["score"] = np.where(out["in_band"], -out["vol_gap"] - out["spread_pct"], np.nan)
    return out


def book_is_open(frame: pd.DataFrame) -> bool:
    return int(frame["quotable"].sum()) >= MIN_QUOTABLE_FOR_OPEN_BOOK


def ranked(frame: pd.DataFrame, right: str, limit: int = 8) -> pd.DataFrame:
    if not book_is_open(frame):
        return frame.iloc[0:0].copy()
    subset = frame[(frame["right"] == right) & frame["in_band"]].copy()
    if subset.empty:
        return subset
    return subset.sort_values(["score", "open_interest"], ascending=[False, False]).head(limit)
