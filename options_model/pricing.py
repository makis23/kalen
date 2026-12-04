"""Black-Scholes price and greeks. Rate and dividend are fixed inputs, not fitted."""

from __future__ import annotations

import math

RISK_FREE_RATE = 0.04
DIVIDEND_YIELD = 0.0


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def black_scholes(
    spot: float,
    strike: float,
    years: float,
    sigma: float,
    kind: str,
    rate: float = RISK_FREE_RATE,
    dividend: float = DIVIDEND_YIELD,
) -> dict[str, float]:
    """European price and greeks. Vega is the change in price for a 1.00 change in volatility."""
    if kind not in ("call", "put"):
        raise ValueError("kind must be call or put.")
    if spot <= 0 or strike <= 0 or years <= 0 or sigma <= 0:
        return {"price": float("nan"), "delta": float("nan"), "gamma": float("nan"), "vega": float("nan")}

    disc_spot = math.exp(-dividend * years)
    disc_strike = math.exp(-rate * years)
    vol_time = sigma * math.sqrt(years)
    d1 = (math.log(spot / strike) + (rate - dividend + 0.5 * sigma * sigma) * years) / vol_time
    d2 = d1 - vol_time
    density = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    call = disc_spot * spot * norm_cdf(d1) - disc_strike * strike * norm_cdf(d2)
    put = disc_strike * strike * norm_cdf(-d2) - disc_spot * spot * norm_cdf(-d1)
    delta_call = disc_spot * norm_cdf(d1)
    price = call if kind == "call" else put
    delta = delta_call if kind == "call" else disc_spot * (norm_cdf(d1) - 1.0)
    return {
        "price": price,
        "delta": delta,
        "gamma": disc_spot * density / (spot * vol_time),
        "vega": disc_spot * spot * density * math.sqrt(years),
    }
