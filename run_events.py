"""Stand the price models down on a scheduled earnings date.

The earnings calendar is known before the session. The earnings surprise is not.
This script reports the overnight gap that followed past Intel reports. It does
not predict the sign of the next one.

Example:
    .venv\\Scripts\\python run_events.py --ticker INTC
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from lstm_model.data import download_ohlcv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Earnings calendar gate for one ticker.")
    parser.add_argument("--ticker", default="INTC")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--output-dir", default="outputs/events")
    return parser.parse_args()


def earnings_calendar(ticker: str) -> pd.DataFrame:
    raw = yf.Ticker(ticker).get_earnings_dates(limit=40)
    if raw is None or raw.empty:
        raise RuntimeError(f"No earnings calendar returned for {ticker}.")
    frame = raw.copy()
    frame.index = pd.to_datetime(frame.index)
    frame = frame.sort_index()
    frame["announce_at"] = frame.index
    frame["session"] = frame.index.tz_convert("America/New_York").normalize().tz_localize(None)
    return frame


def next_session_gap(prices: pd.DataFrame, session: pd.Timestamp) -> dict | None:
    """Gap from this session's close to the next session's open. Known only after the open."""
    if session not in prices.index:
        return None
    later = prices.index[prices.index > session]
    if len(later) == 0:
        return None
    nxt = later[0]
    close_t = float(prices.at[session, "Close"])
    open_n = float(prices.at[nxt, "Open"])
    close_n = float(prices.at[nxt, "Close"])
    if close_t <= 0 or open_n <= 0:
        return None
    return {
        "reaction_session": nxt,
        "close": close_t,
        "next_open": open_n,
        "next_close": close_n,
        "overnight_gap": float(np.log(open_n / close_t)),
        "close_to_close": float(np.log(close_n / close_t)),
    }


def ordinary_gaps(prices: pd.DataFrame) -> pd.Series:
    close = prices["Close"].astype(float)
    opened = prices["Open"].astype(float)
    prev = close.shift(1)
    return np.log(opened / prev).dropna()


def main() -> None:
    args = parse_args()
    ticker = args.ticker.upper().strip()
    prices = download_ohlcv(ticker, start=args.start)
    calendar = earnings_calendar(ticker)
    gaps = ordinary_gaps(prices)

    rows = []
    for announce_at, item in calendar.iterrows():
        reaction = next_session_gap(prices, item["session"])
        if reaction is None:
            continue
        surprise = item.get("Surprise(%)")
        rows.append(
            {
                "announce_at": pd.Timestamp(announce_at).isoformat(),
                "session": str(pd.Timestamp(item["session"]).date()),
                "reaction_session": str(pd.Timestamp(reaction["reaction_session"]).date()),
                "eps_estimate": None if pd.isna(item.get("EPS Estimate")) else float(item["EPS Estimate"]),
                "reported_eps": None if pd.isna(item.get("Reported EPS")) else float(item["Reported EPS"]),
                "surprise_pct": None if pd.isna(surprise) else float(surprise),
                "close": reaction["close"],
                "next_open": reaction["next_open"],
                "overnight_gap": reaction["overnight_gap"],
                "close_to_close": reaction["close_to_close"],
            }
        )
    events = pd.DataFrame(rows)
    if events.empty:
        raise RuntimeError(f"No earnings dates matched the price history for {ticker}.")

    reported = events.dropna(subset=["surprise_pct"])
    same_sign = (
        np.sign(reported["surprise_pct"]) == np.sign(reported["overnight_gap"])
    ) & (reported["surprise_pct"] != 0) & (reported["overnight_gap"] != 0)

    upcoming = calendar[calendar["session"] > prices.index.max()]
    next_event = None if upcoming.empty else str(pd.Timestamp(upcoming["session"].iloc[0]).date())

    summary = {
        "ticker": ticker,
        "price_history_end": str(prices.index.max().date()),
        "earnings_with_a_following_session": int(len(events)),
        "median_abs_earnings_gap": float(events["overnight_gap"].abs().median()),
        "median_abs_ordinary_gap": float(gaps.abs().median()),
        "earnings_gap_over_10pct": int((events["overnight_gap"].abs() > 0.10).sum()),
        "earnings_gap_over_5pct": int((events["overnight_gap"].abs() > 0.05).sum()),
        "surprise_matches_gap_sign": int(same_sign.sum()),
        "surprise_comparisons": int(len(reported)),
        "next_earnings_session": next_event,
        "rule": (
            "On a scheduled earnings session the price models stand down. "
            "The calendar is known beforehand. The surprise is not, so it is not a forecast."
        ),
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = ticker.lower()
    events.to_csv(out_dir / f"{stem}_earnings.csv", index=False)
    (out_dir / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n{'=' * 64}")
    print(f"{ticker} earnings gate")
    print(f"{'=' * 64}")
    print(f"Reports matched to a following session: {summary['earnings_with_a_following_session']}")
    print(f"Median absolute overnight gap on those reports: {summary['median_abs_earnings_gap'] * 100:.1f}%")
    print(f"Median absolute overnight gap on an ordinary day: {summary['median_abs_ordinary_gap'] * 100:.1f}%")
    print(f"Reports followed by a gap larger than 10%: {summary['earnings_gap_over_10pct']}")
    print(
        f"Surprise and gap had the same sign on {summary['surprise_matches_gap_sign']} "
        f"of {summary['surprise_comparisons']} reports. The surprise is published with the report."
    )
    print(f"Next earnings session after {summary['price_history_end']}: {summary['next_earnings_session']}")
    print("Price models stand down that day. The calendar does not say which way the gap goes.")
    print(f"{'=' * 64}")


if __name__ == "__main__":
    main()
