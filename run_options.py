"""Score one live option chain and write the rank, or withhold it when the book is closed.

Example:
    .venv\\Scripts\\python run_options.py --ticker INTC
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yfinance as yf

from lstm_model.data import download_ohlcv
from options_model.pricing import DIVIDEND_YIELD, RISK_FREE_RATE
from options_model.score import (
    MAX_ABS_DELTA,
    MAX_DTE,
    MIN_ABS_DELTA,
    MIN_DTE,
    annotate_side,
    assign_score,
    book_is_open,
    ranked,
    realized_vol,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank a live option chain against realized volatility.")
    parser.add_argument("--ticker", default="INTC")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--output-dir", default="outputs/options")
    parser.add_argument("--top", type=int, default=8)
    return parser.parse_args()


def load_chain(ticker: str, spot: float, asof: pd.Timestamp, realized: float) -> pd.DataFrame:
    ticker_obj = yf.Ticker(ticker)
    expiries = list(ticker_obj.options or [])
    if not expiries:
        raise RuntimeError(f"No listed expiries returned for {ticker}.")
    sides = []
    for expiry in expiries:
        chain = ticker_obj.option_chain(expiry)
        sides.append(annotate_side(chain.calls, "call", expiry, spot, asof, realized))
        sides.append(annotate_side(chain.puts, "put", expiry, spot, asof, realized))
    frame = pd.concat(sides, ignore_index=True)
    return assign_score(frame)


def save_smile_or_last(frame: pd.DataFrame, ticker: str, open_book: bool, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    window = frame[frame["dte"].between(MIN_DTE, MAX_DTE)]
    if window.empty:
        window = frame
    expiry = window.groupby("expiry").size().sort_values(ascending=False).index[0]
    slice_ = window[window["expiry"] == expiry]
    fig, ax = plt.subplots(figsize=(10, 5))
    for right, color in (("call", "#1e8449"), ("put", "#1a1a1a")):
        part = slice_[slice_["right"] == right].sort_values("strike")
        if open_book:
            quoted = part[part["quotable"]]
            ax.plot(quoted["strike"], quoted["implied_vol"] * 100, marker="o", color=color, label=right)
        else:
            ax.plot(part["strike"], part["last"], marker="o", color=color, label=f"{right} last")
    if open_book and not slice_.empty:
        rv = float(slice_["realized_vol"].iloc[0]) * 100
        ax.axhline(rv, color="#7f8c8d", linestyle="--", label=f"realized vol {rv:.1f}%")
        ax.set_ylabel("Implied vol (%)")
        ax.set_title(f"{ticker} {expiry} implied vol")
    else:
        ax.set_ylabel("Last trade")
        ax.set_title(f"{ticker} {expiry} last trade, book closed, not a score")
    ax.set_xlabel("Strike")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _records(frame: pd.DataFrame) -> list[dict]:
    columns = [
        "contract",
        "right",
        "expiry",
        "dte",
        "strike",
        "bid",
        "ask",
        "mid",
        "last",
        "volume",
        "open_interest",
        "implied_vol",
        "realized_vol",
        "vol_gap",
        "spread_pct",
        "delta",
        "score",
    ]
    rows = []
    for row in frame.itertuples(index=False):
        item = {column: getattr(row, column) for column in columns}
        for key, value in item.items():
            if hasattr(value, "item"):
                item[key] = value.item()
        rows.append(item)
    return rows


def print_side(title: str, frame: pd.DataFrame) -> None:
    print(title)
    if frame.empty:
        print("  none")
        return
    for row in frame.itertuples(index=False):
        print(
            f"  {row.contract}  {row.expiry}  K={row.strike:.2f}  "
            f"IV={row.implied_vol * 100:.1f}%  gap={row.vol_gap * 100:+.1f} pts  "
            f"spread={row.spread_pct * 100:.1f}%  delta={row.delta:+.2f}  score={row.score:+.3f}"
        )


def main() -> None:
    args = parse_args()
    ticker = args.ticker.upper().strip()
    prices = download_ohlcv(ticker, start=args.start)
    spot = float(prices["Close"].iloc[-1])
    asof = pd.Timestamp(prices.index[-1])
    realized = realized_vol(prices["Close"])
    chain = load_chain(ticker, spot, asof, realized)
    open_book = book_is_open(chain)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = ticker.lower()
    chain.to_csv(out_dir / f"{stem}_chain.csv", index=False)
    save_smile_or_last(chain, ticker, open_book, out_dir / f"{stem}_chain.png")

    calls = ranked(chain, "call", args.top)
    puts = ranked(chain, "put", args.top)
    top = pd.concat([calls, puts], ignore_index=True)
    top.to_csv(out_dir / f"{stem}_top.csv", index=False)

    summary = {
        "ticker": ticker,
        "asof": str(asof.date()),
        "spot": spot,
        "realized_vol_20d": realized,
        "risk_free_rate": RISK_FREE_RATE,
        "dividend_yield": DIVIDEND_YIELD,
        "dte_band": [MIN_DTE, MAX_DTE],
        "delta_band": [MIN_ABS_DELTA, MAX_ABS_DELTA],
        "book_status": "open" if open_book else "closed",
        "n_contracts": int(len(chain)),
        "n_quotable": int(chain["quotable"].sum()),
        "n_in_band": int(chain["in_band"].sum()) if open_book else 0,
        "expiries": int(chain["expiry"].nunique()),
        "score": "-(implied_vol - realized_vol) - (ask - bid) / mid",
        "top_calls": _records(calls),
        "top_puts": _records(puts),
    }
    (out_dir / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print()
    print("=" * 64)
    print(f"{ticker} option chain")
    print("=" * 64)
    print(f"As of {summary['asof']} close ${spot:.2f}")
    print(f"20-day realized vol: {realized * 100:.1f}%")
    print(f"Contracts {summary['n_contracts']} across {summary['expiries']} expiries")
    print(f"Two-sided quotes: {summary['n_quotable']}")
    if open_book:
        print(f"Inside the {MIN_DTE}-{MAX_DTE} day and {MIN_ABS_DELTA:.2f}-{MAX_ABS_DELTA:.2f} delta band: {summary['n_in_band']}")
        print("Higher score: implied vol closer to or below realized vol, and a tighter spread.")
        print()
        print_side("Top calls", calls)
        print_side("Top puts", puts)
    else:
        print("The book is closed. Bid and ask are not posted, so no contract is scored.")
        print("Implied vol from this feed is not used as a rank while the market is blank.")
        print("Run this again during the US cash session to fill the ranking.")
    print("=" * 64)


if __name__ == "__main__":
    main()
