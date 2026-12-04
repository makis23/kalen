"""Read-only tools for the Intel chat.

Each function loads a file under outputs/. Nothing here downloads data,
fits a model, or touches the network.
"""

from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _root(root: Path | None) -> Path:
    return ROOT if root is None else root


def _load_json(root: Path, relative: str) -> dict | None:
    path = root / relative
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _pct(value: float | None, places: int = 2) -> float | None:
    if value is None:
        return None
    return round(float(value) * 100.0, places)


def _price(value: float | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 2)


def _parse_day(value: str) -> date:
    return date.fromisoformat(value.strip())


def get_lstm_forecast(arguments: dict | None = None, root: Path | None = None) -> dict:
    """Saved LSTM holdout and the seven-session path. Not a new forecast."""
    del arguments
    report = _load_json(_root(root), "outputs/lstm/intc_metrics.json")
    if report is None:
        return {"error": "LSTM output is missing. Run run_lstm.py first."}
    one = report["one_step"]
    nxt = report["next_day"]
    return {
        "ticker": report["ticker"],
        "history_end": report["history_end"],
        "latest_close": _price(report["latest_close"]),
        "holdout": {
            "start": report["test_start"],
            "end": report["test_end"],
            "directional_accuracy_pct": _pct(one["directional_accuracy"], 1),
            "majority_class_accuracy_pct": _pct(one["majority_class_accuracy"], 1),
            "predicted_return_std_pct": _pct(one["predicted_return_std"], 2),
            "actual_return_std_pct": _pct(one["actual_return_std"], 2),
            "return_correlation": round(float(one["return_correlation"]), 3),
            "skill_vs_unchanged_price": round(float(one["skill_vs_naive_rmse"]), 4),
        },
        "next_session": {
            "predicted_close": _price(nxt["predicted_close"]),
            "predicted_return_pct": _pct(nxt["predicted_return"], 2),
            "signal_strength_0_to_1": round(float(nxt["signal_strength"]), 3),
        },
        "forward_path": [
            {
                "date": row["date"],
                "predicted_close": _price(row["predicted_close"]),
                "predicted_return_pct": _pct(row["predicted_return"], 2),
            }
            for row in report["forward_path"]
        ],
        "note": (
            "Forecasts stay near a small positive return. "
            "They lose to an unchanged price on the holdout. Do not scale them up."
        ),
    }


def get_cnn_pattern(arguments: dict | None = None, root: Path | None = None) -> dict:
    """Saved CNN class and holdout scores. Not a new classification."""
    del arguments
    report = _load_json(_root(root), "outputs/cnn/intc_metrics.json")
    if report is None:
        return {"error": "CNN output is missing. Run run_cnn.py first."}
    latest = report["latest"]
    reversal = report["cnn"]["per_class"]["reversal"]
    return {
        "ticker": report["ticker"],
        "decision_date": latest["decision_date"],
        "predicted_class": latest["predicted_class"],
        "probabilities_pct": {
            name: _pct(value, 1) for name, value in latest["probabilities"].items()
        },
        "channel_pos": round(float(latest["channel_pos"]), 3),
        "holdout": {
            "start": report["test_start"],
            "end": report["test_end"],
            "accuracy_pct": _pct(report["cnn"]["accuracy"], 1),
            "balanced_accuracy_pct": _pct(report["cnn"]["balanced_accuracy"], 1),
            "always_breakout_accuracy_pct": _pct(report["majority"]["accuracy"], 1),
            "reversal_recall_pct": _pct(reversal["recall"], 1),
            "reversal_precision_pct": _pct(reversal["precision"], 1),
        },
        "note": (
            "Class probabilities sit near each other. "
            "Breakout is unsigned: it means the price left the recent channel, not that the path is up. "
            "channel_pos near 0 means the close is at the bottom of that channel."
        ),
    }


def _earnings_table(root: Path) -> list[dict[str, str]]:
    path = root / "outputs/events/intc_earnings.csv"
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def get_earnings_gate(arguments: dict | None = None, root: Path | None = None) -> dict:
    """Earnings stand-down. The surprise is not an input."""
    arguments = arguments or {}
    base = _root(root)
    summary = _load_json(base, "outputs/events/intc_summary.json")
    if summary is None:
        return {"error": "Earnings output is missing. Run run_events.py first."}
    rows = _earnings_table(base)
    announce = {row["session"] for row in rows}
    reaction = {row["reaction_session"] for row in rows}
    payload = {
        "ticker": summary["ticker"],
        "next_earnings_session": summary["next_earnings_session"],
        "reports": summary["earnings_with_a_following_session"],
        "median_abs_earnings_gap_pct": _pct(summary["median_abs_earnings_gap"], 1),
        "median_abs_ordinary_gap_pct": _pct(summary["median_abs_ordinary_gap"], 1),
        "surprise_matches_gap_sign": summary["surprise_matches_gap_sign"],
        "surprise_comparisons": summary["surprise_comparisons"],
        "rule": summary["rule"],
    }
    session_date = arguments.get("session_date")
    if session_date in (None, ""):
        return payload
    try:
        day = _parse_day(str(session_date)).isoformat()
    except ValueError:
        return {"error": "session_date must be YYYY-MM-DD.", **payload}
    if day in announce:
        reason = "announce session"
    elif day in reaction:
        reason = "session after the report"
    elif day == summary["next_earnings_session"]:
        reason = "next scheduled earnings session"
    else:
        reason = ""
    payload["session_date"] = day
    payload["stand_down"] = bool(reason)
    payload["reason"] = reason or "not an earnings session in the saved calendar"
    return payload


def _contract(row: dict | None) -> dict | None:
    if not row:
        return None
    return {
        "contract": row.get("contract"),
        "expiry": row.get("expiry"),
        "strike": row.get("strike"),
        "implied_vol_pct": _pct(row.get("implied_vol"), 1),
        "vol_gap_points": _pct(row.get("vol_gap"), 1),
        "delta": None if row.get("delta") is None else round(float(row["delta"]), 2),
        "spread_percent_of_mid": _pct(row.get("spread_pct"), 1),
        "score": None if row.get("score") is None else round(float(row["score"]), 3),
    }


def get_options_summary(arguments: dict | None = None, root: Path | None = None) -> dict:
    """Saved option-chain rank. Not a new quote."""
    del arguments
    report = _load_json(_root(root), "outputs/options/intc_summary.json")
    if report is None:
        return {"error": "Options output is missing. Run run_options.py while the cash session is open."}
    calls = report.get("top_calls") or []
    puts = report.get("top_puts") or []
    return {
        "ticker": report["ticker"],
        "asof": report["asof"],
        "spot": _price(report["spot"]),
        "realized_vol_pct": _pct(report["realized_vol_20d"], 1),
        "book_status": report["book_status"],
        "contracts": report["n_contracts"],
        "two_sided_quotes": report["n_quotable"],
        "in_band": report["n_in_band"],
        "top_call": _contract(calls[0] if calls else None),
        "top_put": _contract(puts[0] if puts else None),
        "note": (
            "One saved snapshot. Contracts rank under realized vol because the October drop "
            "inflated realized vol. That is not a measured trading edge."
        ),
    }


TOOL_FUNCS = {
    "get_lstm_forecast": get_lstm_forecast,
    "get_cnn_pattern": get_cnn_pattern,
    "get_earnings_gate": get_earnings_gate,
    "get_options_summary": get_options_summary,
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_lstm_forecast",
            "description": (
                "Intel LSTM saved forecast: latest close, next-session call, seven-session path, "
                "and holdout skill versus an unchanged price. Use for price forecasts and LSTM accuracy. "
                "Do not use it to invent a larger move."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_cnn_pattern",
            "description": (
                "Intel CNN saved pattern call: continuation, reversal, or breakout, with probabilities "
                "and holdout accuracy. Use when the user asks about trend, reversal, or breakout. "
                "Breakout is unsigned."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_earnings_gate",
            "description": (
                "Intel earnings stand-down. Use for the next earnings date, the size of earnings gaps, "
                "or whether a named session should ignore the price models. "
                "Pass session_date as YYYY-MM-DD when the user names a day."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "session_date": {
                        "type": "string",
                        "description": "Session to check, YYYY-MM-DD. Omit for the calendar summary.",
                    }
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_options_summary",
            "description": (
                "Saved Intel option rank: spot, realized vol, and the top call and put. "
                "Use for implied vol, the chain, or which contract ranked first. "
                "This is not a live quote and not a backtest."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
]


def run_tool(name: str, arguments: dict | None = None, root: Path | None = None) -> str:
    """Run one tool and return a JSON string for the tool message."""
    func = TOOL_FUNCS.get(name)
    if func is None:
        payload = {"error": f"Unknown tool: {name}"}
    else:
        payload = func(arguments or {}, root=root)
    return json.dumps(payload, allow_nan=False)
