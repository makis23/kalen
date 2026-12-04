"""Other ideas, fixed before the holdout is scored.

Same Intel split as the LSTM: fit only through 2024-02-09, score only
2025-02-21 through 2026-11-04. The validation gap is not used to pick a rule.
Nothing here refits the LSTM, the CNN, or the turning-point model.

The list below is the whole test. A rule is not added after seeing a score.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from lstm_model.data import build_feature_frame, download_ohlcv, flatten_columns

TRAIN_END = "2024-02-09"
TEST_START = "2025-02-21"
TEST_END = "2026-11-04"
RSI_LOW = 30.0
RSI_HIGH = 70.0
VOL_SPIKE = 2.0
NEAR_HIGH = -0.02
DEEP = -0.20
STRETCH = 0.10
IDIO = 0.02
VIX_Q = 0.80
HAR_Q = 0.80
TARGET_DAILY_VOL = 0.02
MAX_WEIGHT = 3.0
EWMA_LAMBDA = 0.94
GAP_SMALL = 0.01
GAP_BIG = 0.03


def download_close(ticker: str, start: str = "2018-01-01") -> pd.Series:
    df = yf.download(ticker, start=start, auto_adjust=True, progress=False, threads=False)
    if df is None or len(df) == 0:
        raise RuntimeError(f"No data for {ticker}.")
    df = flatten_columns(df)
    close = pd.to_numeric(df["Close"], errors="coerce").dropna()
    if getattr(close.index, "tz", None) is not None:
        close.index = close.index.tz_localize(None)
    close = close.sort_index()
    close = close[~close.index.duplicated(keep="last")]
    return close.rename(ticker)


def rsi_14(close: pd.Series) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).rolling(14, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def ewma_var(log_return: pd.Series) -> pd.Series:
    """RiskMetrics variance known at the close. Lambda is fixed at 0.94."""
    r2 = log_return.to_numpy(dtype=float) ** 2
    out = np.full(len(r2), np.nan)
    warm = np.flatnonzero(np.isfinite(r2))
    if len(warm) < 20:
        return pd.Series(out, index=log_return.index)
    start = warm[0]
    var = float(np.nanmean(r2[start : start + 20]))
    for i in range(start + 20, len(r2)):
        if not np.isfinite(r2[i]):
            out[i] = var
            continue
        var = EWMA_LAMBDA * var + (1 - EWMA_LAMBDA) * r2[i]
        out[i] = var
    return pd.Series(out, index=log_return.index)


def build_market_frame(prices: pd.DataFrame) -> pd.DataFrame:
    feat = build_feature_frame(prices)
    close = prices["Close"].astype(float)
    open_ = prices["Open"].astype(float)
    high = prices["High"].astype(float)
    low = prices["Low"].astype(float)
    volume = prices["Volume"].astype(float)
    log_close = np.log(close.where(close > 0))
    feat["gap"] = np.log(open_.where(open_ > 0)) - log_close.shift(1)
    feat["session"] = log_close - np.log(open_.where(open_ > 0))
    feat["range"] = np.log(high.where(high > 0)) - np.log(low.where(low > 0))
    feat["abs_return"] = feat["log_return"].abs()
    feat["abs_5"] = feat["abs_return"].rolling(5, min_periods=5).mean()
    feat["abs_20"] = feat["abs_return"].rolling(20, min_periods=20).mean()
    feat["range_5"] = feat["range"].rolling(5, min_periods=5).mean()
    feat["range_20"] = feat["range"].rolling(20, min_periods=20).mean()
    feat["ret_5"] = feat["log_return"].rolling(5, min_periods=5).sum()
    feat["ret_20"] = feat["log_return"].rolling(20, min_periods=20).sum()
    feat["ret_60"] = feat["log_return"].rolling(60, min_periods=60).sum()
    feat["sma_50"] = close.rolling(50, min_periods=50).mean()
    feat["above_sma50"] = close / feat["sma_50"] - 1.0
    feat["sma_20"] = close.rolling(20, min_periods=20).mean()
    feat["sma_stack"] = feat["sma_20"] / feat["sma_50"] - 1.0
    feat["rsi_14"] = rsi_14(close)
    feat["dist_high_252"] = close / close.rolling(252, min_periods=60).max() - 1.0
    feat["vol_ratio"] = volume / volume.rolling(20, min_periods=20).mean()
    feat["ewma_var"] = ewma_var(feat["log_return"])
    feat["target_abs"] = feat["target_return"].abs()
    feat["target_gap"] = feat["gap"].shift(-1)
    feat["target_session"] = feat["session"].shift(-1)
    feat["target_range"] = feat["range"].shift(-1)
    feat["target_5"] = log_close.shift(-5) - log_close
    feat["realize_weekday"] = pd.Series(feat.index, index=feat.index).shift(-1).dt.day_of_week
    return feat


def attach_markets(feat: pd.DataFrame) -> dict:
    status = {}
    for ticker, col in (("SPY", "spy_ret"), ("SMH", "smh_ret")):
        try:
            other = download_ohlcv(ticker, start="2018-01-01")
            ret = np.log(other["Close"].astype(float)).diff()
            feat[col] = ret.reindex(feat.index)
            status[ticker] = int(feat[col].notna().sum())
        except Exception as exc:
            feat[col] = np.nan
            status[ticker] = str(exc)
    try:
        vix = download_close("^VIX")
        feat["vix"] = vix.reindex(feat.index)
        feat["vix_ret"] = np.log(vix).diff().reindex(feat.index)
        status["VIX"] = int(feat["vix"].notna().sum())
    except Exception as exc:
        feat["vix"] = np.nan
        feat["vix_ret"] = np.nan
        status["VIX"] = str(exc)
    return status


def earnings_dates() -> set[pd.Timestamp]:
    path = Path("outputs/events/intc_earnings.csv")
    if not path.exists():
        return set()
    raw = pd.read_csv(path, parse_dates=["session"])
    return set(pd.Timestamp(v).normalize() for v in raw["session"])


def sign_eval(pred: pd.Series, ret: pd.Series) -> dict:
    pred_v = pred.to_numpy(dtype=float)
    ret_v = ret.to_numpy(dtype=float)
    mask = np.isfinite(pred_v) & np.isfinite(ret_v) & (pred_v != 0) & (ret_v != 0)
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "accuracy": None, "mean_signed_log_return": None}
    hit = np.sign(pred_v[mask]) == np.sign(ret_v[mask])
    signed = np.sign(pred_v[mask]) * ret_v[mask]
    return {
        "n": n,
        "accuracy": float(hit.mean()),
        "mean_signed_log_return": float(signed.mean()),
    }


def two_sided(low_mask: pd.Series, high_mask: pd.Series, ret: pd.Series) -> dict:
    """Predict up on low_mask and down on high_mask. Days in neither are not calls."""
    pred = pd.Series(np.nan, index=ret.index)
    pred = pred.mask(low_mask, 1.0)
    pred = pred.mask(high_mask, -1.0)
    both = low_mask & high_mask
    pred = pred.mask(both, np.nan)
    out = sign_eval(pred, ret)
    out["call_rate"] = float(pred.notna().mean())
    return out


def flag_eval(flag: pd.Series, large: pd.Series) -> dict:
    flag_v = flag.fillna(False).to_numpy(dtype=bool)
    large_v = large.to_numpy(dtype=bool)
    tp = int((flag_v & large_v).sum())
    fp = int((flag_v & ~large_v).sum())
    fn = int((~flag_v & large_v).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "n_flags": int(flag_v.sum()),
        "hits": tp,
        "precision": precision,
        "recall": recall,
        "support": int(large_v.sum()),
    }


def mae(y: np.ndarray, hat: np.ndarray) -> float:
    return float(np.mean(np.abs(y - hat)))


def fit_linear(train: pd.DataFrame, test: pd.DataFrame, cols: list[str], target: str) -> dict:
    both = train[cols + [target]].dropna()
    hold = test[cols + [target]].dropna()
    model = LinearRegression()
    scaler = StandardScaler()
    x_tr = scaler.fit_transform(both[cols])
    model.fit(x_tr, both[target])
    hat_tr = model.predict(x_tr)
    hat_te = model.predict(scaler.transform(hold[cols]))
    y = hold[target].to_numpy(dtype=float)
    return {
        "n_train": int(len(both)),
        "n_test": int(len(hold)),
        "mae": mae(y, hat_te),
        "mean_hat": float(np.mean(hat_te)),
        "mean_actual": float(np.mean(y)),
        "corr": float(np.corrcoef(y, hat_te)[0, 1]) if len(y) > 2 else None,
        "coefficients_are_on_standardized_inputs": True,
        "coefficients": {name: float(coef) for name, coef in zip(cols, model.coef_)},
        "intercept": float(model.intercept_),
        "train_hat": hat_tr,
        "test_index": hold.index,
        "test_hat": hat_te,
        "test_y": y,
    }


def wealth(simple: np.ndarray, weight: np.ndarray) -> dict:
    step = 1.0 + weight * simple
    if np.any(step <= 0):
        return {"ruined": True, "n": int(len(simple))}
    equity = np.cumprod(step)
    peak = np.maximum.accumulate(equity)
    return {
        "ruined": False,
        "n": int(len(simple)),
        "final_wealth": float(equity[-1]),
        "max_drawdown": float((equity / peak - 1.0).min()),
        "daily_std": float(np.std(weight * simple, ddof=1)),
        "mean_weight": float(np.mean(weight)),
    }


def round_tree(value):
    if isinstance(value, dict):
        return {k: round_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [round_tree(v) for v in value]
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return None
        return round(float(value), 6)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def main() -> None:
    prices = download_ohlcv("INTC", start="2018-01-01")
    feat = build_market_frame(prices)
    market_status = attach_markets(feat)
    known = earnings_dates()
    feat["earnings_decision"] = [pd.Timestamp(ts).normalize() in known for ts in feat.index]

    needed = ["target_return", "rvol_20", "ret_20", "ret_60", "rsi_14", "dist_high_252", "abs_20"]
    usable = feat.dropna(subset=needed).copy()
    train = usable.loc[:TRAIN_END]
    test = usable.loc[TEST_START:TEST_END].copy()
    ret = test["target_return"]
    large = ret.abs() > 2 * test["rvol_20"]
    up_rate = float((ret > 0).mean())
    majority = 1.0 if float((train["target_return"] > 0).mean()) >= 0.5 else -1.0

    direction = {
        "always_long": sign_eval(pd.Series(1.0, index=test.index), ret),
        "train_majority": sign_eval(pd.Series(majority, index=test.index), ret),
        "momentum_5": sign_eval(test["ret_5"], ret),
        "momentum_20": sign_eval(test["ret_20"], ret),
        "momentum_60": sign_eval(test["ret_60"], ret),
        "continue_today": sign_eval(test["log_return"], ret),
        "revert_today": sign_eval(-test["log_return"], ret),
        "above_sma20": sign_eval(test["dist_sma_20"], ret),
        "above_sma50": sign_eval(test["above_sma50"], ret),
        "sma20_above_sma50": sign_eval(test["sma_stack"], ret),
        "spy_same_day": sign_eval(test["spy_ret"], ret),
        "smh_same_day": sign_eval(test["smh_ret"], ret),
        "vix_up_means_down": sign_eval(-test["vix_ret"], ret),
    }
    conditional = {
        "rsi_30_70": two_sided(test["rsi_14"] < RSI_LOW, test["rsi_14"] > RSI_HIGH, ret),
        "stretch_10pct": two_sided(test["dist_sma_20"] < -STRETCH, test["dist_sma_20"] > STRETCH, ret),
        "near_high_reversal": two_sided(
            test["dist_high_252"] < DEEP, test["dist_high_252"] > NEAR_HIGH, ret
        ),
        "climax_reversal": two_sided(
            (test["vol_ratio"] > VOL_SPIKE) & (test["log_return"] < -test["rvol_20"]),
            (test["vol_ratio"] > VOL_SPIKE) & (test["log_return"] > test["rvol_20"]),
            ret,
        ),
        "idio_vs_smh": two_sided(
            (test["log_return"] - test["smh_ret"]) < -IDIO,
            (test["log_return"] - test["smh_ret"]) > IDIO,
            ret,
        ),
    }

    # Five-session trend. Overlapping days share labels, so the every-fifth-day cut is the one to read.
    five = test.dropna(subset=["target_5"])
    five_sparse = five.iloc[::5]
    trend_5 = {
        "overlapping_momentum_20": sign_eval(five["ret_20"], five["target_5"]),
        "every_fifth_day_momentum_20": sign_eval(five_sparse["ret_20"], five_sparse["target_5"]),
        "every_fifth_day_always_long": sign_eval(
            pd.Series(1.0, index=five_sparse.index), five_sparse["target_5"]
        ),
    }

    gauss = test["rvol_20"] * np.sqrt(2 / np.pi)
    ewma_hat = np.sqrt(test["ewma_var"]) * np.sqrt(2 / np.pi)
    abs_y = test["target_abs"].to_numpy(dtype=float)
    vol_baselines = {
        "train_mean_abs": mae(abs_y, np.full(len(test), train["target_abs"].mean())),
        "trailing_20_mean_abs": mae(abs_y, test["abs_20"].to_numpy(dtype=float)),
        "gaussian_from_rvol20": mae(abs_y, gauss.to_numpy(dtype=float)),
        "ewma_0.94": mae(abs_y, ewma_hat.to_numpy(dtype=float)),
    }
    har = fit_linear(train, test, ["abs_return", "abs_5", "abs_20"], "target_abs")
    har_mkt = fit_linear(
        train, test, ["abs_return", "abs_5", "abs_20", "vix", "spy_ret", "smh_ret"], "target_abs"
    )
    range_y = test["target_range"].to_numpy(dtype=float)
    range_trail = test["range_20"].to_numpy(dtype=float)
    range_baselines = {
        "train_mean": mae(range_y, np.full(len(test), float(train["target_range"].mean()))),
        "trailing_20": mae(range_y, range_trail),
        "corr_trailing_20": float(np.corrcoef(range_y, range_trail)[0, 1]),
    }
    range_har = fit_linear(train, test, ["range", "range_5", "range_20"], "target_range")
    har_cut = float(np.quantile(har["train_hat"], HAR_Q))
    har_flag = pd.Series(har["test_hat"] >= har_cut, index=har["test_index"])
    har_flag = har_flag.reindex(test.index).fillna(False)
    vix_cut = float(train["vix"].quantile(VIX_Q))
    rvol_cut = float(train["rvol_20"].quantile(VIX_Q))

    flags = {
        "earnings_decision": flag_eval(test["earnings_decision"], large),
        "yesterday_already_large": flag_eval(test["log_return"].abs() > 2 * test["rvol_20"], large),
        "volume_climax": flag_eval(test["vol_ratio"] > VOL_SPIKE, large),
        "rsi_extreme": flag_eval((test["rsi_14"] < RSI_LOW) | (test["rsi_14"] > RSI_HIGH), large),
        "near_252_high": flag_eval(test["dist_high_252"] > NEAR_HIGH, large),
        "deep_drawdown": flag_eval(test["dist_high_252"] < DEEP, large),
        "vix_above_train_80": flag_eval(test["vix"] >= vix_cut, large),
        "rvol_above_train_80": flag_eval(test["rvol_20"] >= rvol_cut, large),
        "har_top_train_quintile": flag_eval(har_flag, large),
    }
    flagged = test.loc[har_flag]
    quiet = test.loc[~har_flag]
    har_split = {
        "train_80th_predicted_abs": har_cut,
        "flagged_n": int(len(flagged)),
        "flagged_mean_abs": float(flagged["target_abs"].mean()) if len(flagged) else None,
        "other_mean_abs": float(quiet["target_abs"].mean()) if len(quiet) else None,
        "flagged_large_rate": float(large.loc[flagged.index].mean()) if len(flagged) else None,
        "other_large_rate": float(large.loc[quiet.index].mean()) if len(quiet) else None,
    }

    med = usable["rvol_20"].rolling(252, min_periods=60).median()
    high = test["rvol_20"] > med.reindex(test.index)
    regimes = {}
    for name, mask in (("high_vol", high), ("low_vol", ~high)):
        part = test.loc[mask]
        regimes[name] = {
            "n": int(len(part)),
            "mean_abs_next": float(part["target_abs"].mean()),
            "large_rate": float((part["target_abs"] > 2 * part["rvol_20"]).mean()),
            "momentum_20": sign_eval(part["ret_20"], part["target_return"]),
            "always_long": sign_eval(pd.Series(1.0, index=part.index), part["target_return"]),
        }

    # Open-time rule: the gap is known at the next open. That is a later decision than the close.
    positions = usable.index.get_indexer(test.index)
    if np.any(positions < 0):
        raise RuntimeError("Test dates were missing from the feature frame.")
    next_pos = positions + 1
    next_pos = next_pos[next_pos < len(usable)]
    outcome = usable.iloc[next_pos]
    gap = outcome["gap"]
    session = outcome["session"]
    open_rule = {
        "n": int(len(outcome)),
        "std_gap": float(gap.std()),
        "std_session": float(session.std()),
        "std_close_to_close": float(outcome["log_return"].std()),
        "corr_gap_session": float(gap.corr(session)),
        "gap_continues_into_session": sign_eval(gap, session),
        "gap_reverses_in_session": sign_eval(-gap, session),
    }
    for label, mask in (
        ("gap_up_over_1pct", gap > GAP_SMALL),
        ("gap_down_over_1pct", gap < -GAP_SMALL),
        ("gap_up_over_3pct", gap > GAP_BIG),
        ("gap_down_over_3pct", gap < -GAP_BIG),
    ):
        part = session.loc[mask]
        open_rule[label] = {
            "n": int(mask.sum()),
            "mean_session": float(part.mean()) if mask.any() else None,
        }
    reaction = set()
    path = Path("outputs/events/intc_earnings.csv")
    if path.exists():
        raw = pd.read_csv(path, parse_dates=["reaction_session"])
        reaction = set(pd.Timestamp(v).normalize() for v in raw["reaction_session"])
    is_reaction = pd.Series([pd.Timestamp(ts).normalize() in reaction for ts in outcome.index], index=outcome.index)
    open_rule["earnings_reaction_continuation"] = sign_eval(gap.loc[is_reaction], session.loc[is_reaction])
    open_rule["ordinary_continuation"] = sign_eval(gap.loc[~is_reaction], session.loc[~is_reaction])

    signed_rules = {
        "always_long": pd.Series(1.0, index=test.index),
        "momentum_5": test["ret_5"],
        "momentum_20": test["ret_20"],
        "momentum_60": test["ret_60"],
        "above_sma20": test["dist_sma_20"],
        "revert_today": -test["log_return"],
        "spy_same_day": test["spy_ret"],
    }
    simple = np.exp(ret.to_numpy(dtype=float)) - 1.0
    sign_wealth = {}
    for name, pred in signed_rules.items():
        side = np.sign(pred.to_numpy(dtype=float))
        side = np.where(np.isfinite(side), side, 0.0)
        sign_wealth[name] = wealth(simple, side)
    weight = np.clip(TARGET_DAILY_VOL / test["rvol_20"].to_numpy(dtype=float), 0, MAX_WEIGHT)
    sizing = {
        "target_daily_vol": TARGET_DAILY_VOL,
        "max_weight": MAX_WEIGHT,
        "always_long": wealth(simple, np.ones(len(simple))),
        "constant_half": wealth(simple, np.full(len(simple), 0.5)),
        "vol_target": wealth(simple, weight),
    }
    crash = test.loc["2026-10-29":"2026-10-29"]
    if len(crash):
        row = crash.iloc[0]
        w = float(np.clip(TARGET_DAILY_VOL / row["rvol_20"], 0, MAX_WEIGHT))
        move = float(np.exp(row["target_return"]) - 1.0)
        sizing["crash_2026_10_29"] = {
            "trailing_vol": float(row["rvol_20"]),
            "weight": w,
            "next_simple_return": move,
            "always_long_pnl": move,
            "vol_target_pnl": w * move,
        }

    weekday = {}
    for name, frame in (("train", train), ("test", test)):
        rows = []
        for day, part in frame.groupby(frame["realize_weekday"]):
            if pd.isna(day):
                continue
            rows.append({
                "weekday": int(day),
                "n": int(len(part)),
                "mean_log_return": float(part["target_return"].mean()),
            })
        weekday[name] = rows

    # Drop arrays before saving.
    har_public = {k: v for k, v in har.items() if k not in {"train_hat", "test_index", "test_hat", "test_y"}}
    har_mkt_public = {k: v for k, v in har_mkt.items() if k not in {"train_hat", "test_index", "test_hat", "test_y"}}
    range_public = {k: v for k, v in range_har.items() if k not in {"train_hat", "test_index", "test_hat", "test_y"}}

    report = {
        "split": {
            "train_end": TRAIN_END,
            "test_start": str(test.index.min().date()),
            "test_end": str(test.index.max().date()),
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "test_up_rate": up_rate,
            "test_mean_log_return": float(ret.mean()),
            "test_large_rate": float(large.mean()),
            "test_n_large": int(large.sum()),
            "train_majority_sign": majority,
        },
        "market_rows": market_status,
        "direction": direction,
        "conditional_calls": conditional,
        "five_day_trend": trend_5,
        "abs_return_mae": vol_baselines,
        "range_mae": range_baselines,
        "har_abs_return": har_public,
        "har_plus_vix_spy_smh": har_mkt_public,
        "range_har": range_public,
        "har_high_vs_low": har_split,
        "large_move_flags": flags,
        "regimes": regimes,
        "open_time": open_rule,
        "sign_rule_wealth": sign_wealth,
        "vol_targeting": sizing,
        "weekday_mean_return": weekday,
        "rules_fixed_in_advance": {
            "rsi": [RSI_LOW, RSI_HIGH],
            "volume_spike": VOL_SPIKE,
            "near_high": NEAR_HIGH,
            "deep_drawdown": DEEP,
            "sma_stretch": STRETCH,
            "idio_vs_smh": IDIO,
            "vix_and_rvol_quantile": VIX_Q,
            "har_quantile": HAR_Q,
            "ewma_lambda": EWMA_LAMBDA,
            "vol_target": TARGET_DAILY_VOL,
            "gap_cuts": [GAP_SMALL, GAP_BIG],
        },
    }
    out = Path("outputs/ideas")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "intc_ideas.json"
    path.write_text(json.dumps(round_tree(report), indent=2), encoding="utf-8")
    print(json.dumps(round_tree(report), indent=2))


if __name__ == "__main__":
    main()
