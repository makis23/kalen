"""Train the debugged LSTM for one ticker and write the holdout report.

Example:
    .venv\\Scripts\\python run_lstm.py --ticker INTC
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from lstm_model.data import (
    FEATURE_COLS,
    build_feature_frame,
    chronological_split,
    download_ohlcv,
    fit_scalers,
    make_windows,
)
from lstm_model.forecast import (
    backtest_recursive,
    directional_accuracy,
    horizon_mae,
    one_step_frame,
    recursive_forecast,
    regression_metrics,
    save_charts,
    signal_strength,
)
from lstm_model.model import build_lstm, predict_returns, set_seeds, train_lstm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the debugged ticker LSTM.")
    parser.add_argument("--ticker", default="INTC", help="Equity or ETF ticker, for example INTC, AAPL, SPY.")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default=None, help="Exclusive end date. Default is today.")
    parser.add_argument("--lookback", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--forecast-days", type=int, default=7)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs/lstm")
    return parser.parse_args()


def subsample_origins(dates: pd.DatetimeIndex, limit: int = 30) -> pd.DatetimeIndex:
    if len(dates) <= limit:
        return dates
    positions = np.linspace(0, len(dates) - 1, limit).astype(int)
    return pd.DatetimeIndex(dates[positions]).unique().sort_values()


def main() -> None:
    args = parse_args()
    set_seeds(args.seed)
    ticker = args.ticker.upper().strip()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prices = download_ohlcv(ticker, start=args.start, end=args.end)
    frame = build_feature_frame(prices)
    windows = make_windows(frame, args.lookback)
    split = chronological_split(windows, test_fraction=args.test_fraction)
    scalers = fit_scalers(split.train)

    x_train = scalers.transform_x(split.train.x)
    y_train = scalers.transform_y(split.train.y)
    x_val = scalers.transform_x(split.val.x)
    y_val = scalers.transform_y(split.val.y)
    x_test = scalers.transform_x(split.test.x)

    model = build_lstm(args.lookback, len(FEATURE_COLS))
    history = train_lstm(
        model,
        x_train,
        y_train,
        x_val,
        y_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    best_epoch = int(np.argmin(history.history["val_loss"])) + 1

    predicted_return = predict_returns(model, x_test, scalers)
    test_frame = one_step_frame(
        split.test.dates,
        split.test.close_t,
        split.test.y,
        predicted_return,
        split.test.target_close,
    )
    model_price = regression_metrics(test_frame["actual_close"], test_frame["predicted_close"])
    naive_price = regression_metrics(test_frame["actual_close"], test_frame["naive_close"])
    direction = directional_accuracy(test_frame["actual_return"], test_frame["predicted_return"])
    skill = 1.0 - model_price["rmse"] / naive_price["rmse"] if naive_price["rmse"] else float("nan")
    pred_up_fraction = float(np.mean(predicted_return > 0))
    return_corr = float(np.corrcoef(split.test.y, predicted_return)[0, 1])
    beats_naive = bool(skill > 0 and direction["directional_accuracy"] > direction["majority_class_accuracy"])

    origins = subsample_origins(split.test.dates, limit=30)
    # The last origins do not have a full forward path inside the sample.
    last_usable = prices.index[-(args.forecast_days + 1)]
    origins = origins[origins <= last_usable]
    recursive_bt = backtest_recursive(
        prices,
        model,
        scalers,
        args.lookback,
        args.forecast_days,
        origins,
    )
    by_horizon = horizon_mae(recursive_bt)

    forward = recursive_forecast(prices, model, scalers, args.lookback, args.forecast_days)
    latest_features = build_feature_frame(prices)
    recent_vol = float(latest_features["rvol_20"].dropna().iloc[-1])
    next_return = float(forward["predicted_return"].iloc[0])
    next_close = float(forward["predicted_close"].iloc[0])
    last_close = float(prices["Close"].iloc[-1])
    direction_label = "bullish" if next_return > 0 else "bearish"

    stem = ticker.lower()
    test_frame.to_csv(out_dir / f"{stem}_test_predictions.csv", index=False)
    forward.to_csv(out_dir / f"{stem}_forecast.csv", index=False)
    recursive_bt.to_csv(out_dir / f"{stem}_recursive_backtest.csv", index=False)
    save_charts(test_frame, prices, forward, ticker, out_dir / f"{stem}_forecast.png")
    model.save(out_dir / f"{stem}_lstm.keras")
    with (out_dir / f"{stem}_scalers.pkl").open("wb") as handle:
        pickle.dump(
            {
                "scalers": scalers,
                "lookback": args.lookback,
                "feature_cols": FEATURE_COLS,
                "ticker": ticker,
            },
            handle,
        )

    report = {
        "ticker": ticker,
        "rows": int(len(prices)),
        "history_start": str(prices.index[0].date()),
        "history_end": str(prices.index[-1].date()),
        "lookback": args.lookback,
        "features": FEATURE_COLS,
        "target": "next_trading_day_log_return",
        "n_train": int(len(split.train.y)),
        "n_val": int(len(split.val.y)),
        "n_test": int(len(split.test.y)),
        "train_start": str(split.train.dates[0].date()),
        "train_end": str(split.train.dates[-1].date()),
        "val_start": str(split.val.dates[0].date()),
        "val_end": str(split.val.dates[-1].date()),
        "test_start": str(split.test.dates[0].date()),
        "test_end": str(split.test.dates[-1].date()),
        "epochs_requested": args.epochs,
        "best_epoch": best_epoch,
        "epochs_ran": int(len(history.history["loss"])),
        "one_step": {
            **{f"model_{k}": v for k, v in model_price.items()},
            **{f"naive_{k}": v for k, v in naive_price.items()},
            "skill_vs_naive_rmse": skill,
            **direction,
            "prediction_up_fraction": pred_up_fraction,
            "predicted_return_mean": float(np.mean(predicted_return)),
            "predicted_return_std": float(np.std(predicted_return)),
            "actual_return_std": float(np.std(split.test.y)),
            "return_correlation": return_corr,
            "beats_naive": beats_naive,
        },
        "recursive_mae_by_horizon": {str(k): v for k, v in by_horizon.items()},
        "recursive_origins": int(recursive_bt["origin"].nunique()),
        "latest_close": last_close,
        "next_day": {
            "predicted_return": next_return,
            "predicted_close": next_close,
            "direction": direction_label,
            "signal_strength": signal_strength(next_return, recent_vol),
            "recent_daily_volatility": recent_vol,
        },
        "forward_path": [
            {
                "date": str(pd.Timestamp(row.date).date()),
                "predicted_close": float(row.predicted_close),
                "predicted_return": float(row.predicted_return),
            }
            for row in forward.itertuples(index=False)
        ],
    }
    (out_dir / f"{stem}_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_report(report)


def print_report(report: dict) -> None:
    step = report["one_step"]
    nxt = report["next_day"]
    print()
    print("=" * 64)
    print(f"{report['ticker']} LSTM holdout")
    print("=" * 64)
    print(f"History: {report['history_start']} to {report['history_end']} ({report['rows']} sessions)")
    print(
        f"Train {report['train_start']} to {report['train_end']} ({report['n_train']}), "
        f"val {report['val_start']} to {report['val_end']} ({report['n_val']}), "
        f"test {report['test_start']} to {report['test_end']} ({report['n_test']})"
    )
    print(f"Best epoch {report['best_epoch']} of {report['epochs_ran']} run (cap {report['epochs_requested']})")
    print()
    print("One-step price error on the holdout")
    print(f"  LSTM  MAE {step['model_mae']:.4f}   RMSE {step['model_rmse']:.4f}   MAPE {step['model_mape']:.2f}%")
    print(f"  Naive MAE {step['naive_mae']:.4f}   RMSE {step['naive_rmse']:.4f}   MAPE {step['naive_mape']:.2f}%")
    print(f"  Skill vs naive RMSE: {step['skill_vs_naive_rmse']:+.3f}  (positive means the LSTM is closer)")
    print(
        f"  Predicted returns sit near {step['predicted_return_mean'] * 100:+.2f}% "
        f"(std {step['predicted_return_std'] * 100:.2f}%), "
        f"while actual daily moves have std {step['actual_return_std'] * 100:.2f}%."
    )
    print(f"  Share of holdout days called up: {step['prediction_up_fraction'] * 100:.1f}%")
    print(f"  Correlation of predicted and actual returns: {step['return_correlation']:+.3f}")
    print()
    print("Direction of the next close")
    print(f"  LSTM accuracy: {step['directional_accuracy'] * 100:.1f}%")
    print(f"  Always guessing the majority side: {step['majority_class_accuracy'] * 100:.1f}%")
    print(f"  Up-day rate in the holdout: {step['up_day_rate'] * 100:.1f}%")
    if step["beats_naive"]:
        print("  On this holdout the LSTM beat both the no-change forecast and the majority-direction baseline.")
    else:
        print("  On this holdout the LSTM does not beat the no-change forecast.")
        print("  A MAPE near the naive MAPE is what you get from repeating today's close.")
    print()
    print(f"Recursive path MAE by day ahead ({report['recursive_origins']} origins)")
    for day, mae in report["recursive_mae_by_horizon"].items():
        print(f"  day {day}: {mae:.4f}")
    print()
    print("Latest call, from the last close only")
    print(f"  Last close: ${report['latest_close']:.2f}")
    print(f"  Next close: ${nxt['predicted_close']:.2f} ({nxt['predicted_return'] * 100:+.2f}%)")
    print(f"  Direction: {nxt['direction']}")
    print(f"  Signal strength: {nxt['signal_strength']:.2f} of 1.00 (not a probability)")
    print("  Forward path:")
    for point in report["forward_path"]:
        print(f"    {point['date']}  ${point['predicted_close']:.2f}")
    print("=" * 64)


if __name__ == "__main__":
    main()
