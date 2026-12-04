"""Train the turning-point model and write one report per timeframe.

Daily and weekly are scored on a later holdout. Monthly is scored only when
there are enough labeled bars. Quarterly is a curvature reading, not a fitted
model: there are not enough quarters to hold out.

Example:
    .venv\\Scripts\\python run_concavity.py --ticker INTC
    .venv\\Scripts\\python run_concavity.py --ticker INTC --balance-only
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from concavity_model.signals import (
    CLASSES,
    FEATURE_COLS,
    MARGIN_MULT,
    TIMEFRAMES,
    TRAIN_MIN,
    TURN_MIN,
    build_concavity_frame,
    calculus_rule,
    chronological_split,
    class_counts,
    latest_feature_row,
    make_windows,
    prices_for_timeframe,
)
from lstm_model.data import download_ohlcv


def _json_ready(value):
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the concavity turning-point model.")
    parser.add_argument("--ticker", default="INTC")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--margin", type=float, default=MARGIN_MULT)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs/concavity")
    parser.add_argument(
        "--balance-only",
        action="store_true",
        help="Print training class counts, then stop before the test set.",
    )
    return parser.parse_args()


def _scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def _per_class(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, dict[str, float]]:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])
    scores = {}
    for idx, name in enumerate(CLASSES):
        support = float(matrix[idx].sum())
        predicted = float(matrix[:, idx].sum())
        hit = float(matrix[idx, idx])
        scores[name] = {
            "precision": hit / predicted if predicted else float("nan"),
            "recall": hit / support if support else float("nan"),
            "support": support,
        }
    return scores


def _format_class_scores(scores: dict[str, dict[str, float]]) -> str:
    parts = []
    for name, row in scores.items():
        precision = row["precision"]
        recall = row["recall"]
        precision_text = "n/a" if not np.isfinite(precision) else f"{precision * 100:.1f}%"
        recall_text = "n/a" if not np.isfinite(recall) else f"{recall * 100:.1f}%"
        parts.append(f"{name} precision {precision_text} recall {recall_text}")
    return "; ".join(parts)


def print_counts(title: str, counts: dict[str, int]) -> None:
    total = counts["total"] or 1
    parts = [f"{name} {counts[name]} ({counts[name] / total * 100:.1f}%)" for name in CLASSES]
    print(f"{title}: {', '.join(parts)}  total {counts['total']}")


def majority_class(y: np.ndarray) -> int:
    values, counts = np.unique(y, return_counts=True)
    return int(values[np.argmax(counts)])


def fit_logistic(x_train: np.ndarray, y_train: np.ndarray, seed: int) -> Pipeline:
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    solver="lbfgs",
                    random_state=seed,
                ),
            ),
        ]
    )
    pipe.fit(x_train, y_train)
    return pipe


def coefficient_table(pipe: Pipeline) -> list[dict]:
    clf = pipe.named_steps["clf"]
    coef = np.asarray(clf.coef_, dtype=float)
    present = {int(label): row for label, row in zip(clf.classes_, coef)}
    rows = []
    mean_abs = np.mean(np.abs(coef), axis=0)
    order = np.argsort(-mean_abs)
    for idx in order:
        by_class = {CLASSES[label]: float(present[label][idx]) for label in present}
        rows.append(
            {
                "feature": FEATURE_COLS[int(idx)],
                "mean_abs_coefficient": float(mean_abs[idx]),
                "coefficient_by_class": by_class,
            }
        )
    return rows


def probability_map(pipe: Pipeline, row: np.ndarray) -> dict[str, float]:
    proba = pipe.predict_proba(row.reshape(1, -1))[0]
    mapped = {name: 0.0 for name in CLASSES}
    for label, value in zip(pipe.named_steps["clf"].classes_, proba):
        mapped[CLASSES[int(label)]] = float(value)
    return mapped


def save_daily_chart(
    test_dates: pd.DatetimeIndex,
    close: np.ndarray,
    actual: np.ndarray,
    predicted: np.ndarray,
    ticker: str,
    horizon: int,
    path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def _mark(ax, mask, color, marker, label):
        if mask.any():
            ax.scatter(test_dates[mask], close[mask], color=color, marker=marker, s=36, label=label, zorder=3)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    panels = (
        (axes[0], actual, f"{ticker} actual turn labels, marked on the decision date"),
        (axes[1], predicted, f"{ticker} model calls, marked on the decision date"),
    )
    for ax, labels, title in panels:
        ax.plot(test_dates, close, color="black", linewidth=1.0, label="Close")
        _mark(ax, labels == 1, "#c0392b", "v", "Local high")
        _mark(ax, labels == 2, "#1e8449", "^", "Local low")
        _mark(ax, labels == 3, "#7f8c8d", "x", "Inflection")
        ax.set_title(title)
        ax.set_ylabel("Price")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left")
    axes[1].set_xlabel(f"A mark means a turn over the next {horizon} sessions, not a mark on the peak itself")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def state_payload(frame: pd.DataFrame, reason: str) -> dict:
    row = latest_feature_row(frame)
    rule = int(calculus_rule(np.array([row["sg_slope"]]), np.array([row["sg_curvature"]]), np.array([row["sg_curv_change"]]))[0])
    return {
        "trained": False,
        "reason": reason,
        "latest": {
            "decision_date": str(pd.Timestamp(row.name).date()),
            "close": float(row["close"]),
            "rule_class": CLASSES[rule],
            "sg_slope": float(row["sg_slope"]),
            "sg_curvature": float(row["sg_curvature"]),
            "channel_pos": float(row["channel_pos"]),
        },
    }


def evaluate_timeframe(daily_prices: pd.DataFrame, timeframe: str, args: argparse.Namespace) -> dict:
    spec = TIMEFRAMES[timeframe]
    prices = prices_for_timeframe(daily_prices, timeframe)
    frame = build_concavity_frame(prices, timeframe, margin_mult=args.margin)
    payload: dict = {
        "timeframe": timeframe,
        "bars": int(len(prices)),
        "horizon_bars": int(spec["horizon"]),
        "smooth_window": int(spec["window"]),
    }
    if len(prices) < int(spec["window"]) + int(spec["horizon"]) + 5:
        payload.update(state_payload(frame, "Not enough bars to form a curvature window and a label."))
        print(f"{timeframe}: {payload['reason']}")
        return payload

    try:
        windows = make_windows(frame)
    except RuntimeError as exc:
        payload.update(state_payload(frame, str(exc)))
        print(f"{timeframe}: {exc}")
        return payload
    split = chronological_split(windows, test_fraction=args.test_fraction)
    print_counts(f"{timeframe} train", class_counts(split.train.y))
    print(
        f"  {timeframe} dates: train {split.train.dates[0].date()} to {split.train.dates[-1].date()} "
        f"({len(split.train.y)} windows)"
    )
    if args.balance_only:
        return payload

    train_counts = class_counts(split.train.y)
    thinnest = min(train_counts[name] for name in CLASSES if name != "no_turn")
    can_train = bool(spec["train"]) and len(split.train.y) >= TRAIN_MIN and thinnest >= TURN_MIN
    if not can_train:
        if not spec["train"]:
            reason = "Quarterly history is too short for a holdout, so this timeframe is a curvature reading."
        elif len(split.train.y) < TRAIN_MIN:
            reason = f"Only {len(split.train.y)} training windows. Need at least {TRAIN_MIN}."
        else:
            reason = (
                f"The thinnest turn class has {thinnest} training windows. "
                f"Need at least {TURN_MIN} of each turn before fitting a holdout model."
            )
        payload.update(state_payload(frame, reason))
        print(f"  {reason}")
        return payload

    pipe = fit_logistic(split.train.x, split.train.y, args.seed)
    # The scaler is inside the pipeline and was fit on the training rows only.
    predicted = pipe.predict(split.test.x).astype(int)
    rule_pred = calculus_rule(split.test.slope, split.test.curvature, split.test.curv_change)
    model_scores = _scores(split.test.y, predicted)
    rule_scores = _scores(split.test.y, rule_pred)
    majority = majority_class(split.train.y)
    majority_scores = _scores(split.test.y, np.full(len(split.test.y), majority, dtype=int))
    model_class = _per_class(split.test.y, predicted)
    rule_class = _per_class(split.test.y, rule_pred)
    baseline_balanced = max(rule_scores["balanced_accuracy"], majority_scores["balanced_accuracy"])
    beats = bool(model_scores["balanced_accuracy"] > baseline_balanced)

    row = latest_feature_row(frame)
    live_features = row.loc[list(FEATURE_COLS)].to_numpy(dtype=float)
    live_proba = probability_map(pipe, live_features)
    live_pred = max(live_proba, key=live_proba.get)
    live_rule = int(
        calculus_rule(np.array([row["sg_slope"]]), np.array([row["sg_curvature"]]), np.array([row["sg_curv_change"]]))[0]
    )
    coefficients = coefficient_table(pipe)

    payload.update(
        {
            "trained": True,
            "n_train": int(len(split.train.y)),
            "n_test": int(len(split.test.y)),
            "train_start": str(split.train.dates[0].date()),
            "train_end": str(split.train.dates[-1].date()),
            "test_start": str(split.test.dates[0].date()),
            "test_end": str(split.test.dates[-1].date()),
            "train_counts": class_counts(split.train.y),
            "test_counts": class_counts(split.test.y),
            "model": {**model_scores, "per_class": model_class},
            "rule": {**rule_scores, "per_class": rule_class},
            "majority_class": CLASSES[majority],
            "majority": majority_scores,
            "beats_baseline": beats,
            "coefficients": coefficients,
            "latest": {
                "decision_date": str(pd.Timestamp(row.name).date()),
                "close": float(row["close"]),
                "predicted_class": live_pred,
                "probabilities": live_proba,
                "rule_class": CLASSES[live_rule],
                "sg_slope": float(row["sg_slope"]),
                "sg_curvature": float(row["sg_curvature"]),
                "channel_pos": float(row["channel_pos"]),
            },
        }
    )
    return payload, pipe, split, predicted


def print_trained(report: dict) -> None:
    model = report["model"]
    rule = report["rule"]
    latest = report["latest"]
    print()
    print(f"{report['timeframe']} holdout  {report['test_start']} to {report['test_end']} ({report['n_test']} windows)")
    print(
        f"  Model   accuracy {model['accuracy'] * 100:.1f}%   "
        f"balanced {model['balanced_accuracy'] * 100:.1f}%   macro F1 {model['macro_f1']:.3f}"
    )
    print(
        f"  Rule    accuracy {rule['accuracy'] * 100:.1f}%   "
        f"balanced {rule['balanced_accuracy'] * 100:.1f}%   macro F1 {rule['macro_f1']:.3f}"
    )
    print(
        f"  Majority ({report['majority_class']})  "
        f"accuracy {report['majority']['accuracy'] * 100:.1f}%   "
        f"balanced {report['majority']['balanced_accuracy'] * 100:.1f}%"
    )
    print("  Model by class: " + _format_class_scores(model["per_class"]))
    print("  Rule by class: " + _format_class_scores(rule["per_class"]))
    if report["beats_baseline"]:
        print("  On this holdout the logistic model beat both baselines on balanced accuracy.")
    else:
        print("  On this holdout the logistic model did not beat the better baseline on balanced accuracy.")
    top = ", ".join(f"{row['feature']} {row['mean_abs_coefficient']:.2f}" for row in report["coefficients"][:4])
    print(f"  Largest mean absolute coefficients: {top}")
    probs = latest["probabilities"]
    print(
        f"  Latest {latest['decision_date']}: model {latest['predicted_class']}, rule {latest['rule_class']}, "
        f"slope {latest['sg_slope'] * 100:+.2f}% per bar, curvature {latest['sg_curvature'] * 100:+.3f}"
    )
    print("  Probabilities: " + ", ".join(f"{name} {probs[name]:.2f}" for name in CLASSES))


def main() -> None:
    args = parse_args()
    ticker = args.ticker.upper().strip()
    daily = download_ohlcv(ticker, start=args.start, end=args.end)
    out_dir = Path(args.output_dir)
    if not args.balance_only:
        out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "ticker": ticker,
        "history_start": str(daily.index[0].date()),
        "history_end": str(daily.index[-1].date()),
        "margin_mult": args.margin,
        "timeframes": {},
    }
    trained_pipes: dict[str, Pipeline] = {}

    for timeframe in TIMEFRAMES:
        result = evaluate_timeframe(daily, timeframe, args)
        if args.balance_only:
            continue
        if isinstance(result, tuple):
            payload, pipe, split, predicted = result
            trained_pipes[timeframe] = pipe
            if timeframe == "daily":
                save_daily_chart(
                    split.test.dates,
                    split.test.close,
                    split.test.y,
                    predicted,
                    ticker,
                    TIMEFRAMES["daily"]["horizon"],
                    out_dir / f"{ticker.lower()}_daily_turns.png",
                )
                details = pd.DataFrame(
                    {
                        "decision_date": split.test.dates,
                        "close": split.test.close,
                        "actual": [CLASSES[i] for i in split.test.y],
                        "predicted": [CLASSES[i] for i in predicted],
                        "rule": [
                            CLASSES[i]
                            for i in calculus_rule(split.test.slope, split.test.curvature, split.test.curv_change)
                        ],
                    }
                )
                details.to_csv(out_dir / f"{ticker.lower()}_daily_test_predictions.csv", index=False)
            print_trained(payload)
        else:
            payload = result
            if not payload.get("trained", False):
                latest = payload.get("latest", {})
                if latest:
                    print(
                        f"  {timeframe} latest {latest['decision_date']}: rule {latest['rule_class']}, "
                        f"slope {latest['sg_slope'] * 100:+.2f}% per bar, curvature {latest['sg_curvature'] * 100:+.3f}"
                    )
        report["timeframes"][timeframe] = payload

    if args.balance_only:
        print("Stopped before the test set.")
        return

    stem = ticker.lower()
    (out_dir / f"{stem}_metrics.json").write_text(
        json.dumps(_json_ready(report), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    with (out_dir / f"{stem}_models.pkl").open("wb") as handle:
        pickle.dump({"models": trained_pipes, "margin_mult": args.margin, "ticker": ticker}, handle)
    print()
    print(f"Wrote {out_dir / f'{stem}_metrics.json'}")


if __name__ == "__main__":
    main()
