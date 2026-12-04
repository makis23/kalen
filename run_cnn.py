"""Train the pattern CNN for one ticker and write the holdout report.

Example:
    .venv\\Scripts\\python run_cnn.py --ticker INTC
    .venv\\Scripts\\python run_cnn.py --ticker INTC --balance-only
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from cnn_model.data import (
    CLASSES,
    FEATURE_COLS,
    LOOKBACK,
    build_pattern_frame,
    chronological_split,
    class_counts,
    fit_scaler,
    latest_window,
    make_windows,
    majority_class,
    pattern_rule,
)
from lstm_model.data import download_ohlcv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the 1D-CNN pattern model.")
    parser.add_argument("--ticker", default="INTC")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--lookback", type=int, default=LOOKBACK)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs/cnn")
    parser.add_argument(
        "--balance-only",
        action="store_true",
        help="Print training and validation class counts, then stop before the test set.",
    )
    return parser.parse_args()


def _scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def _per_class_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, dict[str, float]]:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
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
        parts.append(f"{name} precision {row['precision'] * 100:.1f}% recall {row['recall'] * 100:.1f}%")
    return "; ".join(parts)


def save_confusion_chart(y_true: np.ndarray, y_pred: np.ndarray, ticker: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046)
    ax.set_xticks(range(3), CLASSES)
    ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{ticker} holdout confusion matrix")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(int(matrix[i, j])), ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def print_counts(title: str, counts: dict[str, int]) -> None:
    total = counts["total"] or 1
    parts = [f"{name} {counts[name]} ({counts[name] / total * 100:.1f}%)" for name in CLASSES]
    print(f"{title}: {', '.join(parts)}  total {counts['total']}")


def main() -> None:
    args = parse_args()
    ticker = args.ticker.upper().strip()
    prices = download_ohlcv(ticker, start=args.start, end=args.end)
    frame = build_pattern_frame(prices)
    windows = make_windows(frame, args.lookback)
    split = chronological_split(windows, test_fraction=args.test_fraction)

    print_counts("Train", class_counts(split.train.y))
    print_counts("Validation", class_counts(split.val.y))
    print(
        f"Dates: train {split.train.dates[0].date()} to {split.train.dates[-1].date()}, "
        f"val {split.val.dates[0].date()} to {split.val.dates[-1].date()}"
    )
    if args.balance_only:
        print("Stopped before the test set.")
        return

    from cnn_model.model import build_cnn, predict_proba, set_seeds, train_cnn

    set_seeds(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scaler = fit_scaler(split.train)
    x_train = scaler.transform_x(split.train.x)
    x_val = scaler.transform_x(split.val.x)
    x_test = scaler.transform_x(split.test.x)

    model = build_cnn(args.lookback, len(FEATURE_COLS))
    history = train_cnn(
        model,
        x_train,
        split.train.y,
        x_val,
        split.val.y,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    best_epoch = int(np.argmin(history.history["val_loss"])) + 1

    proba = predict_proba(model, x_test)
    predicted = np.argmax(proba, axis=1)
    cnn_scores = _scores(split.test.y, predicted)
    cnn_class = _per_class_scores(split.test.y, predicted)

    majority = majority_class(split.train.y)
    majority_pred = np.full(len(split.test.y), majority, dtype=np.int64)
    majority_scores = _scores(split.test.y, majority_pred)

    rule_pred = pattern_rule(split.test.channel_pos, split.test.past_return)
    rule_scores = _scores(split.test.y, rule_pred)
    rule_class = _per_class_scores(split.test.y, rule_pred)

    baseline_balanced = max(majority_scores["balanced_accuracy"], rule_scores["balanced_accuracy"])
    beats_baseline = bool(cnn_scores["balanced_accuracy"] > baseline_balanced)

    window, decision_date, channel_pos, past_return = latest_window(frame, args.lookback)
    live_proba = predict_proba(model, scaler.transform_x(window[np.newaxis, ...]))[0]
    live_class = int(np.argmax(live_proba))
    live_rule = int(pattern_rule(np.array([channel_pos]), np.array([past_return]))[0])

    stem = ticker.lower()
    details = pd.DataFrame(
        {
            "decision_date": split.test.dates,
            "actual": [CLASSES[i] for i in split.test.y],
            "predicted": [CLASSES[i] for i in predicted],
            "rule": [CLASSES[i] for i in rule_pred],
            "prob_continuation": proba[:, 0],
            "prob_reversal": proba[:, 1],
            "prob_breakout": proba[:, 2],
        }
    )
    details.to_csv(out_dir / f"{stem}_test_predictions.csv", index=False)
    save_confusion_chart(split.test.y, predicted, ticker, out_dir / f"{stem}_confusion.png")
    model.save(out_dir / f"{stem}_cnn.keras")
    with (out_dir / f"{stem}_scaler.pkl").open("wb") as handle:
        pickle.dump(
            {"scaler": scaler, "lookback": args.lookback, "feature_cols": FEATURE_COLS, "ticker": ticker},
            handle,
        )

    report = {
        "ticker": ticker,
        "rows": int(len(prices)),
        "history_start": str(prices.index[0].date()),
        "history_end": str(prices.index[-1].date()),
        "lookback": args.lookback,
        "horizon_sessions": 5,
        "features": FEATURE_COLS,
        "classes": list(CLASSES),
        "n_train": int(len(split.train.y)),
        "n_val": int(len(split.val.y)),
        "n_test": int(len(split.test.y)),
        "train_start": str(split.train.dates[0].date()),
        "train_end": str(split.train.dates[-1].date()),
        "val_start": str(split.val.dates[0].date()),
        "val_end": str(split.val.dates[-1].date()),
        "test_start": str(split.test.dates[0].date()),
        "test_end": str(split.test.dates[-1].date()),
        "train_counts": class_counts(split.train.y),
        "val_counts": class_counts(split.val.y),
        "test_counts": class_counts(split.test.y),
        "epochs_requested": args.epochs,
        "best_epoch": best_epoch,
        "epochs_ran": int(len(history.history["loss"])),
        "cnn": {**cnn_scores, "per_class": cnn_class},
        "majority_class": CLASSES[majority],
        "majority": majority_scores,
        "rule": {**rule_scores, "per_class": rule_class},
        "beats_baseline": beats_baseline,
        "latest": {
            "decision_date": str(decision_date.date()),
            "predicted_class": CLASSES[live_class],
            "probabilities": {name: float(live_proba[i]) for i, name in enumerate(CLASSES)},
            "softmax_confidence": float(live_proba[live_class]),
            "rule_class": CLASSES[live_rule],
            "channel_pos": channel_pos,
            "past_return": past_return,
        },
    }
    (out_dir / f"{stem}_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_report(report)


def print_report(report: dict) -> None:
    cnn = report["cnn"]
    rule = report["rule"]
    latest = report["latest"]
    print()
    print("=" * 64)
    print(f"{report['ticker']} CNN pattern holdout")
    print("=" * 64)
    print(f"History: {report['history_start']} to {report['history_end']} ({report['rows']} sessions)")
    print(
        f"Train {report['train_start']} to {report['train_end']} ({report['n_train']}), "
        f"val {report['val_start']} to {report['val_end']} ({report['n_val']}), "
        f"test {report['test_start']} to {report['test_end']} ({report['n_test']})"
    )
    print_counts("Train", report["train_counts"])
    print_counts("Test", report["test_counts"])
    print(f"Best epoch {report['best_epoch']} of {report['epochs_ran']} run (cap {report['epochs_requested']})")
    print()
    print("Balanced accuracy is the headline. Accuracy alone follows the largest class.")
    print(
        f"  CNN     accuracy {cnn['accuracy'] * 100:.1f}%   "
        f"balanced {cnn['balanced_accuracy'] * 100:.1f}%   "
        f"macro F1 {cnn['macro_f1']:.3f}"
    )
    print(
        f"  Rule    accuracy {rule['accuracy'] * 100:.1f}%   "
        f"balanced {rule['balanced_accuracy'] * 100:.1f}%   "
        f"macro F1 {rule['macro_f1']:.3f}"
    )
    print(
        f"  Majority ({report['majority_class']})  "
        f"accuracy {report['majority']['accuracy'] * 100:.1f}%   "
        f"balanced {report['majority']['balanced_accuracy'] * 100:.1f}%"
    )
    print("  CNN by class: " + _format_class_scores(cnn["per_class"]))
    print("  Rule by class: " + _format_class_scores(rule["per_class"]))
    if report["beats_baseline"]:
        print("  On this holdout the CNN beat both baselines on balanced accuracy.")
    else:
        print("  On this holdout the CNN did not beat the better baseline on balanced accuracy.")
    print()
    print("Latest call, from the last complete window")
    print(f"  Decision date: {latest['decision_date']}")
    print(
        f"  CNN: {latest['predicted_class']} "
        f"(softmax {latest['softmax_confidence']:.2f}, not a calibrated probability)"
    )
    probs = latest["probabilities"]
    print(
        "  Probabilities: "
        + ", ".join(f"{name} {probs[name]:.2f}" for name in CLASSES)
    )
    print(f"  Rule: {latest['rule_class']}")
    print("=" * 64)


if __name__ == "__main__":
    main()
