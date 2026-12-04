"""Check the volatility band and whether price data flags large next-day moves.

The large-move rule is fixed before looking at the holdout: the next session is
large when its absolute log return exceeds twice the trailing 20-day volatility
known at today's close. Nothing here refits the LSTM.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from lstm_model.data import FEATURE_COLS, build_feature_frame, download_ohlcv


def cover(actual: pd.Series, center: pd.Series | float, width: pd.Series) -> float:
    return float((actual - center).abs().le(width).mean())


def binary_scores(y_true: np.ndarray, y_hat: np.ndarray) -> dict:
    y_true = np.asarray(y_true).astype(bool)
    y_hat = np.asarray(y_hat).astype(bool)
    tp = int((y_hat & y_true).sum())
    fp = int((y_hat & ~y_true).sum())
    fn = int((~y_hat & y_true).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "predicted_rate": float(y_hat.mean()),
        "hits": tp,
        "support": int(y_true.sum()),
    }


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    best_t, best_f1 = 0.5, -1.0
    for threshold in np.linspace(0.05, 0.95, 19):
        scores_at = binary_scores(y_true, scores >= threshold)
        denom = scores_at["precision"] + scores_at["recall"]
        f1 = 0.0 if denom == 0 else 2 * scores_at["precision"] * scores_at["recall"] / denom
        if f1 > best_f1:
            best_t, best_f1 = float(threshold), f1
    return best_t


def main() -> None:
    preds = pd.read_csv("outputs/lstm/intc_test_predictions.csv", parse_dates=["decision_date"])
    preds = preds.set_index("decision_date")
    prices = download_ohlcv("INTC", start="2018-01-01")
    feat = build_feature_frame(prices).dropna(subset=FEATURE_COLS + ["target_return"])
    feat = feat.join(preds[["predicted_return"]], how="left")

    train = feat.loc[: "2024-02-09"]
    test = feat.loc["2025-02-21": "2026-11-04"].copy()
    hold = test.dropna(subset=["predicted_return"]).copy()

    sigma = hold["rvol_20"]
    actual = hold["target_return"]
    pred = hold["predicted_return"]
    report: dict = {
        "holdout_rows": int(len(hold)),
        "pred_std": float(pred.std()),
        "actual_std": float(actual.std()),
        "sigma_median": float(sigma.median()),
        "sigma_mean": float(sigma.mean()),
        "band_1sig_around_zero": cover(actual, 0.0, sigma),
        "band_2sig_around_zero": cover(actual, 0.0, 2 * sigma),
        "band_1sig_around_lstm": cover(actual, pred, sigma),
        "band_2sig_around_lstm": cover(actual, pred, 2 * sigma),
        "median_1sig_move_dollars": float((hold["close"] * (np.exp(sigma) - 1)).median()),
    }

    for name, frame in (("train", train), ("test", test)):
        y = frame["target_return"]
        sig = frame["rvol_20"]
        report[f"{name}_n"] = int(len(frame))
        report[f"{name}_n_large"] = int((y.abs() > 2 * sig).sum())
        report[f"{name}_n_up"] = int((y > 2 * sig).sum())
        report[f"{name}_n_down"] = int((y < -2 * sig).sum())
        report[f"{name}_large_rate"] = float((y.abs() > 2 * sig).mean())

    large = hold["target_return"].abs() > 2 * hold["rvol_20"]
    report["lstm_mean_pred_on_large"] = float(hold.loc[large, "predicted_return"].mean())
    report["lstm_mean_pred_on_quiet"] = float(hold.loc[~large, "predicted_return"].mean())

    abs_y = test["target_return"].abs()
    sigma_t = test["rvol_20"]
    gauss = sigma_t * np.sqrt(2 / np.pi)
    pipe = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    pipe.fit(train[FEATURE_COLS], train["target_return"].abs())
    hat = pipe.predict(test[FEATURE_COLS])
    report["abs_mae_trailing_vol"] = float((abs_y - sigma_t).abs().mean())
    report["abs_mae_gaussian"] = float((abs_y - gauss).abs().mean())
    report["abs_mae_linear"] = float((abs_y - hat).abs().mean())
    report["abs_mae_train_mean"] = float((abs_y - train["target_return"].abs().mean()).abs().mean())

    classifiers = {}
    for label, y_tr, y_te in (
        ("large", train["target_return"].abs() > 2 * train["rvol_20"], test["target_return"].abs() > 2 * test["rvol_20"]),
        ("large_up", train["target_return"] > 2 * train["rvol_20"], test["target_return"] > 2 * test["rvol_20"]),
        ("large_down", train["target_return"] < -2 * train["rvol_20"], test["target_return"] < -2 * test["rvol_20"]),
    ):
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(class_weight="balanced", max_iter=500)),
        ])
        model.fit(train[FEATURE_COLS], y_tr.astype(int))
        proba_tr = model.predict_proba(train[FEATURE_COLS])[:, 1]
        proba_te = model.predict_proba(test[FEATURE_COLS])[:, 1]
        threshold = best_f1_threshold(y_tr.to_numpy(), proba_tr)
        best_q = 0.8
        best_f1 = -1.0
        for quantile in (0.5, 0.6, 0.7, 0.8, 0.9):
            cut = train["rvol_20"].quantile(quantile)
            scores = binary_scores(y_tr, train["rvol_20"] >= cut)
            denom = scores["precision"] + scores["recall"]
            f1 = 0.0 if denom == 0 else 2 * scores["precision"] * scores["recall"] / denom
            if f1 > best_f1:
                best_q, best_f1 = quantile, f1
        cut = float(train["rvol_20"].quantile(best_q))
        if label == "large":
            flagged = test.loc[proba_te >= 0.5, ["close", "target_return", "rvol_20"]].copy()
            flagged["proba"] = proba_te[proba_te >= 0.5]
            report["large_flags"] = [
                {
                    "date": str(dt.date()),
                    "next_return_pct": round(float(row["target_return"]) * 100, 2),
                    "trailing_vol_pct": round(float(row["rvol_20"]) * 100, 2),
                    "proba": round(float(row["proba"]), 2),
                    "was_large": bool(abs(row["target_return"]) > 2 * row["rvol_20"]),
                }
                for dt, row in flagged.iterrows()
            ]
            report["large_coefficients"] = {
                name: round(float(value), 3)
                for name, value in zip(FEATURE_COLS, model.named_steps["model"].coef_[0])
            }
        classifiers[label] = {
            "test_base_rate": float(y_te.mean()),
            "logit_at_0.5": binary_scores(y_te, proba_te >= 0.5),
            "logit_train_threshold": threshold,
            "logit_at_train_threshold": binary_scores(y_te, proba_te >= threshold),
            "yesterday_was_large": binary_scores(y_te, test["log_return"].abs() > 2 * test["rvol_20"]),
            "vol_quantile": best_q,
            "vol_baseline": binary_scores(y_te, test["rvol_20"] >= cut),
        }
    report["classifiers"] = classifiers

    worst = hold.assign(abs_move=hold["target_return"].abs()).nlargest(8, "abs_move")
    report["worst_days"] = [
        {
            "date": str(dt.date()),
            "close": round(float(row["close"]), 2),
            "next_return_pct": round(float(row["target_return"]) * 100, 2),
            "lstm_pred_pct": round(float(row["predicted_return"]) * 100, 2),
            "trailing_vol_pct": round(float(row["rvol_20"]) * 100, 2),
            "inside_2sig": bool(abs(row["target_return"]) <= 2 * row["rvol_20"]),
        }
        for dt, row in worst.iterrows()
    ]

    path = Path("outputs/lstm/large_move_check.json")
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
