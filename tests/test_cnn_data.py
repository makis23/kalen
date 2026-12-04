"""Label, leakage, and split checks for the pattern CNN. No network."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from cnn_model.data import (
    BREAKOUT,
    CONTINUATION,
    FEATURE_COLS,
    REVERSAL,
    build_pattern_frame,
    chronological_split,
    fit_scaler,
    make_windows,
    pattern_rule,
)


def _prices_from_close(close: np.ndarray, high: np.ndarray | None = None, low: np.ndarray | None = None) -> pd.DataFrame:
    close = np.asarray(close, dtype=float)
    high = close + 0.5 if high is None else np.asarray(high, dtype=float)
    low = close - 0.5 if low is None else np.asarray(low, dtype=float)
    index = pd.bdate_range("2018-01-01", periods=len(close))
    return pd.DataFrame(
        {
            "Open": close,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": np.full(len(close), 1_000_000.0),
        },
        index=index,
    )


class CnnDataTests(unittest.TestCase):
    def test_last_horizon_rows_are_unlabeled(self):
        close = 100 + np.linspace(0, 5, 80)
        frame = build_pattern_frame(_prices_from_close(close))
        self.assertTrue((frame["label"].iloc[-5:] == -1).all())

    def test_label_uses_the_horizon_close_and_not_the_day_after(self):
        close = np.full(80, 100.0)
        close[45] = 110.0
        frame = build_pattern_frame(_prices_from_close(close))
        self.assertEqual(int(frame["label"].iloc[40]), BREAKOUT)

        later = close.copy()
        later[-1] = 50.0
        shifted = build_pattern_frame(_prices_from_close(later))
        self.assertEqual(int(frame["label"].iloc[40]), int(shifted["label"].iloc[40]))
        pd.testing.assert_series_equal(
            frame.iloc[40][FEATURE_COLS],
            shifted.iloc[40][FEATURE_COLS],
            check_names=False,
        )

    def test_features_ignore_a_future_close(self):
        rng = np.random.default_rng(1)
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, size=100)))
        original = build_pattern_frame(_prices_from_close(close))
        bumped = close.copy()
        bumped[-1] = bumped[-1] * 1.5
        changed = build_pattern_frame(_prices_from_close(bumped))
        pd.testing.assert_series_equal(
            original.iloc[-8][FEATURE_COLS],
            changed.iloc[-8][FEATURE_COLS],
            check_names=False,
        )

    def test_continuation_and_reversal_inside_a_wide_channel(self):
        close = np.full(70, 100.0)
        high = close + 0.4
        low = close - 0.4
        # A modest rise into the decision date, with an older high that keeps the channel wide.
        close[30:41] = np.linspace(100, 106, 11)
        high[30:41] = close[30:41] + 0.4
        low[30:41] = close[30:41] - 0.4
        high[25] = 120.0
        low[25] = 99.0
        # Decision index 40. Horizon close is index 45.
        close[45] = 108.0  # up, still under the prior high of 120
        high[45] = 108.4
        low[45] = 107.6
        up = build_pattern_frame(_prices_from_close(close, high, low))
        self.assertEqual(int(up["label"].iloc[40]), CONTINUATION)

        close[45] = 100.0
        high[45] = 100.4
        low[45] = 99.6
        down = build_pattern_frame(_prices_from_close(close, high, low))
        self.assertEqual(int(down["label"].iloc[40]), REVERSAL)

    def test_split_and_scaler_stay_on_the_training_block(self):
        rng = np.random.default_rng(2)
        close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, size=500)))
        windows = make_windows(build_pattern_frame(_prices_from_close(close)), lookback=20)
        split = chronological_split(windows)
        self.assertLess(split.train.dates.max(), split.val.dates.min())
        self.assertLess(split.val.dates.max(), split.test.dates.min())
        scaler = fit_scaler(split.train)
        expected = len(split.train.y) * split.train.x.shape[1]
        self.assertEqual(int(scaler.x_scaler.n_samples_seen_), expected)

    def test_rule_calls_a_channel_edge_a_breakout(self):
        pred = pattern_rule(np.array([0.95, 0.5, 0.1]), np.array([0.02, -0.03, 0.04]))
        self.assertEqual(int(pred[0]), BREAKOUT)
        self.assertEqual(int(pred[1]), REVERSAL)
        self.assertEqual(int(pred[2]), BREAKOUT)


if __name__ == "__main__":
    unittest.main()
