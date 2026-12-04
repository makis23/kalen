"""Curvature leakage, turn labels, and the time split. No fitted model."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from concavity_model.signals import (
    INFLECTION,
    LOCAL_HIGH,
    LOCAL_LOW,
    NO_TURN,
    build_concavity_frame,
    calculus_rule,
    chronological_split,
    classify_future,
    edge_derivatives,
    make_windows,
    prices_for_timeframe,
)


def _ohlcv(close: np.ndarray) -> pd.DataFrame:
    close = np.asarray(close, dtype=float)
    index = pd.bdate_range("2018-01-01", periods=len(close))
    return pd.DataFrame(
        {
            "Open": close,
            "High": close + 0.4,
            "Low": close - 0.4,
            "Close": close,
            "Volume": np.full(len(close), 1_000_000.0),
        },
        index=index,
    )


class ConcavityTests(unittest.TestCase):
    def test_edge_derivative_of_a_line_and_a_parabola(self):
        line = 3.0 * np.arange(6)
        slope, curv = edge_derivatives(line, polyorder=2)
        self.assertAlmostEqual(slope, 3.0, places=6)
        self.assertAlmostEqual(curv, 0.0, places=6)

        x = np.arange(6, dtype=float)
        slope, curv = edge_derivatives(x**2, polyorder=2)
        self.assertAlmostEqual(slope, 2.0 * x[-1], places=5)
        self.assertAlmostEqual(curv, 2.0, places=5)

    def test_slope_ignores_a_later_close(self):
        close = 100 + np.linspace(0, 4, 40)
        frame = build_concavity_frame(_ohlcv(close), "daily")
        bumped = close.copy()
        bumped[-1] = 180.0
        changed = build_concavity_frame(_ohlcv(bumped), "daily")
        self.assertAlmostEqual(frame["sg_slope"].iloc[-8], changed["sg_slope"].iloc[-8], places=8)
        self.assertNotAlmostEqual(frame["sg_slope"].iloc[-1], changed["sg_slope"].iloc[-1], places=6)

    def test_label_ignores_the_bar_after_the_horizon(self):
        close = np.full(50, 100.0)
        close[25] = 112.0
        close[30] = 100.0
        frame = build_concavity_frame(_ohlcv(close), "daily", margin_mult=0.5)
        # Decision 20, horizon 10, so the peak at 25 is inside the label and 31 is not.
        self.assertEqual(int(frame["label"].iloc[20]), LOCAL_HIGH)
        later = close.copy()
        later[31] = 70.0
        shifted = build_concavity_frame(_ohlcv(later), "daily", margin_mult=0.5)
        self.assertEqual(int(frame["label"].iloc[20]), int(shifted["label"].iloc[20]))

    def test_classify_high_low_inflection_and_flat(self):
        flat = np.full(10, 100.0)
        self.assertEqual(classify_future(100.0, flat, 0.02), NO_TURN)

        peak = np.array([101, 104, 110, 108, 104, 102, 101, 100.5, 100.2, 100.0])
        self.assertEqual(classify_future(100.0, peak, 0.02), LOCAL_HIGH)

        trough = np.array([99, 96, 90, 92, 96, 98, 99, 99.5, 99.8, 100.0])
        self.assertEqual(classify_future(100.0, trough, 0.02), LOCAL_LOW)

        bend = np.array([101, 102, 103, 103.2, 103, 102, 101, 100.5, 100.2, 100.0])
        self.assertEqual(classify_future(100.0, bend, 0.05), INFLECTION)

    def test_calculus_rule(self):
        pred = calculus_rule(
            np.array([0.01, -0.02, 0.01]),
            np.array([-0.001, 0.002, 0.001]),
            np.array([0.001, 0.001, 0.003]),
        )
        self.assertEqual(int(pred[0]), LOCAL_HIGH)
        self.assertEqual(int(pred[1]), LOCAL_LOW)
        self.assertEqual(int(pred[2]), INFLECTION)

    def test_split_is_chronological_and_weekly_bars_are_fewer(self):
        rng = np.random.default_rng(0)
        close = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.012, size=400)))
        daily = _ohlcv(close)
        windows = make_windows(build_concavity_frame(daily, "daily"))
        split = chronological_split(windows)
        self.assertLess(split.train.dates.max(), split.test.dates.min())
        self.assertGreaterEqual(len(split.train.y), 40)
        weekly = prices_for_timeframe(daily, "weekly")
        self.assertLess(len(weekly), len(daily))
        self.assertTrue({"Open", "High", "Low", "Close", "Volume"} <= set(weekly.columns))


if __name__ == "__main__":
    unittest.main()
