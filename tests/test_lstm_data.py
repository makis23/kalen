"""Checks that do not train a network: time order, targets, and the scaler."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from lstm_model.data import (
    FEATURE_COLS,
    build_feature_frame,
    chronological_split,
    fit_scalers,
    flatten_columns,
    make_windows,
)


def synthetic_prices(n: int = 500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    shocks = rng.normal(0.0002, 0.01, size=n)
    close = 100 * np.exp(np.cumsum(shocks))
    index = pd.bdate_range("2018-01-01", periods=n)
    return pd.DataFrame(
        {
            "Open": close,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": rng.integers(500_000, 2_000_000, size=n).astype(float),
        },
        index=index,
    )


class LstmDataTests(unittest.TestCase):
    def test_flatten_yfinance_multiindex(self):
        index = pd.bdate_range("2024-01-01", periods=3)
        columns = pd.MultiIndex.from_product(
            [["Close", "High", "Low", "Open", "Volume"], ["INTC"]],
            names=["Price", "Ticker"],
        )
        raw = pd.DataFrame(np.ones((3, 5)), index=index, columns=columns)
        flat = flatten_columns(raw)
        self.assertIn("Close", flat.columns)
        self.assertNotIsInstance(flat.columns, pd.MultiIndex)

    def test_target_is_the_next_log_return(self):
        prices = synthetic_prices()
        frame = build_feature_frame(prices)
        i = 40
        expected = np.log(prices["Close"].iloc[i + 1] / prices["Close"].iloc[i])
        self.assertAlmostEqual(frame["target_return"].iloc[i], expected, places=10)
        self.assertTrue(np.isnan(frame["target_return"].iloc[-1]))

    def test_features_ignore_a_future_close(self):
        prices = synthetic_prices(80)
        original = build_feature_frame(prices)
        bumped = prices.copy()
        bumped.iloc[-1, bumped.columns.get_loc("Close")] = 999.0
        changed = build_feature_frame(bumped)
        for offset in (-3, -2):
            pd.testing.assert_series_equal(
                original.iloc[offset][FEATURE_COLS],
                changed.iloc[offset][FEATURE_COLS],
                check_names=False,
            )

    def test_split_is_strictly_chronological(self):
        windows = make_windows(build_feature_frame(synthetic_prices()), lookback=30)
        split = chronological_split(windows)
        self.assertLess(split.train.dates.max(), split.val.dates.min())
        self.assertLess(split.val.dates.max(), split.test.dates.min())
        self.assertGreaterEqual(len(split.train.y), 50)
        self.assertEqual(
            len(split.train.y) + len(split.val.y) + len(split.test.y),
            len(windows.y),
        )

    def test_scaler_sees_training_rows_only(self):
        windows = make_windows(build_feature_frame(synthetic_prices()), lookback=30)
        split = chronological_split(windows)
        scalers = fit_scalers(split.train)
        expected = len(split.train.y) * split.train.x.shape[1]
        self.assertEqual(int(scalers.x_scaler.n_samples_seen_), expected)
        transformed = scalers.transform_x(split.test.x[:2])
        self.assertEqual(transformed.shape, (2, 30, len(FEATURE_COLS)))


if __name__ == "__main__":
    unittest.main()
