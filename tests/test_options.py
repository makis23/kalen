"""Black-Scholes checks and the chain score. No network."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from options_model.pricing import black_scholes
from options_model.score import annotate_side, assign_score, book_is_open, ranked, realized_vol


class OptionsTests(unittest.TestCase):
    def test_atm_call_price_and_put_call_parity(self):
        call = black_scholes(100.0, 100.0, 1.0, 0.20, "call", rate=0.0, dividend=0.0)
        put = black_scholes(100.0, 100.0, 1.0, 0.20, "put", rate=0.0, dividend=0.0)
        self.assertAlmostEqual(call["price"], 7.965567, places=4)
        self.assertAlmostEqual(call["delta"], 0.5398278, places=4)
        self.assertAlmostEqual(call["price"] - put["price"], 0.0, places=8)

    def test_deep_in_the_money_call_delta_is_near_one(self):
        priced = black_scholes(100.0, 50.0, 0.25, 0.25, "call", rate=0.0, dividend=0.0)
        self.assertGreater(priced["delta"], 0.95)
        self.assertLess(priced["price"], 100.0)

    def test_lower_implied_vol_scores_higher_when_the_spread_matches(self):
        raw = pd.DataFrame(
            {
                "contractSymbol": ["C1", "C2"],
                "strike": [100.0, 100.0],
                "bid": [2.0, 2.0],
                "ask": [2.1, 2.1],
                "lastPrice": [2.05, 2.05],
                "volume": [100.0, 100.0],
                "openInterest": [500.0, 500.0],
                "impliedVolatility": [0.20, 0.50],
            }
        )
        frame = assign_score(annotate_side(raw, "call", "2026-12-18", 100.0, pd.Timestamp("2026-11-05"), 0.30))
        cheap = float(frame.loc[frame["contract"] == "C1", "score"].iloc[0])
        rich = float(frame.loc[frame["contract"] == "C2", "score"].iloc[0])
        self.assertGreater(cheap, rich)
        self.assertTrue(bool(frame["in_band"].all()))

    def test_zero_bid_is_not_scored_and_a_blank_book_does_not_rank(self):
        raw = pd.DataFrame(
            {
                "contractSymbol": ["C1"],
                "strike": [50.0],
                "bid": [0.0],
                "ask": [0.0],
                "lastPrice": [1.2],
                "volume": [1000.0],
                "openInterest": [5000.0],
                "impliedVolatility": [0.25],
            }
        )
        frame = assign_score(annotate_side(raw, "call", "2026-12-18", 52.0, pd.Timestamp("2026-11-05"), 0.40))
        self.assertFalse(bool(frame["quotable"].iloc[0]))
        self.assertTrue(np.isnan(frame["score"].iloc[0]))
        self.assertFalse(book_is_open(frame))
        self.assertTrue(ranked(frame, "call").empty)

    def test_realized_vol_uses_only_the_series_it_is_given(self):
        rng = np.random.default_rng(0)
        close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, size=40))))
        prefix = realized_vol(close.iloc[:-1])
        shocked = close.copy()
        shocked.iloc[-1] = shocked.iloc[-1] * 1.5
        self.assertNotAlmostEqual(prefix, realized_vol(shocked), places=4)
        self.assertAlmostEqual(prefix, realized_vol(close.iloc[:-1]), places=10)


if __name__ == "__main__":
    unittest.main()
