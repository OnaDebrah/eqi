import unittest

import numpy as np

from evoquant.strategies.momentum import (bear_scale, portfolio,
                                          quantile_weights,
                                          residual_scores,
                                          scale_constant_vol, summary,
                                          ts_scores, xs_scores)


class ScoreTests(unittest.TestCase):
    def test_xs_score_is_cumulative_return(self):
        r = np.zeros((2, 8))
        r[0] = 0.01
        r[1] = -0.01
        s = xs_scores(r, lookback=3, skip=1)
        self.assertTrue(np.isnan(s[0, 3]))
        self.assertAlmostEqual(s[0, 4], 1.01 ** 3 - 1, places=12)
        self.assertAlmostEqual(s[1, 4], 0.99 ** 3 - 1, places=12)

    def test_skip_window(self):
        r = np.zeros((1, 6))
        r[0, 5] = 1.0  # the skipped month must not enter the score
        s = xs_scores(r, lookback=2, skip=1)
        self.assertAlmostEqual(s[0, 5], 0.0, places=12)
        # Without the skip the same month would enter and double the score.
        s_noskip = xs_scores(r, lookback=2, skip=0)
        self.assertAlmostEqual(s_noskip[0, 5], 1.0, places=12)

    def test_ts_sign(self):
        r = np.zeros((2, 10))
        r[0] = 0.02
        r[1] = -0.02
        s = ts_scores(r, lookback=6)
        self.assertEqual(s[0, 9], 1.0)
        self.assertEqual(s[1, 9], -1.0)

    def test_quantile_weights_neutral_and_sorted(self):
        rng = np.random.default_rng(1)
        r = rng.normal(0, .04, (10, 20))
        s = xs_scores(r, lookback=6, skip=1)
        w = quantile_weights(s, 5)
        self.assertTrue(np.allclose(np.sum(w, axis=0), 0.0))
        self.assertAlmostEqual(float(np.sum(np.abs(w[:, 10]))), 2.0, places=12)
        col = s[:, 10]
        self.assertGreater(float(np.sum(w[col == col.max(), 10])), 0.0)

    def test_nan_score_gets_zero_weight(self):
        s = np.full((10, 2), np.nan)
        s[:, 1] = np.arange(10)
        w = quantile_weights(s, 5)
        self.assertTrue(np.all(w[:, 0] == 0))
        self.assertAlmostEqual(float(np.sum(w[:, 1])), 0.0, places=12)
        self.assertGreater(w[9, 1], 0.0)
        self.assertLess(w[0, 1], 0.0)
        self.assertEqual(w[4, 1], 0.0)

    def test_residual_of_pure_market_is_zero(self):
        rng = np.random.default_rng(2)
        mkt = rng.normal(0, .04, 60)
        r = np.tile(mkt, (5, 1))
        s = residual_scores(r, mkt, lookback=6, skip=1, window=36)
        finite = s[np.isfinite(s)]
        self.assertLess(np.max(np.abs(finite)), 1e-10)


class PortfolioTests(unittest.TestCase):
    def test_alignment_and_cost(self):
        r = np.array([[0.0, 0.01, 0.02]])
        w = np.array([[1.0, 1.0, 1.0]])
        out = portfolio(w, r, cost_rate=0.001)
        np.testing.assert_allclose(out["gross"], [0.01, 0.02])
        np.testing.assert_allclose(out["net"], [0.009, 0.02])

    def test_vol_scaling_reduces_high_vol(self):
        rng = np.random.default_rng(3)
        r = rng.normal(0, .05, (6, 40))
        w = np.ones((6, 40)) / 6
        scaled = scale_constant_vol(w, r, target=0.05, lookback=6)
        base = portfolio(w, r)["gross"]
        adj = portfolio(scaled, r)["gross"]
        self.assertLessEqual(float(np.std(adj)), float(np.std(base)) + 1e-12)

    def test_bear_scaling(self):
        w = np.ones((2, 40))
        mkt = np.full(40, -0.01)
        out = bear_scale(w, mkt, lookback=12, factor=0.5)
        self.assertTrue(np.allclose(out[:, :12], 1.0))
        self.assertTrue(np.allclose(out[:, 12:], 0.5))

    def test_summary(self):
        r = np.full(24, 0.01)
        st = summary(r)
        self.assertAlmostEqual(st["mean"], 0.12, places=12)
        self.assertAlmostEqual(st["max_drawdown"], 0.0, places=12)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            xs_scores(np.zeros((2, 3)), lookback=0)
        with self.assertRaises(ValueError):
            quantile_weights(np.zeros((5, 3)), n_quantiles=1)
        with self.assertRaises(ValueError):
            portfolio(np.zeros((2, 3)), np.zeros((3, 3)))


if __name__ == "__main__":
    unittest.main()
