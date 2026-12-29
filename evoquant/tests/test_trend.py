import unittest
import numpy as np
from evoquant.strategies.trend import (backtest, breakout, crossover, ema,
                                      evaluate, ewma_vol, performance,
                                      regression_signal, sma, tsmom,
                                      vol_target_weights)
class TrendTest(unittest.TestCase):
    def test_sma(self): np.testing.assert_allclose(sma([1,2,3],2),[np.nan,1.5,2.5],equal_nan=True)
    def test_ema(self): np.testing.assert_allclose(ema([1,3,5],.5),[1,2,3.5])
    def test_breakout(self): np.testing.assert_equal(breakout([2,3,4,3,2],2),[0,0,1,1,0])
    def test_lag(self): np.testing.assert_allclose(evaluate([1,2,4],[1,1,1],0)[0],[1,1,2])
    def test_prefix(self):
        p=[1,3,2,4,5,1]; np.testing.assert_equal(crossover(p,2,3)[:4],crossover(p[:4],2,3))
    def test_cost(self): self.assertAlmostEqual(evaluate([1,1,1],[1,0,0],.01)[0][-1],.99**2)


class TrendPortfolioTest(unittest.TestCase):
    def test_regression_signal_sign(self):
        up = 100 * np.exp(np.cumsum(np.full(120, 0.001)))
        down = 100 * np.exp(np.cumsum(np.full(120, -0.001)))
        self.assertEqual(regression_signal(up, 40)[-1], 1.0)
        self.assertEqual(regression_signal(down, 40)[-1], -1.0)
        self.assertTrue(np.isnan(regression_signal(up, 40)[0]))

    def test_regression_is_causal(self):
        rng = np.random.default_rng(4)
        p = 100 * np.exp(np.cumsum(rng.normal(0, .01, 150)))
        full = regression_signal(p, 30)
        prefix = regression_signal(p[:100], 30)
        np.testing.assert_allclose(full[:100], prefix, equal_nan=True)

    def test_tsmom(self):
        r = np.full(50, 0.01)
        self.assertEqual(tsmom(r, 10)[-1], 1.0)
        self.assertEqual(tsmom(-r, 10)[-1], -1.0)

    def test_ewma_vol_scales_and_positive(self):
        r = np.random.default_rng(5).normal(0, .01, 500)
        v1 = ewma_vol(r, 60)
        v2 = ewma_vol(2 * r, 60)
        self.assertTrue(np.all(v1 > 0))
        np.testing.assert_allclose(v2, 2 * v1)

    def test_vol_target_weights(self):
        s = np.array([1.0, -1.0, np.nan, 1.0])
        v = np.array([0.2, 0.1, 0.2, 0.001])
        w = vol_target_weights(s, v, target=0.10, max_leverage=3.0)
        self.assertAlmostEqual(w[0], 0.5)
        self.assertAlmostEqual(w[1], -1.0)
        self.assertEqual(w[2], 0.0)
        self.assertEqual(w[3], 3.0)

    def test_backtest_alignment_and_cost(self):
        r = np.array([[0.0, 0.01, 0.02, -0.01]])
        w = np.array([[1.0, 1.0, 1.0, 1.0]])
        out = backtest(r, w, cost_rate=0.001)
        np.testing.assert_allclose(out["gross"], [0.01, 0.02, -0.01])
        np.testing.assert_allclose(out["net"],
                                   [0.01 - 0.001, 0.02, -0.01])

    def test_performance_metrics(self):
        r = np.full(252, 0.001)
        stats = performance(r)
        self.assertAlmostEqual(stats["mean"], 0.252, places=12)
        self.assertAlmostEqual(stats["max_drawdown"], 0.0, places=12)
        self.assertAlmostEqual(stats["cagr"], (1.001 ** 252) - 1, places=10)
