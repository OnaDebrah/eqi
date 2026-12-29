import unittest
import numpy as np
from evoquant.strategies.reversion import (ar1_fit, backtest_spread, cusum_detect,
                                           half_life, reversal_scores, rolling_z,
                                           simulate_ou, zscore_positions)


class OutTests(unittest.TestCase):
    def test_ou_moments_and_stationary_sd(self):
        x = simulate_ou(4000, theta=2.0, mu=0.0, sigma=0.4, seed=1)
        self.assertLess(abs(float(np.mean(x))), 0.03)
        self.assertAlmostEqual(float(np.std(x)), 0.4 / np.sqrt(2 * 2.0), delta=0.01)

    def test_ar1_recovers_parameters(self):
        x = simulate_ou(40000, theta=2.0, mu=0.5, sigma=0.4, seed=2)
        fit = ar1_fit(x, 1.0 / 252.0)
        self.assertLess(abs(fit["theta"] - 2.0), 0.15)
        self.assertLess(abs(fit["mu"] - 0.5), 0.05)
        self.assertLess(abs(fit["sigma"] - 0.4), 0.03)
        self.assertAlmostEqual(fit["half_life"], np.log(2.0) / fit["theta"], places=12)

    def test_half_life(self):
        self.assertAlmostEqual(half_life(2.0), np.log(2.0) / 2.0, places=12)
        with self.assertRaises(ValueError):
            half_life(0.0)

    def test_rolling_z_bounds_and_warmup(self):
        x = np.random.default_rng(3).normal(0, 1, 300)
        z = rolling_z(x, 60)
        self.assertTrue(np.all(np.isnan(z[:59])))
        self.assertLess(abs(float(np.max(np.abs(z[59:])))), 4.0)

    def test_positions_state_machine(self):
        z = np.array([0, 0, 2.5, 2.0, 0.2, 0.0, -2.5, -2.0, 0.1, 0.0])
        pos = zscore_positions(z, entry=2.0, exit=0.5, max_hold=10)
        np.testing.assert_allclose(pos, [0, 0, -1, -1, 0, 0, 1, 1, 0, 0])

    def test_max_hold_forces_exit(self):
        z = np.array([3.0] * 10)
        pos = zscore_positions(z, entry=2.0, exit=0.0, max_hold=3)
        self.assertEqual(pos[0], -1)
        self.assertEqual(pos[4], 0)

    def test_backtest_alignment_and_cost(self):
        x = np.array([0.0, 1.0, 1.5, 1.0])
        pos = np.array([0.0, 1.0, 1.0, 0.0])
        out = backtest_spread(x, pos, cost=0.1)
        np.testing.assert_allclose(out["gross"], [0.0, 0.5, -0.5])
        np.testing.assert_allclose(out["net"], [0.0, 0.4, -0.6])

    def test_cusum_detects_shift(self):
        x = np.concatenate([np.random.default_rng(4).normal(0, .05, 500),
                            np.random.default_rng(5).normal(.4, .05, 200)])
        alarm = cusum_detect(x, window=120, threshold=4.0)
        self.assertTrue(np.any(alarm[510:]))
        self.assertLess(float(np.mean(alarm[:400])), 0.02)

    def test_cusum_accumulates_small_deviations(self):
        """A run of moderate moves must alarm although no single move is large."""
        base = np.tile([-1.0, 1.0], 30)
        x = np.concatenate([base, np.full(6, 2.0)])
        z = [(x[t] - x[t - 60:t].mean()) / x[t - 60:t].std(ddof=1) for t in range(60, 66)]
        self.assertLess(max(np.abs(z)), 4.0)
        total, expected = 0.0, None
        for i, v in enumerate(z):
            total = max(0.0, total + v - 0.5)
            if total > 4.0:
                expected = 60 + i
                break
        self.assertIsNotNone(expected)
        alarm = cusum_detect(x, window=60, threshold=4.0, drift=0.5)
        self.assertEqual(int(np.flatnonzero(alarm)[0]), expected)

    def test_reversal_scores(self):
        r = np.array([[0.05, -0.02, 0.0]])
        s = reversal_scores(r, lookback=2)
        self.assertTrue(np.isnan(s[0, 1]))
        # The score uses months 1 and 2 (the most recent included), so the
        # product is 0.98 * 1.0 and the reversal score is +0.02.
        self.assertAlmostEqual(s[0, 2], 0.02, places=10)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            simulate_ou(10, 0.0, 0.0, 0.1)
        with self.assertRaises(ValueError):
            zscore_positions(np.zeros(5), entry=0.5, exit=1.0)
        with self.assertRaises(ValueError):
            backtest_spread(np.zeros(5), np.zeros(4))


if __name__ == "__main__":
    unittest.main()
