import unittest

import numpy as np

from evoquant.pricing.black_scholes import price
from evoquant.pricing.strategies import (breakevens, butterfly_density,
                                         butterfly_violations,
                                         calendar_violations, delta_hedge_pnl,
                                         fit_svi, implied_correlation,
                                         realized_variance, strategy_payoff,
                                         strategy_pnl, strategy_summary,
                                         svi_implied_vol,
                                         svi_total_variance,
                                         vanilla_payoff,
                                         variance_swap_fair_strike)


class PayoffTests(unittest.TestCase):
    def test_terminal_parity_and_bounds(self):
        s = np.array([50.0, 100.0, 150.0])
        c = vanilla_payoff(s, 100.0, "call")
        p = vanilla_payoff(s, 100.0, "put")
        np.testing.assert_allclose(c - p, s - 100.0)
        self.assertTrue(np.all(c >= 0) and np.all(p >= 0))

    def test_bull_spread_summary(self):
        s = np.linspace(50.0, 150.0, 201)
        premium = float(price(100, 100, .2, 1, .0)) - float(price(100, 120, .2, 1, .0))
        legs = [(100.0, "call", 1.0), (120.0, "call", -1.0)]
        summary = strategy_summary(s, legs, premium)
        self.assertAlmostEqual(summary.max_loss, -premium, places=10)
        self.assertAlmostEqual(summary.max_gain, 20.0 - premium, places=10)
        self.assertAlmostEqual(summary.breakevens[0], 100.0 + premium, places=6)

    def test_breakeven_interpolation(self):
        s = np.array([0.0, 1.0, 2.0])
        pnl = np.array([-1.0, -1.0, 1.0])
        self.assertAlmostEqual(breakevens(s, pnl)[0], 1.5, places=12)

    def test_strategy_pnl_sign(self):
        s = np.array([80.0, 120.0])
        legs = [(100.0, "call", -1.0)]
        np.testing.assert_allclose(strategy_pnl(s, legs, -5.0), [5.0, -15.0])
        np.testing.assert_allclose(strategy_payoff(s, legs + [(100.0, "put", 1.0)]),
                                   [20.0, -20.0])


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        self.k = np.linspace(-0.6, 0.6, 13)
        self.params = dict(a=0.02, b=0.15, rho=-0.4, m=-0.05, sigma=0.12)

    def test_svi_round_trip(self):
        iv = svi_implied_vol(self.k, 1.0, **self.params)
        fit = fit_svi(self.k, iv, 1.0)
        self.assertTrue(fit["admissible"])
        self.assertLess(fit["rmse_total_variance"], 1e-6)
        np.testing.assert_allclose(
            svi_implied_vol(self.k, 1.0, fit["a"], fit["b"], fit["rho"],
                            fit["m"], fit["sigma"]), iv, atol=1e-6)

    def test_total_variance_positive(self):
        w = svi_total_variance(self.k, 0.04, 0.1, -0.5, 0.0, 0.2)
        self.assertTrue(np.all(w > 0))

    def test_butterfly_detects_concavity(self):
        strikes = np.arange(70.0, 131.0, 5.0)
        calls = np.array([float(price(100, k, .2, 0.5, 0.0)) for k in strikes])
        good = butterfly_violations(strikes, calls, 0.0, 0.5)
        self.assertEqual(good["count"], 0)
        bad = calls.copy()
        bad[6] -= 2.0
        flagged = butterfly_violations(strikes, bad, 0.0, 0.5)
        self.assertGreater(flagged["count"], 0)
        density = butterfly_density(strikes, calls, 0.0, 0.5)
        self.assertTrue(np.all(density > 0))

    def test_calendar_detects_decay(self):
        strikes = np.array([80.0, 100.0, 120.0])
        mats = np.array([0.25, 0.5, 1.0])
        prices = np.array([[float(price(100, k, .2, t, 0.0)) for k in strikes]
                           for t in mats])
        self.assertEqual(calendar_violations(mats, strikes, prices)["count"], 0)
        prices[2, 1] = prices[1, 1] - 1.0
        self.assertGreater(calendar_violations(mats, strikes, prices)["count"], 0)


class VarianceTests(unittest.TestCase):
    def test_flat_smile_replication(self):
        strikes = np.arange(20.0, 301.0, 1.0)
        sigma, s0, rate, t = 0.2, 100.0, 0.0, 1.0
        calls = np.array([float(price(s0, k, sigma, t, rate)) for k in strikes])
        puts = np.array([float(price(s0, k, sigma, t, rate, 0.0, True))
                         for k in strikes])
        fair = variance_swap_fair_strike(strikes, calls, puts, s0, rate, t)
        self.assertAlmostEqual(fair, sigma ** 2, places=4)

    def test_realized_variance_matches_sigma(self):
        rng = np.random.default_rng(3)
        dt = 1.0 / 252
        r = rng.standard_normal(252) * 0.2 * np.sqrt(dt)
        self.assertAlmostEqual(realized_variance(r, dt), 0.04, delta=0.006)

    def test_implied_correlation(self):
        w = np.array([0.5, 0.5])
        s = np.array([0.2, 0.2])
        self.assertAlmostEqual(implied_correlation(0.2, w, s), 1.0, places=12)
        self.assertAlmostEqual(implied_correlation(0.15, w, s), 0.125, places=12)
        mixed = np.array([0.1, 0.3])
        rho = implied_correlation(0.2, w, mixed)
        self.assertAlmostEqual(rho, 1.0, places=12)
        # Inconsistent inputs are reported, not clipped: this index variance
        # cannot be produced by any correlation with these constituent vols.
        self.assertGreater(implied_correlation(0.5, w, mixed), 1.0)
        with self.assertRaises(ValueError):
            implied_correlation(0.2, np.array([0.6, 0.6]), s)


class HedgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spot, cls.sigma, cls.horizon, steps = 100.0, 0.2, 1.0, 252
        cls.times = np.linspace(0.0, cls.horizon, steps + 1)
        rng = np.random.default_rng(7)
        z = rng.standard_normal((2000, steps))
        grow = np.cumsum((-0.5 * cls.sigma ** 2) * (cls.horizon / steps)
                         + cls.sigma * np.sqrt(cls.horizon / steps) * z, axis=1)
        cls.paths = np.column_stack((np.full(2000, cls.spot),
                                     cls.spot * np.exp(grow)))

    def test_matched_volatility_is_unbiased(self):
        out = delta_hedge_pnl(self.paths, self.times, 100.0, "call", 0.2, -1.0)
        self.assertLess(abs(out["net"].mean()),
                        3.0 * out["net"].std() / np.sqrt(out["net"].size))

    def test_cheap_option_loses_for_writer(self):
        out = delta_hedge_pnl(self.paths, self.times, 100.0, "call", 0.15, -1.0)
        self.assertLess(out["net"].mean(), 0.0)

    def test_costs_reduce_pnl(self):
        free = delta_hedge_pnl(self.paths, self.times, 100.0, "put", 0.2, 1.0)
        costly = delta_hedge_pnl(self.paths, self.times, 100.0, "put", 0.2, 1.0,
                                 cost_rate=0.001)
        self.assertLess(costly["net"].mean(), free["net"].mean())
        self.assertTrue(np.all(costly["cost"] >= 0))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            delta_hedge_pnl(self.paths, self.times, 100.0, "swaption", 0.2, 1.0)
        with self.assertRaises(ValueError):
            delta_hedge_pnl(self.paths, self.times, 100.0, "call", 0.2, 0.0)


if __name__ == "__main__":
    unittest.main()
