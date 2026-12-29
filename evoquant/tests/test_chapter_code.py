"""Methods added for the printed code of Chapters 10, 12, 14, 15 and 16."""
import csv
import itertools
import math
import unittest
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from evoquant.capm import rolling_betas
from evoquant.capm_tests import mean_and_error, two_pass
from evoquant.factor_pricing import arbitrage_trade, factor_prices, risk_contributions
from evoquant.factors import factor_risk
from evoquant.kelly_execution import estimation_scale, losing_run_cap, rebalance
from evoquant.optimization_scenarios import best_holdings, entropy_tilt, tail_loss_weights
from evoquant.stochastic import monte_carlo as mc

EXPERIMENTS = Path(__file__).resolve().parents[2] / "research/experiments"


class MonteCarloTests(unittest.TestCase):
    def test_allocation_matches_chapter_proportions(self):
        n = mc.level_sizes([1, 1/4, 1/16], [1, 2, 4], .001)
        np.testing.assert_allclose(n/n[0], [1, 1/np.sqrt(8), 1/8], rtol=1e-4)
        self.assertLessEqual((np.array([1, 1/4, 1/16])/n).sum(), .001**2/2)

    def test_multilevel_covers_euler_expectation(self):
        # Two steps: the Euler expectation is a two-dimensional normal integral.
        z = np.linspace(-9, 9, 3001); q = np.exp(-z*z/2)
        q = q/q.sum(); step = 1+.03/2+.2*np.sqrt(.5)*z
        exact = np.exp(-.03)*q @ np.maximum(100*np.outer(step, step)-100, 0) @ q
        scores = []
        for seed in range(40):
            value, error, _ = mc.multilevel_call(100, 100, .03, .2, 1, .2,
                                                 np.random.default_rng(seed), levels=1)
            scores.append((value-exact)/error)
        self.assertLess(abs(np.mean(scores)), 3/np.sqrt(40))
        self.assertTrue(.7 < np.std(scores, ddof=1) < 1.35)

    def test_coupling_shrinks_corrections(self):
        rng = np.random.default_rng(3)
        v = [mc.coupled_call(j, 20000, 100, 100, .03, .2, 1, rng).var() for j in range(5)]
        self.assertTrue(all(a > b for a, b in zip(v, v[1:])))

    def test_shifted_tail(self):
        value, error = mc.shifted_tail(3, 3, np.random.default_rng(1).standard_normal(200000))
        self.assertLess(abs(value-ndtr(-3)), 4*error)
        exact = np.sqrt((np.exp(9)*ndtr(-6)-ndtr(-3)**2)/200000)
        self.assertAlmostEqual(error/exact, 1, delta=.02)

    def test_control_variate(self):
        c = np.arange(10.)
        value, error = mc.control_variate(3+2*c, c, 4, 2)
        self.assertAlmostEqual(value, 11); self.assertAlmostEqual(error, 0)


class ScenarioTests(unittest.TestCase):
    def test_tail_average(self):
        weights, loss = tail_loss_weights(-np.arange(10.)[:, None], .8)
        np.testing.assert_allclose(weights, [1]); self.assertAlmostEqual(loss, 8.5)

    def test_tail_weights_against_grid(self):
        r = np.random.default_rng(5).normal(.01, [.05, .08], (40, 2))
        weights, loss = tail_loss_weights(r, .9)
        grid = [np.sort(-(r @ [x, 1-x]))[-4:].mean() for x in np.linspace(0, 1, 5001)]
        self.assertAlmostEqual(loss, min(grid), places=5)
        self.assertAlmostEqual(np.sort(-(r @ weights))[-4:].mean(), loss)

    def test_entropy(self):
        w = entropy_tilt([.02, 0], [.5, .5], .02)
        np.testing.assert_allclose(w, [math.e/(1+math.e), 1/(1+math.e)])
        np.testing.assert_allclose(entropy_tilt([1e6, 0], [.5, .5], .02), [1, 0])

    def test_holdings(self):
        w, value = best_holdings([4, 3, 2, 1], [.4, .45, .75, .7], 2)
        np.testing.assert_allclose(w, [.4, 0, .6, 0]); self.assertAlmostEqual(value, 2.8)
        self.assertAlmostEqual(best_holdings([4, 3, 2, 1], [.4, .45, .75, .7], 4)[1], 3.25)
        with self.assertRaises(ValueError):
            best_holdings([1, 1], [.3, .3], 2)


class SizingTests(unittest.TestCase):
    def test_self_financing(self):
        for w, r, v, c in itertools.product([0, .2, .7], [-1, -.3, 1], [0, .2, .9], [0, .001, .05]):
            wealth, trade = rebalance(w, r, v, c)
            self.assertAlmostEqual(wealth, 1-c*abs(trade), places=14)
        self.assertAlmostEqual(rebalance(.2, 1, .2, .001)[0], .999867, places=6)

    def test_caps(self):
        self.assertAlmostEqual(losing_run_cap(.25, 3), .09144, places=5)
        self.assertAlmostEqual(estimation_scale(.02, .0004), .5)


class PricingTests(unittest.TestCase):
    def test_two_pass_uses_only_the_past(self):
        rng = np.random.default_rng(2); x = rng.normal(.5, 4, 80)
        y = np.outer(x, [.5, 1, 1.5, .8])+rng.normal(size=(80, 4))
        pricing, losses = two_pass(x, y, 60)
        self.assertEqual(pricing.shape, (20, 3))
        beta = rolling_betas(x, y, 60)[0]
        slope, level = np.polyfit(beta, y[60], 1)
        np.testing.assert_allclose(pricing[0], [level, slope, slope-x[60]])
        changed = y.copy(); changed[61:] = 99
        np.testing.assert_allclose(two_pass(x, changed, 60)[1][0], losses[0], rtol=1e-12)

    def test_exact_model(self):
        x = np.array([1., -2, 3, 0, 2, -1]); y = np.outer(x, [.5, 1, 1.5])
        np.testing.assert_allclose(two_pass(x, y, 3)[0][:, [0, 2]], 0, atol=1e-12)

    def test_error_matches_direct_formula(self):
        rows = np.convolve(np.random.default_rng(15).normal(.2, 3, 400), [1, .6, .3], "valid")
        d = np.array(rows)-np.mean(rows); n = len(d)
        cov = [d[k:] @ d[:n-k]/n for k in range(6)]
        direct = np.sqrt((cov[0]+2*sum((1-k/6)*cov[k] for k in range(1, 6)))/n)
        np.testing.assert_allclose(mean_and_error(rows), [np.mean(rows), direct])

    def test_arbitrage(self):
        w, payoff = arbitrage_trade([.02, .05, .09], [[0], [1], [2]])
        np.testing.assert_allclose(w, [.25, -.5, .25]); self.assertAlmostEqual(payoff, .0025)
        self.assertEqual(arbitrage_trade([.02, .05, .08], [[0], [1], [2]])[1], 0)

    def test_prices_and_contributions(self):
        b = np.array([[1, 0], [.5, 1], [0, 1]]); prices, error = factor_prices(b @ [.4, .2], b)
        np.testing.assert_allclose(prices, [.4, .2]); np.testing.assert_allclose(error, 0, atol=1e-12)
        with self.assertRaises(ValueError):
            factor_prices([1, 2, 3], np.ones((3, 2)))
        c, w = np.array([[4, 1], [1, 1]]), [.5, 0, .5]
        vol, assets, factors = risk_contributions(w, b, c, np.eye(3))
        self.assertAlmostEqual(vol, 1.5); self.assertAlmostEqual(assets.sum(), vol)
        self.assertAlmostEqual(factors.sum(), factor_risk(w, b, c, np.eye(3))[0])


if __name__ == "__main__":
    unittest.main()
