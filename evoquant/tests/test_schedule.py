import unittest

import numpy as np

from evoquant.execution.schedule import (ExecutionProblem, frontier,
                                         participation_rates, solve_tridiagonal)


def base(**over):
    params = dict(quantity=1_000_000.0, horizon=5.0, intervals=50,
                  volatility=2.0, temporary=1e-6, permanent=1e-7,
                  risk_aversion=1e-6, fixed_cost=0.0)
    params.update(over)
    return ExecutionProblem(**params)


class MomentTests(unittest.TestCase):
    def test_twap_moments_closed_form(self):
        p = base(risk_aversion=0.0)
        x = p.twap()
        mean, var = p.moments(x)
        n = p.quantity / p.intervals
        expected_mean = (0.5 * p.permanent * p.quantity ** 2
                         + (p.eta_effective / p.tau) * p.intervals * n ** 2)
        expected_var = p.volatility ** 2 * p.tau * np.sum(x[1:-1] ** 2)
        self.assertAlmostEqual(mean, expected_mean, delta=1e-6 * expected_mean)
        self.assertAlmostEqual(var, expected_var, delta=1e-9 * expected_var)

    def test_mean_identity(self):
        """E[IS] = gamma X^2/2 + eps X + sum (eta_eff/tau) n^2."""
        p = base(fixed_cost=0.01)
        for x in (p.twap(), p.optimal()):
            n = p.trade_list(x)
            expected = (0.5 * p.permanent * p.quantity ** 2
                        + p.fixed_cost * p.quantity
                        + np.sum(p.eta_effective / p.tau * n ** 2))
            self.assertAlmostEqual(p.moments(x)[0], expected,
                                   delta=1e-10 * expected)

    def test_permanent_impact_scales_with_gamma(self):
        low = base(permanent=0.0)
        high = base(permanent=1e-7)
        x = low.twap()
        n = low.trade_list(x)
        delta = high.moments(x)[0] - low.moments(x)[0]
        expected = 0.5 * (high.permanent - low.permanent) * (
            low.quantity ** 2 - np.sum(n ** 2))
        self.assertAlmostEqual(delta, expected, delta=1e-9 * abs(expected))

    def test_variance_is_monotone_in_liquidation_speed(self):
        p = base(risk_aversion=1e-6)
        slow = p.twap()
        fast = p.optimal()
        self.assertGreater(p.moments(slow)[1], p.moments(fast)[1])

    def test_moments_reject_wrong_direction(self):
        p = base()
        bad = np.linspace(0.0, p.quantity, p.intervals + 1)   # a purchase
        with self.assertRaises(ValueError):
            p.moments(bad)

    def test_fixed_cost_is_per_share(self):
        p = base(fixed_cost=0.02)
        mean, _ = p.moments(p.twap())
        base_mean, _ = base().moments(base().twap())
        self.assertAlmostEqual(mean - base_mean, 0.02 * p.quantity, places=6)


class SolverTests(unittest.TestCase):
    def test_tridiagonal_matches_dense_solve(self):
        rng = np.random.default_rng(3)
        n = 12
        lower = rng.normal(size=n)
        diag = rng.uniform(3.0, 5.0, size=n)
        upper = rng.normal(size=n)
        lower[0] = 0.0
        upper[-1] = 0.0
        rhs = rng.normal(size=n)
        mat = np.diag(diag) + np.diag(lower[1:], -1) + np.diag(upper[:-1], 1)
        expected = np.linalg.solve(mat, rhs)
        got = solve_tridiagonal(lower, diag, upper, rhs)
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)

    def test_singular_system_raises(self):
        with self.assertRaises(ValueError):
            solve_tridiagonal([0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [1.0, 1.0])

    def test_analytic_matches_numerical_solution(self):
        for lam in (1e-7, 1e-6, 5e-6):
            p = base(risk_aversion=lam)
            np.testing.assert_allclose(p.optimal(), p.analytic(),
                                       rtol=1e-7, atol=1e-6 * p.quantity)

    def test_twap_is_optimal_when_risk_neutral(self):
        p = base(risk_aversion=0.0)
        np.testing.assert_allclose(p.optimal(), p.twap(), atol=1e-6)

    def test_first_order_conditions_hold(self):
        """The gradient of the objective vanishes at the solved path."""
        p = base(intervals=8)
        x = p.optimal()
        h = 1e-4 * p.quantity
        for k in range(1, p.intervals):
            up = x.copy(); up[k] += h
            dn = x.copy(); dn[k] -= h
            grad = (p.objective(up) - p.objective(dn)) / (2 * h)
            self.assertLess(abs(grad), 1e-6 * abs(p.objective(x)) / p.quantity)

    def test_more_risk_aversion_trades_faster(self):
        fast = base(risk_aversion=1e-5).optimal()
        slow = base(risk_aversion=0.0).optimal()
        self.assertLess(fast[1], slow[1])
        self.assertGreaterEqual(base(risk_aversion=1e-5).kappa(),
                                base(risk_aversion=1e-7).kappa())

    def test_frontier_trades_cost_for_risk(self):
        points = frontier(base(), [0.0, 1e-7, 1e-6, 1e-5])
        means = [p["mean"] for p in points]
        sds = [p["sd"] for p in points]
        self.assertTrue(all(a < b for a, b in zip(means, means[1:])))
        self.assertTrue(all(a > b for a, b in zip(sds, sds[1:])))

    def test_higher_volatility_increases_front_loading(self):
        calm = base(volatility=1.0).optimal()
        wild = base(volatility=3.0).optimal()
        self.assertLess(wild[1], calm[1])

    def test_urgency_front_loads_and_costs_more(self):
        calm = base().optimal(alpha=0.0)
        urgent = base().optimal(alpha=0.002)
        self.assertLess(urgent[1], calm[1])
        self.assertGreater(base().moments(urgent, alpha=0.002)[0],
                           base().moments(calm, alpha=0.0)[0])


class ScheduleTests(unittest.TestCase):
    def test_monte_carlo_matches_exact_moments(self):
        p = base(risk_aversion=1e-6)
        x = p.optimal()
        mean, var = p.moments(x)
        draws = p.simulate(x, paths=100_000, seed=11)
        se_mean = draws.std(ddof=1) / np.sqrt(draws.size)
        self.assertLess(abs(draws.mean() - mean), 4 * se_mean)
        self.assertAlmostEqual(draws.std(ddof=1) / np.sqrt(var), 1.0, delta=0.02)

    def test_simulation_uses_fixed_schedule(self):
        p = base()
        x = p.optimal()
        a = p.simulate(x, paths=5_000, seed=1)
        b = p.simulate(x, paths=5_000, seed=1)
        np.testing.assert_array_equal(a, b)
        c = p.simulate(x, paths=5_000, seed=2)
        self.assertFalse(np.array_equal(a, c))

    def test_volume_schedule_trades_with_volume(self):
        p = base()
        profile = np.concatenate([np.full(25, 2.0), np.full(25, 1.0)])
        x = p.volume_schedule(profile)
        n = p.trade_list(x)
        np.testing.assert_allclose(n[:25] / n[25:], 2.0, rtol=1e-12)
        self.assertAlmostEqual(n.sum(), p.quantity)

    def test_volume_schedule_beats_twap_under_volume_impact(self):
        p = base(risk_aversion=0.0)
        profile = np.concatenate([np.linspace(1.6, 1.0, 25),
                                  np.linspace(1.0, 0.4, 25)])
        eta_path = p.temporary * profile.mean() / profile
        vwap = p.moments(p.volume_schedule(profile), eta_path=eta_path)[0]
        twap = p.moments(p.twap(), eta_path=eta_path)[0]
        self.assertLess(vwap, twap)

    def test_participation_rates(self):
        p = base()
        profile = np.full(p.intervals, 1_000_000.0)
        rates = participation_rates(p, p.twap(), profile)
        self.assertAlmostEqual(rates[0], (p.quantity / p.intervals)
                               / (p.tau * 1_000_000.0))

    def test_more_liquidity_reduces_cost(self):
        liquid = base(temporary=5e-7).moments(base(temporary=5e-7).optimal())[0]
        illiquid = base(temporary=2e-6).moments(base(temporary=2e-6).optimal())[0]
        self.assertGreater(illiquid, liquid)

    def test_single_interval_is_a_block(self):
        p = base(intervals=1)
        np.testing.assert_array_equal(p.optimal(), np.array([p.quantity, 0.0]))

    def test_rejects_ill_posed_inputs(self):
        with self.assertRaises(ValueError):
            base(quantity=0.0)
        with self.assertRaises(ValueError):
            base(horizon=0.0)
        with self.assertRaises(ValueError):
            base(intervals=0)
        with self.assertRaises(ValueError):
            base(temporary=-1.0)
        with self.assertRaises(ValueError):
            base(volatility=-1.0)
        with self.assertRaises(ValueError):
            base(risk_aversion=-1.0)
        with self.assertRaises(ValueError):
            base(permanent=2.5e-5)    # eta_eff <= 0
        with self.assertRaises(ValueError):
            base().optimal(alpha=-1.0)
        with self.assertRaises(ValueError):
            base().volume_schedule(np.zeros(50))
        with self.assertRaises(ValueError):
            base().participation(base().twap(), np.zeros(50))
        with self.assertRaises(ValueError):
            base().optimal(eta_path=np.zeros(50))


if __name__ == "__main__":
    unittest.main()
