import unittest

import numpy as np

from evoquant.execution.costs import (COST_MODELS, ImplementationShortfall,
                                      LinearCostModel, PowerLawCostModel,
                                      calibrate_impact, capacity_aum,
                                      get_cost_model, net_alpha_bp,
                                      participation_for_aum, power_law_cost)


def blotter(rng, n=200):
    out = []
    for _ in range(n):
        side = "buy" if rng.random() < 0.5 else "sell"
        p_d = float(rng.uniform(50, 150))
        p_a = p_d * (1 + rng.normal(0, 0.002))
        p_t = p_a * (1 + rng.normal(0, 0.01))
        target = float(rng.uniform(1000, 50000))
        filled = target * rng.choice([0.0, 0.4, 1.0])
        n_fills = int(rng.integers(0, 4))
        fills = []
        if filled > 0 and n_fills > 0:
            sizes = rng.dirichlet(np.ones(n_fills)) * filled
            for size in sizes:
                fills.append((p_a * (1 + rng.normal(0.001, 0.001)), float(size)))
        out.append(ImplementationShortfall(
            side=side, decision_price=p_d, arrival_price=p_a,
            final_price=p_t, target_quantity=target, fills=fills,
            fees=float(rng.uniform(0, 50))))
    return out


class ShortfallTests(unittest.TestCase):
    def test_identity_closes(self):
        """total() equals the sum of delay, execution, opportunity and fees."""
        rng = np.random.default_rng(38)
        worst = max(abs(o.reconcile()) for o in blotter(rng))
        self.assertLess(worst, 1e-9)

    def test_hand_computed_buy(self):
        # 10,000 shares, decision 100.00, arrival 100.10, final 100.60.
        # 6,000 filled at 100.20, 4,000 unfilled. Fee 25.
        t = ImplementationShortfall(
            side="buy", decision_price=100.0, arrival_price=100.1,
            final_price=100.6, target_quantity=10_000,
            fills=[(100.2, 6000.0)], fees=25.0)
        self.assertAlmostEqual(t.delay_cost(), 1000.0)          # 0.10 * 10,000
        self.assertAlmostEqual(t.execution_cost(), 600.0)       # 0.10 * 6,000
        self.assertAlmostEqual(t.opportunity_cost(), 2000.0)    # 0.50 * 4,000
        self.assertAlmostEqual(t.fixed_cost(), 25.0)
        self.assertAlmostEqual(t.total(), 3625.0)
        self.assertAlmostEqual(t.reconcile(), 0.0, places=9)
        self.assertAlmostEqual(t.average_price, 100.2)
        self.assertAlmostEqual(t.executed_quantity, 6000.0)
        self.assertAlmostEqual(t.unfilled_quantity, 4000.0)

    def test_hand_computed_sell(self):
        # A sell is costly when the price falls.
        t = ImplementationShortfall(
            side="sell", decision_price=100.0, arrival_price=99.9,
            final_price=99.4, target_quantity=10_000,
            fills=[(99.8, 10_000.0)], fees=10.0)
        self.assertAlmostEqual(t.delay_cost(), 1000.0)
        self.assertAlmostEqual(t.execution_cost(), 1000.0)
        self.assertAlmostEqual(t.opportunity_cost(), 0.0)
        self.assertAlmostEqual(t.total(), 2010.0)
        self.assertAlmostEqual(t.reconcile(), 0.0, places=9)

    def test_full_fill_has_zero_opportunity(self):
        t = ImplementationShortfall("buy", 100.0, 100.0, 105.0, 500.0,
                                    fills=[(100.5, 500.0)])
        self.assertAlmostEqual(t.opportunity_cost(), 0.0)
        self.assertAlmostEqual(t.total(), 250.0)

    def test_bp_normalisation(self):
        t = ImplementationShortfall("buy", 100.0, 100.0, 100.0, 1000.0,
                                    fills=[(100.1, 1000.0)])
        # 0.1 currency on 100 currency of notional per share = 10 bp.
        self.assertAlmostEqual(t.total_bp(), 10.0)
        self.assertEqual(set(t.parts_bp()), {"delay", "execution",
                                            "opportunity", "fixed"})

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            ImplementationShortfall("hold", 100.0, 100.0, 100.0, 1.0)
        with self.assertRaises(ValueError):
            ImplementationShortfall("buy", -1.0, 100.0, 100.0, 1.0)
        with self.assertRaises(ValueError):
            ImplementationShortfall("buy", 100.0, 100.0, 100.0, 0.0)
        with self.assertRaises(ValueError):
            ImplementationShortfall("buy", 100.0, 100.0, 100.0, 1.0,
                                    fills=[(100.0, 0.0)])
        empty = ImplementationShortfall("buy", 100.0, 100.0, 100.0, 1.0)
        with self.assertRaises(ValueError):
            _ = empty.average_price


class CostModelTests(unittest.TestCase):
    def setUp(self):
        self.model = PowerLawCostModel(c_bp=5.0, eta=0.5, delta=0.5)

    def test_cost_bp_structure(self):
        self.assertAlmostEqual(self.model.cost_bp(0.0, 150.0), 5.0)
        self.assertAlmostEqual(self.model.cost_bp(0.01, 150.0),
                               5.0 + 0.5 * 150.0 * 0.1)
        self.assertAlmostEqual(self.model.cost_bp(1.0, 150.0), 5.0 + 75.0)

    def test_square_root_scaling(self):
        """Quadrupling participation doubles the impact at delta = 1/2."""
        base = self.model.cost_bp(0.04, 200.0) - self.model.c_bp
        quad = self.model.cost_bp(0.16, 200.0) - self.model.c_bp
        self.assertAlmostEqual(quad / base, 2.0)

    def test_currency_scaling(self):
        """cost_currency doubles with size and is linear in price."""
        m = self.model
        a = m.cost_currency(1e5, 100.0, 5e6, 150.0)
        b = m.cost_currency(2e5, 100.0, 5e6, 150.0)
        self.assertTrue(b > a)
        c = m.cost_currency(1e5, 200.0, 5e6, 150.0)
        # Same participation, twice the price: exactly twice the cost.
        self.assertAlmostEqual(c, 2.0 * a)

    def test_power_law_cost_is_convex_and_homogeneous(self):
        q = np.array([1e3, 1e4, 1e5, 1e6])
        cost = power_law_cost(q, c=0.02, eta=1e-3, delta=0.5)
        self.assertTrue(np.all(np.diff(cost, 2) > 0))  # strictly convex
        lam = 4.0
        scaled = power_law_cost(lam * q, c=0.0, eta=1e-3, delta=0.5)
        self.assertTrue(np.allclose(scaled / power_law_cost(q, 0.0, 1e-3, 0.5),
                                    lam ** 1.5))

    def test_linear_model_has_unit_delta(self):
        lin = LinearCostModel(c_bp=2.0, eta=1e-4)
        self.assertEqual(lin.delta, 1.0)
        self.assertAlmostEqual(lin.cost_bp(0.2, 100.0), 2.0 + 1e-4 * 100.0 * 0.2)

    def test_registry(self):
        self.assertIn("power_law", COST_MODELS)
        self.assertIsInstance(get_cost_model("linear", c_bp=1.0, eta=0.1),
                              LinearCostModel)
        with self.assertRaises(KeyError):
            get_cost_model("nope")

    def test_rejects_bad_parameters(self):
        with self.assertRaises(ValueError):
            PowerLawCostModel(-1.0, 0.5)
        with self.assertRaises(ValueError):
            PowerLawCostModel(1.0, -0.5)
        with self.assertRaises(ValueError):
            PowerLawCostModel(1.0, 0.5, delta=1.5)
        with self.assertRaises(ValueError):
            self.model.cost_bp(-0.1, 100.0)
        with self.assertRaises(ValueError):
            self.model.cost_currency(1.0, 100.0, 0.0, 100.0)


class CalibrationTests(unittest.TestCase):
    def test_recovers_known_coefficients(self):
        rng = np.random.default_rng(7)
        p = rng.uniform(0.002, 0.2, 500)
        s = 100.0
        true_eta, true_delta = 0.8, 0.5
        y = true_eta * s * p ** true_delta
        fit = calibrate_impact(p, np.full(p.size, s), y)
        self.assertAlmostEqual(fit["delta"], true_delta, places=8)
        self.assertAlmostEqual(fit["eta"], true_eta, places=8)
        self.assertAlmostEqual(fit["r2"], 1.0, places=10)

    def test_fixed_delta_recovers_eta(self):
        p = np.logspace(-3, -1, 50)
        y = 0.6 * 150.0 * p ** 0.5
        fit = calibrate_impact(p, np.full(p.size, 150.0), y, delta=0.5)
        self.assertAlmostEqual(fit["eta"], 0.6, places=10)
        self.assertTrue(fit["fixed_delta"])

    def test_noise_degrades_precision_not_consistency(self):
        rng = np.random.default_rng(11)
        p = rng.uniform(0.002, 0.2, 4000)
        y = 0.5 * 120.0 * p ** 0.5 * np.exp(rng.normal(0, 0.25, p.size))
        fit = calibrate_impact(p, np.full(p.size, 120.0), y)
        self.assertLess(abs(fit["delta"] - 0.5), 0.03)
        self.assertLess(abs(fit["eta"] / 0.5 - 1.0), 0.05)

    def test_rejects_nonpositive_inputs(self):
        with self.assertRaises(ValueError):
            calibrate_impact(np.array([0.0, 0.1, 0.2]), np.ones(3), np.ones(3))
        with self.assertRaises(ValueError):
            calibrate_impact(np.ones((2, 2)), np.ones((2, 2)), np.ones((2, 2)))


class CapacityTests(unittest.TestCase):
    def setUp(self):
        self.model = PowerLawCostModel(c_bp=10.0, eta=0.5, delta=0.5)
        self.kw = dict(turnover=10.0, rebalances=252.0, days_per_trade=1.0,
                       adv_currency=5e8, sigma_bp=150.0)

    def test_participation_identity(self):
        p = participation_for_aum(1e9, 10.0, 252.0, 1.0, 5e8)
        self.assertAlmostEqual(p, 1e9 * 10.0 / (252.0 * 1.0 * 5e8))

    def test_net_alpha_zero_at_capacity(self):
        result = capacity_aum(400.0, self.model, **self.kw)
        self.assertEqual(result["binding"], "alpha")
        net = net_alpha_bp(400.0, self.model, result["capacity"], **self.kw)
        self.assertAlmostEqual(net, 0.0, places=6)

    def test_net_alpha_decreases_in_capital(self):
        alphas = [net_alpha_bp(400.0, self.model, a, **self.kw)
                  for a in (1e6, 1e8, 1e9, 1e10)]
        self.assertTrue(all(a > b for a, b in zip(alphas, alphas[1:])))

    def test_participation_cap_binds_for_low_turnover(self):
        kw = dict(self.kw, turnover=1.0)
        result = capacity_aum(400.0, self.model, **kw, participation_cap=0.25)
        self.assertEqual(result["binding"], "participation_cap")
        self.assertAlmostEqual(result["participation"], 0.25)
        net = net_alpha_bp(400.0, self.model, result["capacity"], **kw)
        self.assertGreater(net, 0.0)

    def test_zero_capacity_when_costs_exceed_alpha(self):
        result = capacity_aum(5.0, self.model, **self.kw)
        self.assertEqual(result["capacity"], 0.0)
        self.assertEqual(result["binding"], "alpha")

    def test_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            capacity_aum(400.0, self.model, **dict(self.kw, turnover=0.0))
        with self.assertRaises(ValueError):
            capacity_aum(400.0, self.model, **self.kw, participation_cap=0.0)


if __name__ == "__main__":
    unittest.main()
