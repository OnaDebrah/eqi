import unittest

import numpy as np

from evoquant.pricing.credit import (cds_annuity, cds_par_spread,
                                     cds_protection_leg, implied_hazard_rate,
                                     merton_credit, merton_spread_curve,
                                     risky_zero_price, survival_probability)


class MertonTests(unittest.TestCase):
    def test_accounting_identity_and_bounds(self):
        result = merton_credit(100.0, 80.0, 0.25, 0.03, 5.0)
        self.assertAlmostEqual(result.equity + result.risky_debt, 100.0,
                               places=10)
        self.assertGreater(result.equity, 0.0)
        self.assertGreater(result.risky_debt, 0.0)
        self.assertTrue(0.0 <= result.risk_neutral_pd <= 1.0)
        self.assertGreater(result.spread, 0.0)

    def test_zero_volatility_limit(self):
        result = merton_credit(100.0, 80.0, 1e-8, 0.03, 5.0)
        self.assertAlmostEqual(result.spread, 0.0, places=6)
        self.assertAlmostEqual(result.risk_neutral_pd, 0.0, places=6)

    def test_spread_increases_with_leverage_and_volatility(self):
        low = merton_credit(100.0, 40.0, 0.20, 0.03, 5.0).spread
        high = merton_credit(100.0, 90.0, 0.20, 0.03, 5.0).spread
        self.assertGreater(high, low)
        calm = merton_credit(100.0, 80.0, 0.10, 0.03, 5.0).spread
        volatile = merton_credit(100.0, 80.0, 0.40, 0.03, 5.0).spread
        self.assertGreater(volatile, calm)

    def test_spread_curve_shape(self):
        spreads = merton_spread_curve(100.0, 80.0, 0.25, 0.03,
                                      np.array([1.0, 2.0, 5.0, 10.0]))
        self.assertTrue(np.all(spreads > 0))
        self.assertTrue(np.all(np.isfinite(spreads)))

    def test_invalid_inputs(self):
        for kwargs in (dict(firm_value=0.0), dict(debt_face=-1.0),
                       dict(firm_volatility=0.0), dict(maturity=0.0)):
            base = dict(firm_value=100.0, debt_face=80.0, firm_volatility=0.2,
                        rate=0.03, maturity=5.0)
            base.update(kwargs)
            with self.assertRaises(ValueError):
                merton_credit(**base)


class IntensityTests(unittest.TestCase):
    def test_survival_piecewise(self):
        self.assertAlmostEqual(survival_probability([0.02], 10.0),
                               np.exp(-0.2), places=14)
        self.assertEqual(survival_probability([0.02], 0.0), 1.0)
        self.assertAlmostEqual(survival_probability([0.02, 0.04, 0.06], 1.5),
                               np.exp(-(0.02 + 0.02)), places=14)
        self.assertAlmostEqual(survival_probability([0.02, 0.04], 3.5),
                               np.exp(-(0.02 + 0.04 + 0.06)), places=14)

    def test_risky_zero_price(self):
        price = risky_zero_price(0.03, 0.02, 0.4, 5.0)
        self.assertAlmostEqual(price, np.exp(-(0.03 + 0.02 * 0.6) * 5.0),
                               places=14)
        self.assertAlmostEqual(risky_zero_price(0.03, 0.02, 1.0, 5.0),
                               np.exp(-0.15), places=14)
        with self.assertRaises(ValueError):
            risky_zero_price(0.03, -0.01, 0.4, 5.0)
        with self.assertRaises(ValueError):
            risky_zero_price(0.03, 0.02, 0.4, 5.0, recovery_of="insurance")

    def test_cds_legs_and_par_spread(self):
        protection = cds_protection_leg(0.03, 0.02, 0.4, 5.0)
        self.assertGreater(protection, 0.0)
        self.assertLess(protection, 0.10)
        annuity = cds_annuity(0.03, 0.02, np.arange(1.0, 6.0))
        self.assertGreater(annuity, 0.0)
        spread = cds_par_spread(0.03, 0.02, 0.4, np.arange(1.0, 6.0))
        self.assertGreater(spread, 0.0)
        # Definitional identity: par spread times annuity equals protection.
        self.assertAlmostEqual(spread * annuity, protection, places=13)

    def test_implied_hazard_inverts_par_spread(self):
        maturities = np.arange(1.0, 6.0)
        target = cds_par_spread(0.03, 0.03, 0.4, maturities)
        implied = implied_hazard_rate(0.03, target, 0.4, maturities)
        self.assertAlmostEqual(implied, 0.03, places=10)
        # For a fixed spread, a higher recovery requires a higher hazard:
        # spread ~ (1 - R) * lambda.
        self.assertLess(implied_hazard_rate(0.03, 0.02, 0.0, maturities),
                        implied_hazard_rate(0.03, 0.02, 0.6, maturities))
        # The premium schedule changes the par spread at the same maturity.
        annual = cds_par_spread(0.03, 0.02, 0.4, np.arange(1.0, 6.0))
        single = cds_par_spread(0.03, 0.02, 0.4, np.array([5.0]))
        self.assertNotAlmostEqual(annual, single, places=6)

    def test_recovery_bounds(self):
        with self.assertRaises(ValueError):
            implied_hazard_rate(0.03, 0.02, 1.0, np.arange(1.0, 6.0))
        with self.assertRaises(ValueError):
            cds_par_spread(0.03, 0.02, 1.2, np.arange(1.0, 6.0))


if __name__ == "__main__":
    unittest.main()
