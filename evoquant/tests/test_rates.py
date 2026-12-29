import unittest

import numpy as np

from evoquant.pricing.rates import (bond_price, bond_price_from_yield,
                                    bond_risk, bootstrap_zero_curve,
                                    cir_feller_condition, cir_quasi_mle,
                                    cir_zero_price, fit_nelson_siegel,
                                    fit_svensson, hjm_drift,
                                    hull_white_zero_price, nelson_siegel,
                                    par_coupon, svensson, vasicek_ols,
                                    vasicek_simulate, vasicek_yield,
                                    vasicek_zero_price, zero_coupon_price)


class BondMathTests(unittest.TestCase):
    def setUp(self):
        self.times = np.array([1.0, 2.0, 3.0])
        self.coupons = np.array([0.05, 0.05, 1.05])

    def test_zero_coupon(self):
        self.assertAlmostEqual(float(zero_coupon_price(0.05, 10)), np.exp(-0.5),
                               places=14)
        self.assertEqual(float(zero_coupon_price(-0.01, 0.0)), 1.0)

    def test_curve_price_matches_manual_sum(self):
        z = np.full(3, 0.03)
        manual = (sum(0.05 * np.exp(-0.03 * i) for i in (1, 2))
                  + 1.05 * np.exp(-0.09))
        self.assertAlmostEqual(bond_price(self.times, self.coupons, z), manual,
                               places=14)

    def test_yield_and_curve_agree_on_flat_curve(self):
        # A flat 3% continuously compounded curve corresponds to an annual
        # effective yield of exp(0.03) - 1, not 3%, with frequency one.
        z = np.full(3, 0.03)
        self.assertAlmostEqual(
            bond_price_from_yield(self.times, self.coupons, np.exp(0.03) - 1,
                                  1),
            bond_price(self.times, self.coupons, z), places=12)
        # Semi-annual nominal yield that matches continuous 3%.
        y_sa = 2 * (np.exp(0.03 / 2) - 1)
        self.assertAlmostEqual(
            bond_price_from_yield(self.times, self.coupons, y_sa, 2),
            bond_price(self.times, self.coupons, z), places=12)

    def test_duration_and_convexity_match_numerical_derivatives(self):
        y = 0.05
        risk = bond_risk(self.times, self.coupons, y, 1)
        h = 1e-4

        def price(shift):
            return bond_price_from_yield(self.times, self.coupons, shift, 1)

        d1 = (price(y + h) - price(y - h)) / (2 * h)
        d2 = (price(y + h) - 2 * price(y) + price(y - h)) / h ** 2
        self.assertAlmostEqual(risk.modified, -d1 / risk.price, places=6)
        self.assertAlmostEqual(risk.convexity, d2 / risk.price, places=6)
        self.assertAlmostEqual(risk.macaulay, risk.modified * (1 + y), places=13)
        self.assertAlmostEqual(risk.dv01, risk.price * risk.modified * 1e-4,
                               places=14)

    def test_par_coupon_and_flat_curve(self):
        # With annual coupons and continuous discounting, the par coupon of a
        # flat curve is (1 - e^{-zT}) / sum_i e^{-z t_i}, which exceeds z. It
        # equals z only when coupon frequency tends to infinity.
        times = np.arange(1.0, 11.0)
        z = np.full(10, 0.04)
        expected = (1 - np.exp(-0.04 * times[-1])) / np.sum(np.exp(-0.04 * times))
        self.assertAlmostEqual(par_coupon(times, z), expected, places=14)
        # On a flat continuously compounded curve with equally spaced dates,
        # par requires the per-period coupon c = e^{z h} - 1, so a daily grid
        # returns expm1(0.04/100), not 0.04/100.
        fine = np.arange(0.01, 10.0 + 0.001, 0.01)
        self.assertAlmostEqual(par_coupon(fine, np.full(fine.size, 0.04)),
                               np.expm1(0.04 * 0.01), places=12)
        # Flat curve, annual dates: par coupon is exp(z) - 1 exactly.
        annual = np.arange(1.0, 11.0)
        self.assertAlmostEqual(par_coupon(annual, np.full(10, 0.04)),
                               np.expm1(0.04), places=12)

    def test_bootstrap_round_trip(self):
        times = np.arange(1.0, 11.0)
        truth = 0.02 + 0.01 * np.exp(-0.5 * times)
        coupons = np.array([par_coupon(times[:i + 1], truth[:i + 1])
                            for i in range(times.size)])
        boot = bootstrap_zero_curve(times, coupons)
        np.testing.assert_allclose(boot, truth, atol=1e-10)
        for i in range(times.size):
            price = bond_price(times[:i + 1],
                               np.r_[np.full(i, coupons[i]), 1 + coupons[i]],
                               boot[:i + 1])
            self.assertAlmostEqual(price, 1.0, places=12)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            bond_price([1.0, 2.0], [0.05, 1.05], [0.03])
        with self.assertRaises(ValueError):
            bond_price([2.0, 1.0], [0.05, 1.05], [0.03, 0.03])
        with self.assertRaises(ValueError):
            bond_price_from_yield([1.0], [1.0], -1.0, 1)
        with self.assertRaises(ValueError):
            bond_risk([1.0], [1.0], 0.05, 0)


class CurveFitTests(unittest.TestCase):
    def setUp(self):
        self.taus = np.arange(1.0, 21.0)
        self.truth = dict(beta0=0.045, beta1=-0.02, beta2=-0.008, lam=1.5)
        self.rates = nelson_siegel(self.taus, **self.truth)

    def test_nelson_siegel_limits(self):
        self.assertAlmostEqual(float(nelson_siegel(0.0, 0.04, -0.01, 0.02, 2.0)),
                               0.03, places=14)
        self.assertAlmostEqual(float(nelson_siegel(5000.0, 0.04, -0.01, 0.02,
                                                   2.0)), 0.04, places=5)
        self.assertAlmostEqual(float(svensson(self.taus, 0.04, -0.01, 0.02, 0.0,
                                              1.0, 5.0)[3]),
                               float(nelson_siegel(self.taus, 0.04, -0.01, 0.02,
                                                   1.0)[3]), places=14)

    def test_fit_recovers_curve(self):
        fit = fit_nelson_siegel(self.taus, self.rates)
        self.assertLess(fit["rmse"], 1e-8)
        np.testing.assert_allclose(nelson_siegel(self.taus, fit["beta0"],
                                                 fit["beta1"], fit["beta2"],
                                                 fit["lambda"]), self.rates,
                                   atol=1e-7)
        sv = fit_svensson(self.taus, self.rates)
        self.assertLess(sv["rmse"], 1e-7)


class ShortRateTests(unittest.TestCase):
    def test_vasicek_limits(self):
        self.assertAlmostEqual(float(vasicek_zero_price(0.02, 0.8, 0.03, 0.01,
                                                        0.0)), 1.0, places=15)
        # sigma -> 0 gives the deterministic exponential of the mean path.
        tau = 5.0
        kappa, theta, r0 = 0.8, 0.03, 0.02
        det = np.exp(-(theta * tau + (r0 - theta) * (1 - np.exp(-kappa * tau))
                       / kappa))
        self.assertAlmostEqual(float(vasicek_zero_price(r0, kappa, theta, 1e-12,
                                                        tau)), det, places=10)

    def test_cir_deterministic_limit(self):
        tau = 5.0
        kappa, theta, r0 = 0.8, 0.03, 0.02
        det = np.exp(-(theta * tau + (r0 - theta) * (1 - np.exp(-kappa * tau))
                       / kappa))
        self.assertAlmostEqual(float(cir_zero_price(r0, kappa, theta, 1e-12,
                                                    tau)), det, places=9)
        self.assertAlmostEqual(float(cir_zero_price(0.02, 0.8, 0.03, 0.05, 0.0)),
                               1.0, places=15)

    def test_feller(self):
        self.assertTrue(cir_feller_condition(0.8, 0.05, 0.05))
        self.assertFalse(cir_feller_condition(0.8, 0.05, 0.5))

    def test_vasicek_matches_monte_carlo(self):
        r0, kappa, theta, sigma = 0.02, 0.8, 0.03, 0.01
        tau = 5.0
        _, integral = vasicek_simulate(8000, 630, tau, r0, kappa, theta, sigma,
                                       seed=23001)
        mc = np.mean(np.exp(-integral))
        analytic = float(vasicek_zero_price(r0, kappa, theta, sigma, tau))
        se = np.std(np.exp(-integral)) / np.sqrt(integral.size)
        # Trapezoidal integration introduces a small positive bias in the
        # exponent; a three-standard-error band is the declared tolerance.
        self.assertLess(abs(mc - analytic), 3 * se + 1e-4)

    def test_cir_matches_monte_carlo(self):
        r0, kappa, theta, sigma = 0.02, 0.8, 0.05, 0.05
        tau = 5.0
        _, integral = cir_simulate_wrapper(r0, kappa, theta, sigma, tau)
        mc = np.mean(np.exp(-integral))
        analytic = float(cir_zero_price(r0, kappa, theta, sigma, tau))
        se = np.std(np.exp(-integral)) / np.sqrt(integral.size)
        self.assertLess(abs(mc - analytic), 3 * se + 2e-3)

    def test_ols_recovers_parameters_on_long_sample(self):
        r, _ = vasicek_simulate(1, 20000, 80.0, 0.02, 0.8, 0.03, 0.01, seed=7)
        fit = vasicek_ols(r[0], 80.0 / 20000)
        self.assertLess(abs(fit["kappa"] - 0.8), 0.1)
        self.assertLess(abs(fit["theta"] - 0.03), 0.003)
        self.assertLess(abs(fit["sigma"] - 0.01) / 0.01, 0.1)

    def test_cir_quasi_mle_runs(self):
        r, _ = cir_simulate_wrapper(0.02, 0.8, 0.05, 0.05, 20.0, seed=11)
        fit = cir_quasi_mle(r[0], 20.0 / 2000)
        self.assertGreater(fit["kappa"], 0)
        self.assertGreater(fit["theta"], 0)
        self.assertGreater(fit["sigma"], 0)

    def test_cir_quasi_mle_uses_full_variance(self):
        # Exact transitions with a coarse step, where the theta term matters.
        from evoquant.stochastic.diffusion import cir_step
        rng = np.random.default_rng(3)
        kappa, theta, sigma, dt = 1.0, 0.05, 0.10, 1.0
        r = np.empty(20001)
        r[0] = theta
        for i in range(r.size - 1):
            r[i + 1] = float(cir_step(np.array([r[i]]), kappa, theta, sigma,
                                      dt, rng)[0])
        fit = cir_quasi_mle(r, dt)
        self.assertLess(abs(fit["sigma"] / sigma - 1), 0.03)
        self.assertLess(abs(fit["kappa"] / kappa - 1), 0.06)

    def test_hull_white_reprices_initial_curve(self):
        p0_t, p0_T = 0.97, np.exp(-0.04 * 7)
        f0 = 0.025
        self.assertAlmostEqual(hull_white_zero_price(0.025, 0.05, 0.01, 0.0, 7.0,
                                                     1.0, p0_T, 0.025), p0_T,
                               places=13)
        price = hull_white_zero_price(0.03, 0.05, 0.01, 3.0, 7.0, p0_t, p0_T,
                                      f0)
        self.assertGreater(price, 0)
        self.assertLess(price, 1)

    def test_hjm_drift(self):
        self.assertAlmostEqual(hjm_drift(0.0, 2.0, 0.01), 0.0002, places=16)
        with self.assertRaises(ValueError):
            hjm_drift(2.0, 1.0, 0.01)


def cir_simulate_wrapper(r0, kappa, theta, sigma, tau, seed=23011):
    from evoquant.pricing.rates import cir_simulate
    return cir_simulate(8000, 630, tau, r0, kappa, theta, sigma, seed)


if __name__ == "__main__":
    unittest.main()
