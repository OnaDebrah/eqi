import unittest
import numpy as np
from evoquant.strategies.risk_parity import (component_risk, cov_ewma,
                                             cov_sample, cov_shrink,
                                             effective_n, erc_weights,
                                             inverse_vol, marginal_risk,
                                             max_sharpe, min_variance,
                                             risk_contributions, scale_to_vol,
                                             turnover)


class RiskParityTests(unittest.TestCase):
    def setUp(self):
        self.cov = np.array([[0.04, 0.006, 0.004],
                             [0.006, 0.01, 0.002],
                             [0.004, 0.002, 0.09]])

    def test_risk_contributions_sum_to_one(self):
        w = np.array([0.4, 0.4, 0.2])
        rc = risk_contributions(w, self.cov)
        self.assertAlmostEqual(float(rc.sum()), 1.0, places=12)
        np.testing.assert_allclose(component_risk(w, self.cov).sum(),
                                   np.sqrt(w @ self.cov @ w), atol=1e-12)

    def test_erc_equalises_contributions(self):
        w = erc_weights(self.cov)
        rc = risk_contributions(w, self.cov)
        np.testing.assert_allclose(rc, np.full(3, 1 / 3), atol=1e-9)
        self.assertAlmostEqual(float(w.sum()), 1.0, places=12)

    def test_inverse_vol_is_erc_for_diagonal(self):
        diag = np.diag([0.04, 0.01, 0.09])
        np.testing.assert_allclose(erc_weights(diag), inverse_vol(diag), atol=1e-9)

    def test_budgeted_weights(self):
        budgets = np.array([0.5, 0.3, 0.2])
        w = erc_weights(self.cov, budgets)
        np.testing.assert_allclose(risk_contributions(w, self.cov), budgets, atol=1e-9)

    def test_marginal_risk_shape(self):
        w = np.array([0.5, 0.3, 0.2])
        mrc = marginal_risk(w, self.cov)
        self.assertEqual(mrc.shape, (3,))
        self.assertTrue(np.all(np.isfinite(mrc)))

    def test_min_variance_and_max_sharpe_normalise(self):
        self.assertAlmostEqual(float(min_variance(self.cov).sum()), 1.0, places=12)
        mu = np.array([0.06, 0.03, 0.08])
        w = max_sharpe(self.cov, mu)
        self.assertAlmostEqual(float(w.sum()), 1.0, places=12)
        self.assertTrue(np.all(w >= 0))

    def test_scale_to_vol_hits_target(self):
        w = np.array([0.4, 0.4, 0.2])
        scaled, lev = scale_to_vol(w, self.cov, 0.10)
        self.assertAlmostEqual(float(np.sqrt(scaled @ self.cov @ scaled)), 0.10, places=12)
        self.assertGreater(lev, 0)

    def test_effective_n(self):
        self.assertAlmostEqual(effective_n(np.full(4, 0.25)), 4.0, places=12)
        self.assertLess(effective_n(np.array([0.7, 0.2, 0.1])), 2.0)

    def test_covariance_estimators(self):
        rng = np.random.default_rng(1)
        r = rng.normal(0, 0.05, (500, 3))
        s = cov_sample(r)
        self.assertEqual(s.shape, (3, 3))
        np.testing.assert_allclose(s, s.T)
        e = cov_ewma(r, 24)
        np.testing.assert_allclose(e, e.T)
        sh = cov_shrink(r, 0.5)
        self.assertTrue(np.allclose(np.diag(sh), np.diag(s)))

    def test_turnover(self):
        w = np.array([[0.4, 0.4, 0.2], [0.5, 0.3, 0.2]])
        self.assertAlmostEqual(turnover(w), 0.2, places=12)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            risk_contributions(np.array([1.0]), self.cov)
        with self.assertRaises(ValueError):
            erc_weights(np.zeros((2, 2)))


if __name__ == "__main__":
    unittest.main()
