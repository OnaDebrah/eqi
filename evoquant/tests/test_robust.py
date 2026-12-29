import unittest
import numpy as np
from evoquant.strategies.robust import (certainty_equivalent, estimate,
                                        nominal_weights, project_simplex,
                                        robust_weights, scenario_weights,
                                        turnover, worst_case_return)


class RobustTests(unittest.TestCase):
    def setUp(self):
        self.mu = np.array([0.06, 0.03, 0.08])
        self.cov = np.array([[0.04, 0.006, 0.004],
                             [0.006, 0.01, 0.002],
                             [0.004, 0.002, 0.09]])

    def test_project_simplex(self):
        v = np.array([-1.0, 0.2, 3.0, 0.5])
        p = project_simplex(v)
        self.assertAlmostEqual(float(p.sum()), 1.0, places=12)
        self.assertTrue(np.all(p >= -1e-15))
        np.testing.assert_allclose(p, project_simplex(v), atol=1e-15)

    def test_nominal_weights_on_simplex(self):
        w = nominal_weights(self.mu, self.cov, 2.0)
        self.assertAlmostEqual(float(w.sum()), 1.0, places=10)
        self.assertTrue(np.all(w >= 0))
        self.assertTrue(np.all(np.isfinite(w)))

    def test_robust_diversifies(self):
        w_n = nominal_weights(self.mu, self.cov, 2.0)
        w_r = robust_weights(self.mu, self.cov, kappa=0.2, rho=0.0, lam=2.0)
        # The ellipsoidal penalty shrinks the L2 norm of the weights, which is a
        # diversification effect; it need not reduce variance for this covariance.
        self.assertLessEqual(float(np.sum(w_r ** 2)),
                             float(np.sum(w_n ** 2)) + 1e-9)

    def test_penalty_keeps_simplex(self):
        w = robust_weights(self.mu, self.cov, kappa=0.1, rho=0.05, gamma=0.01, lam=2.0)
        self.assertAlmostEqual(float(w.sum()), 1.0, places=10)
        self.assertTrue(np.all(w >= 0))

    def test_worst_case_return(self):
        w = np.array([0.5, 0.3, 0.2])
        self.assertAlmostEqual(worst_case_return(w, self.mu, 0.0),
                               float(w @ self.mu), places=12)
        self.assertLess(worst_case_return(w, self.mu, 0.1),
                        float(w @ self.mu))

    def test_scenario_weights_worst_case(self):
        scen = np.array([[0.05, 0.02, 0.06], [0.01, 0.04, 0.02]])
        w = scenario_weights(scen, self.cov, lam=2.0)
        self.assertAlmostEqual(float(w.sum()), 1.0, places=8)
        # The second scenario is worse at equal weights; the optimiser should
        # tilt away from asset 2 or reduce total exposure to it.
        self.assertLess(w[2], 1.0 / 3.0 + 1e-8)

    def test_certainty_equivalent_formula(self):
        w = np.array([0.4, 0.3, 0.3])
        ce = certainty_equivalent(w, self.mu, self.cov, 2.0)
        self.assertAlmostEqual(ce, float(w @ self.mu) - float(w @ self.cov @ w),
                               places=12)

    def test_estimate_shrinkage(self):
        rng = np.random.default_rng(0)
        r = rng.normal(0, 0.05, (300, 3))
        mu, s = estimate(r, 0.5)
        self.assertEqual(mu.shape, (3,))
        self.assertTrue(np.allclose(np.diag(s), np.diag(np.cov(r, rowvar=False))))

    def test_turnover(self):
        w = np.array([[0.5, 0.3, 0.2], [0.6, 0.3, 0.1]])
        self.assertAlmostEqual(turnover(w), 0.2)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            worst_case_return(np.array([0.5]), self.mu)
        with self.assertRaises(ValueError):
            robust_weights(self.mu, np.eye(2))


if __name__ == "__main__":
    unittest.main()
