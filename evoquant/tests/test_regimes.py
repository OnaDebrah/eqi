import unittest
import numpy as np
from evoquant.strategies.regimes import (baum_welch, blend_weights,
                                         detection_delay,
                                         filtered_probabilities,
                                         forward_backward, regime_weights,
                                         simulate_hmm, viterbi)


def panel():
    mu = np.array([[0.01, 0.004], [-0.005, 0.005]])
    cov = np.array([[[0.0016, -0.0001], [-0.0001, 0.0002]],
                    [[0.0064, 0.0005], [0.0005, 0.0004]]])
    P = np.array([[0.95, 0.05], [0.10, 0.90]])
    pi = np.array([0.8, 0.2])
    return mu, cov, P, pi


class RegimeTests(unittest.TestCase):
    def test_forward_backward_shapes_and_sums(self):
        mu, cov, P, pi = panel()
        x, states = simulate_hmm(mu, cov, P, pi, 300, seed=1)
        filt, smooth, ll = forward_backward(x, mu, cov, P, pi)
        self.assertTrue(np.allclose(filt.sum(axis=1), 1.0))
        self.assertTrue(np.allclose(smooth.sum(axis=1), 1.0))
        self.assertTrue(np.isfinite(ll))

    def test_viterbi_recovers_well_separated_states(self):
        mu = np.array([[0.02, 0.0], [-0.02, 0.0]])
        cov = np.array([[[0.0001, 0.0], [0.0, 0.0001]],
                        [[0.0001, 0.0], [0.0, 0.0001]]])
        P = np.array([[0.98, 0.02], [0.02, 0.98]])
        pi = np.array([0.5, 0.5])
        x, states = simulate_hmm(mu, cov, P, pi, 400, seed=2)
        path = viterbi(x, mu, cov, P, pi)
        # Allow a label swap.
        acc = max(np.mean(path == states), np.mean(path == 1 - states))
        self.assertGreater(acc, 0.95)

    def test_baum_welch_improves_likelihood(self):
        mu, cov, P, pi = panel()
        x, _ = simulate_hmm(mu, cov, P, pi, 500, seed=3)
        fit = baum_welch(x, 2, n_iter=30, seed=3)
        init_mu, init_cov = fit["mu"], fit["cov"]
        _, _, ll0 = forward_backward(x, init_mu, init_cov, fit["P"], fit["pi"])
        self.assertGreaterEqual(fit["loglik"], ll0 - 1e-6)

    def test_detection_delay(self):
        states = np.array([0] * 50 + [1] * 10 + [0] * 50)
        p = np.zeros((110, 2))
        p[:, 0] = 1.0
        p[53:, 0] = 0.0
        p[53:, 1] = 1.0
        delay = detection_delay(states, p, 1, 0.5)
        self.assertEqual(int(delay[0]), 3)

    def test_regime_weights_simplex(self):
        w = regime_weights(np.array([0.01, 0.005]),
                           np.diag([0.0016, 0.0004]))
        self.assertAlmostEqual(float(w.sum()), 1.0, places=12)
        self.assertTrue(np.all(w >= 0))

    def test_blend_weights(self):
        w = blend_weights(np.array([0.7, 0.3]),
                          np.array([[1.0, 0.0], [0.0, 1.0]]))
        np.testing.assert_allclose(w, [0.7, 0.3])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            forward_backward(np.zeros((10, 2)), np.zeros((2, 2)),
                             np.eye(2), np.array([[0.5, 0.6], [0.5, 0.4]]),
                             np.array([0.5, 0.5]))


if __name__ == "__main__":
    unittest.main()
