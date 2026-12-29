import math
import unittest

import numpy as np

from evoquant.hpc.kernels import (black_scholes_call, covariance_loops,
                                  covariance_numpy, mc_antithetic,
                                  mc_terminal_loop, mc_terminal_vectorised,
                                  quadratic_form_blas, quadratic_form_lists,
                                  quadratic_form_loops, quadratic_form_rows, relative_error,
                                  sum_kahan, sum_naive, variance_naive,
                                  variance_two_pass, variance_welford)


def spd(rng, n):
    a = rng.normal(size=(n, n))
    return a @ a.T / n + np.eye(n) * 0.05


class KernelTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)

    def test_quadratic_forms_agree(self):
        S = spd(self.rng, 24)
        W = self.rng.normal(size=(5, 24))
        a = quadratic_form_loops(W, S)
        b = quadratic_form_rows(W, S)
        c = quadratic_form_blas(W, S)
        d = quadratic_form_lists(W, S)
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(a, c, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(a, d, rtol=1e-12, atol=1e-12)

    def test_quadratic_form_matches_dense_definition(self):
        S = spd(self.rng, 16)
        w = self.rng.normal(size=16)
        expected = float(w @ S @ w)
        for fn in (quadratic_form_loops, quadratic_form_lists,
                   quadratic_form_rows, quadratic_form_blas):
            self.assertAlmostEqual(float(fn(w[None, :], S)[0]), expected,
                                   delta=1e-10 * abs(expected))

    def test_quadratic_form_rejects_bad_shapes(self):
        S = spd(self.rng, 4)
        with self.assertRaises(ValueError):
            quadratic_form_loops(np.ones((2, 5)), S)
        with self.assertRaises(ValueError):
            quadratic_form_blas(np.ones(4), S)
        with self.assertRaises(ValueError):
            quadratic_form_rows(np.ones((2, 4)), np.ones((3, 3)))

    def test_covariance_matches(self):
        X = self.rng.normal(size=(120, 9)) * 0.01
        a = covariance_loops(X)
        b = covariance_numpy(X)
        np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-14)
        np.testing.assert_allclose(a, np.cov(X, rowvar=False, ddof=1),
                                   rtol=1e-11, atol=1e-14)

    def test_covariance_rejects_thin_panels(self):
        with self.assertRaises(ValueError):
            covariance_loops(np.ones((1, 3)))
        with self.assertRaises(ValueError):
            covariance_numpy(np.ones(3))


class AccuracyTests(unittest.TestCase):
    def test_kahan_recovers_what_naive_loses(self):
        """A large base plus a million unit increments: naive drops them all."""
        x = np.empty(300_001)
        x[0] = 1e16
        x[1:] = 1.0
        truth = math.fsum(x.tolist())
        naive = sum_naive(x)
        kahan = sum_kahan(x)
        self.assertAlmostEqual(naive, 1e16, delta=1.0)
        self.assertLess(abs(kahan - truth) / truth, 1e-15)
        self.assertGreater(abs(naive - truth) / truth, 1e-11)

    def test_variance_two_pass_and_welford_agree_under_offset(self):
        rng = np.random.default_rng(3)
        x = 1e9 + rng.standard_normal(50_000)
        two = variance_two_pass(x)
        wel = variance_welford(x)
        self.assertAlmostEqual(two, 1.0, delta=0.02)
        self.assertAlmostEqual(wel, 1.0, delta=0.02)
        self.assertAlmostEqual(two, wel, delta=1e-4)

    def test_naive_variance_is_catastrophic_under_offset(self):
        """Documents the failure the chapter reports, rather than hiding it."""
        rng = np.random.default_rng(4)
        x = 1e9 + rng.standard_normal(20_000)
        naive = variance_naive(x)
        self.assertGreater(abs(naive - 1.0), 1.0)

    def test_variance_rejects_short_samples(self):
        for fn in (variance_naive, variance_two_pass, variance_welford):
            with self.assertRaises(ValueError):
                fn(np.array([1.0]))

    def test_relative_error(self):
        self.assertAlmostEqual(relative_error(1.01, 1.0), 0.01)
        with self.assertRaises(ValueError):
            relative_error(1.0, 0.0)


class MonteCarloTests(unittest.TestCase):
    def test_black_scholes_reference_value(self):
        # S=K=100, r=5%, sigma=20%, T=1: the textbook value is 10.4506.
        self.assertAlmostEqual(black_scholes_call(100, 100, 0.05, 0.2, 1.0),
                               10.4506, delta=1e-4)

    def test_simulation_converges_to_the_oracle(self):
        rng = np.random.default_rng(11)
        z = rng.standard_normal(400_000)
        price = black_scholes_call(100, 100, 0.02, 0.2, 1.0)
        estimate = mc_terminal_vectorised(z, 100, 100, 0.02, 0.2, 1.0)
        s = 100 * np.exp((0.02 - 0.5 * 0.04) + 0.2 * z)
        payoff = np.exp(-0.02) * np.maximum(s - 100, 0.0)
        se = payoff.std(ddof=1) / np.sqrt(z.size)
        self.assertLess(abs(estimate - price), 4 * se)

    def test_loop_and_vectorised_agree(self):
        rng = np.random.default_rng(5)
        z = rng.standard_normal(5_000)
        a = mc_terminal_loop(z, 100, 110, 0.03, 0.25, 0.5)
        b = mc_terminal_vectorised(z, 100, 110, 0.03, 0.25, 0.5)
        self.assertAlmostEqual(a, b, places=10)

    def test_antithetic_reduces_standard_error(self):
        rng = np.random.default_rng(9)
        z = rng.standard_normal(20_000)
        plain = np.array([mc_terminal_vectorised(rng.standard_normal(2),
                                                 100, 100, 0.02, 0.2, 1.0)
                          for _ in range(300)])
        anti = np.array([mc_antithetic(rng.standard_normal(2), 100, 100,
                                       0.02, 0.2, 1.0) for _ in range(300)])
        self.assertLess(anti.std(ddof=1), plain.std(ddof=1))
        estimate = mc_antithetic(z, 100, 100, 0.02, 0.2, 1.0)
        self.assertTrue(np.isfinite(estimate))

    def test_black_scholes_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            black_scholes_call(-1, 100, 0.02, 0.2, 1.0)
        with self.assertRaises(ValueError):
            black_scholes_call(100, 100, 0.02, 0.0, 1.0)


if __name__ == "__main__":
    unittest.main()
