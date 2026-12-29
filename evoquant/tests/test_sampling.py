import unittest
from unittest import mock

import numpy as np

from evoquant.sampling import cholesky_multivariate_normal
from evoquant.sampling import reproducible_multivariate_normal as draw

MEAN = np.array([0.06, 0.09, 0.12, 0.15]) / 12
VOL = np.array([0.12, 0.18, 0.24, 0.30])
COV = np.outer(VOL, VOL) * (0.3 + 0.7 * np.eye(4)) / 12


class ReproducibleNormalTests(unittest.TestCase):
    def test_draws_do_not_depend_on_library_signs(self):
        expected = draw(np.random.default_rng(1), MEAN, COV, 50)
        original = np.linalg.eigh
        for flips in ([-1, 1, 1, -1], [1, -1, 1, 1], [-1, -1, -1, -1]):
            def flipped(a, flips=flips):
                values, vectors = original(a)
                return values, vectors * np.array(flips)
            with mock.patch("numpy.linalg.eigh", flipped):
                np.testing.assert_array_equal(draw(np.random.default_rng(1), MEAN, COV, 50), expected)

    def test_moments(self):
        x = draw(np.random.default_rng(2), MEAN, COV, 400_000)
        np.testing.assert_allclose(x.mean(axis=0), MEAN, atol=6e-4)
        np.testing.assert_allclose(np.cov(x, rowvar=False), COV, rtol=0.03)

    def test_single_draw_shape(self):
        self.assertEqual(draw(np.random.default_rng(3), MEAN, COV).shape, (4,))

    def test_chapter_13_first_return(self):
        """Pins the sample behind the Chapter 13 table."""
        x = draw(np.random.default_rng(2026), MEAN, COV, 360)
        self.assertAlmostEqual(float(x[60:].mean() * 12), PINNED, places=10)

    def test_rejects_unusable_covariances(self):
        rng = np.random.default_rng(4)
        for bad in (np.eye(4), np.ones((4, 4)), COV[:3, :3], COV + np.triu(np.ones((4, 4)), 1), COV * np.nan):
            with self.assertRaises(ValueError):
                draw(rng, MEAN, bad, 2)


class CholeskyNormalTests(unittest.TestCase):
    def test_matches_hand_calculation(self):
        z = np.random.default_rng(5).standard_normal((3, 2))
        x = cholesky_multivariate_normal(np.random.default_rng(5), [1.0, 2.0], [[4.0, 2.0], [2.0, 10.0]], 3)
        np.testing.assert_allclose(x, np.column_stack([1 + 2 * z[:, 0], 2 + z[:, 0] + 3 * z[:, 1]]))

    def test_moments_and_repeated_eigenvalues(self):
        cov = 0.04 * (0.7 * np.eye(3) + 0.3)
        x = cholesky_multivariate_normal(np.random.default_rng(6), np.zeros(3), cov, 400_000)
        np.testing.assert_allclose(np.cov(x, rowvar=False), cov, rtol=0.03)
        self.assertEqual(cholesky_multivariate_normal(np.random.default_rng(6), np.zeros(3), np.eye(3)).shape, (3,))

    def test_rejects_unusable_covariances(self):
        for bad in (np.ones((4, 4)), -np.eye(4), COV[:3, :3], COV + np.triu(np.ones((4, 4)), 1), COV * np.nan):
            with self.assertRaises(ValueError):
                cholesky_multivariate_normal(np.random.default_rng(7), MEAN, bad, 2)


PINNED = 0.11486020601669636

if __name__ == "__main__":
    unittest.main()
