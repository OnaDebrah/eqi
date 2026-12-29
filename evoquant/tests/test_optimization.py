import unittest
import numpy as np
from evoquant.optimization import simplex_projection, simplex_quadratic


class OptimizationTests(unittest.TestCase):
    def test_projection(self):
        np.testing.assert_allclose(simplex_projection([.8, .7, -.1]), [.55, .45, 0])
        np.testing.assert_equal(simplex_projection([1e20, 1e20]), [.5, .5])
        with self.assertRaises(ValueError):
            simplex_projection([np.inf])

    def test_boundary_optimum(self):
        for method in ("projected", "admm"):
            w, gaps = simplex_quadratic([1, 2, 4], [.5, 1, -1], method)
            np.testing.assert_allclose(w, [.5, .5, 0], atol=1e-7)
            self.assertLessEqual(gaps[-1], 1e-8)

    def test_iteration_limit(self):
        weights, gaps = simplex_quadratic([1, 3], [0, 0], limit=0)
        np.testing.assert_equal(weights, [.5, .5])
        self.assertEqual(len(gaps), 1)
        self.assertGreater(gaps[-1], 0)
