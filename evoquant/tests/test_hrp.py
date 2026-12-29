import unittest
import numpy as np
from evoquant.strategies.hrp import (cluster_labels, corr_distance, hrp_weights,
                                     inverse_vol_weights, leaf_order, linkage,
                                     rand_index)


class HrpTests(unittest.TestCase):
    def test_distance_mapping(self):
        corr = np.array([[1.0, 0.0, -1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])
        d = corr_distance(corr)
        self.assertAlmostEqual(d[0, 1], np.sqrt(0.5), places=12)
        self.assertAlmostEqual(d[0, 2], 1.0, places=12)
        self.assertTrue(np.allclose(np.diag(d), 0.0))

    def test_blocks_recovered(self):
        rng = np.random.default_rng(3)
        n = 9
        corr = np.full((n, n), 0.1)
        np.fill_diagonal(corr, 1.0)
        for block in range(3):
            idx = slice(3 * block, 3 * block + 3)
            corr[idx, idx] = 0.8
            np.fill_diagonal(corr, 1.0)
        merges = linkage(corr_distance(corr), "average")
        labels = cluster_labels(merges, n, 3)
        truth = np.repeat(np.arange(3), 3)
        self.assertAlmostEqual(rand_index(truth, labels), 1.0, places=12)

    def test_order_groups_blocks(self):
        corr = np.array([[1.0, 0.9, 0.0, 0.0],
                         [0.9, 1.0, 0.0, 0.0],
                         [0.0, 0.0, 1.0, 0.9],
                         [0.0, 0.0, 0.9, 1.0]])
        order = leaf_order(linkage(corr_distance(corr), "single"), 4)
        self.assertIn(order[:2], ([0, 1], [1, 0]))
        self.assertIn(order[2:], ([2, 3], [3, 2]))

    def test_hrp_two_assets_allocates_by_inverse_variance(self):
        # Recursive bisection allocates inversely to cluster variance; with one
        # asset per cluster and a diagonal covariance the weights are the
        # normalised inverse variances, not the inverse volatilities.
        cov = np.diag([0.04, 0.01])
        w = hrp_weights(cov)
        expected = np.array([0.01, 0.04]) / 0.05
        np.testing.assert_allclose(w, expected, atol=1e-10)

    def test_hrp_sums_to_one_and_positive(self):
        rng = np.random.default_rng(4)
        a = rng.normal(0, 1, (30, 5))
        cov = np.cov(a, rowvar=False)
        w = hrp_weights(cov, "average")
        self.assertAlmostEqual(float(w.sum()), 1.0, places=12)
        self.assertTrue(np.all(w > 0))

    def test_rand_index(self):
        a = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(rand_index(a, a), 1.0)
        self.assertLess(rand_index(a, np.array([0, 1, 0, 1])), 1.0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            corr_distance(np.ones((2, 3)))
        with self.assertRaises(ValueError):
            hrp_weights(np.diag([0.0, 1.0]))
        with self.assertRaises(ValueError):
            linkage(np.zeros((1, 1)))


if __name__ == "__main__":
    unittest.main()
