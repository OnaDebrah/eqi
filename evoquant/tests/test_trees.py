import math
import unittest

import numpy as np

from evoquant.ml.trees import (GradientBoosting, RandomForest, RegressionTree,
                               apply_bins, bin_edges, decile_spread,
                               permutation_importance, spearman_ic)


def step_problem(n=600, seed=0, noise=0.0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-3, 3, size=n)
    y = np.where(x > 0.5, 2.0, -1.0) + rng.standard_normal(n) * noise
    return x[:, None], y


class TreeTests(unittest.TestCase):
    def test_a_stump_solves_a_two_level_target(self):
        X, y = step_problem()
        tree = RegressionTree(max_depth=1, min_samples_leaf=10).fit(X, y)
        pred = tree.predict(X)
        self.assertEqual(tree.n_leaves, 2)
        # The split lands near the true threshold of 0.5.
        self.assertLess(abs(tree.root_.threshold - 0.5), 0.35)
        self.assertLess(np.mean((y - pred) ** 2), 0.15)

    def test_depth_controls_the_fit(self):
        rng = np.random.default_rng(1)
        X = rng.standard_normal((400, 2))
        y = np.sin(3 * X[:, 0]) + rng.standard_normal(400) * 0.1
        shallow = RegressionTree(max_depth=1, min_samples_leaf=20).fit(X, y)
        deep = RegressionTree(max_depth=6, min_samples_leaf=20).fit(X, y)
        mse = lambda t: float(np.mean((y - t.predict(X)) ** 2))
        self.assertGreater(mse(shallow), mse(deep))
        self.assertLessEqual(deep.depth, 6)
        self.assertGreater(deep.n_leaves, shallow.n_leaves)

    def test_min_samples_leaf_is_respected(self):
        X, y = step_problem(n=300)
        tree = RegressionTree(max_depth=5, min_samples_leaf=40).fit(X, y)
        counts = {}
        for x in X:
            node = tree.root_
            while not node.is_leaf:
                node = node.left if x[0] < node.threshold else node.right
            counts[id(node)] = counts.get(id(node), 0) + 1
        self.assertGreaterEqual(min(counts.values()), 40)

    def test_constant_target_gives_no_split(self):
        X, _ = step_problem(n=200)
        y = np.full(200, 3.0)
        tree = RegressionTree(max_depth=4, min_samples_leaf=10).fit(X, y)
        self.assertEqual(tree.n_leaves, 1)
        np.testing.assert_allclose(tree.predict(X), 3.0)

    def test_determinism(self):
        X, y = step_problem(n=500, noise=0.1, seed=2)
        a = RegressionTree(max_depth=3, min_samples_leaf=20, seed=7).fit(X, y)
        b = RegressionTree(max_depth=3, min_samples_leaf=20, seed=7).fit(X, y)
        np.testing.assert_array_equal(a.predict(X), b.predict(X))

    def test_importances_sum_to_one_and_rank_the_signal(self):
        rng = np.random.default_rng(3)
        X = rng.standard_normal((800, 4))
        y = 3.0 * (X[:, 0] > 0) + rng.standard_normal(800) * 0.2
        tree = RegressionTree(max_depth=4, min_samples_leaf=20).fit(X, y)
        imp = tree.feature_importances()
        self.assertAlmostEqual(float(imp.sum()), 1.0, places=10)
        self.assertEqual(int(np.argmax(imp)), 0)
        self.assertGreater(imp[0], 0.9)

    def test_exported_arrays_are_consistent(self):
        X, y = step_problem(n=400, noise=0.05, seed=4)
        tree = RegressionTree(max_depth=3, min_samples_leaf=15).fit(X, y)
        arrays = tree.to_arrays()
        self.assertEqual(len(arrays["feature"]), len(arrays["value"]))
        # Walk the exported structure manually and compare with predict().
        def leaf_value(i, x):
            while arrays["feature"][i] >= 0:
                i = (arrays["left"][i] if x[arrays["feature"][i]] < arrays["threshold"][i]
                     else arrays["right"][i])
            return arrays["value"][i]
        expected = np.array([leaf_value(0, x) for x in X])
        np.testing.assert_array_equal(tree.predict(X), expected)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            RegressionTree(max_depth=-1)
        with self.assertRaises(ValueError):
            RegressionTree(min_samples_leaf=0)
        with self.assertRaises(ValueError):
            RegressionTree(bins=1)
        X, y = step_problem(n=40)
        with self.assertRaises(ValueError):
            RegressionTree(min_samples_leaf=30).fit(X, y)     # 40 < 2*30
        with self.assertRaises(ValueError):
            RegressionTree().fit(X, y[:-1])
        with self.assertRaises(RuntimeError):
            RegressionTree().predict(X)


class BinningTests(unittest.TestCase):
    def test_bins_are_monotone_and_bounded(self):
        rng = np.random.default_rng(5)
        X = rng.standard_normal((500, 3))
        edges = bin_edges(X, 16)
        self.assertEqual(edges.shape, (17, 3))
        self.assertTrue(np.all(np.diff(edges, axis=0) > 0))
        b = apply_bins(X, edges)
        self.assertTrue(np.all(b >= 0) and np.all(b < 16))

    def test_a_constant_feature_gets_one_bin(self):
        X = np.column_stack([np.ones(100), np.arange(100.0)])
        edges = bin_edges(X, 8)
        b = apply_bins(X, edges)
        self.assertEqual(len(np.unique(b[:, 0])), 1)

    def test_bin_edges_are_the_quantiles(self):
        X = np.arange(100.0)[:, None]
        edges = bin_edges(X, 4)
        np.testing.assert_allclose(edges[1:-1, 0], [25.0, 50.0, 75.0], atol=1.0)


class EnsembleTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.X = rng.standard_normal((600, 5))
        self.y = (2.0 * (self.X[:, 0] > 0) + 0.8 * self.X[:, 1]
                  + rng.standard_normal(600) * 0.3)

    def test_averaging_smooths_the_prediction(self):
        """The forest's variance reduction shows up as a smoother fit."""
        Xtr, ytr = self.X[:400], self.y[:400]
        tree = RegressionTree(max_depth=6, min_samples_leaf=15).fit(Xtr, ytr)
        forest = RandomForest(n_trees=25, max_depth=6, min_samples_leaf=15,
                              seed=1).fit(Xtr, ytr)
        grid = np.zeros((200, 5))
        grid[:, 0] = np.linspace(-2.5, 2.5, 200)
        rough_tree = float(np.sum(np.abs(np.diff(tree.predict(grid)))))
        rough_forest = float(np.sum(np.abs(np.diff(forest.predict(grid)))))
        self.assertLess(rough_forest, rough_tree)

    def test_forest_prefix_prediction_matches_manual_average(self):
        forest = RandomForest(n_trees=10, max_depth=3, min_samples_leaf=20,
                              seed=2).fit(self.X, self.y)
        manual = np.mean([t.predict(self.X) for t in forest.trees_[:4]], axis=0)
        np.testing.assert_allclose(forest.predict(self.X, n_trees=4), manual)
        with self.assertRaises(ValueError):
            forest.predict(self.X, n_trees=0)

    def test_oob_prediction_covers_the_training_set(self):
        forest = RandomForest(n_trees=30, max_depth=4, min_samples_leaf=10,
                              seed=3).fit(self.X, self.y)
        oob = forest.oob_prediction
        self.assertLess(np.isnan(oob).mean(), 0.05)
        mse = np.nanmean((self.y - oob) ** 2)
        self.assertLess(mse, np.var(self.y))

    def test_boosting_reduces_the_training_loss_monotonically(self):
        gb = GradientBoosting(n_trees=40, learning_rate=0.1, max_depth=2,
                              min_samples_leaf=10, seed=4).fit(self.X, self.y)
        losses = gb.train_loss_
        self.assertEqual(len(losses), 40)
        self.assertLess(losses[-1], losses[0])
        self.assertTrue(all(b <= a + 1e-9 for a, b in zip(losses, losses[1:])))

    def test_boosting_beats_the_mean(self):
        gb = GradientBoosting(n_trees=60, learning_rate=0.1, max_depth=3,
                              min_samples_leaf=10, seed=5).fit(self.X, self.y)
        pred = gb.predict(self.X)
        self.assertLess(np.mean((self.y - pred) ** 2), np.var(self.y) * 0.5)

    def test_shrinkage_needs_more_trees(self):
        fast = GradientBoosting(n_trees=5, learning_rate=1.0, max_depth=2,
                                min_samples_leaf=10, seed=6).fit(self.X, self.y)
        slow = GradientBoosting(n_trees=5, learning_rate=0.01, max_depth=2,
                                min_samples_leaf=10, seed=6).fit(self.X, self.y)
        mse = lambda m: float(np.mean((self.y - m.predict(self.X)) ** 2))
        self.assertLess(mse(fast), mse(slow))     # the same trees, less shrinkage

    def test_rejects_bad_hyperparameters(self):
        with self.assertRaises(ValueError):
            GradientBoosting(learning_rate=0.0)
        with self.assertRaises(ValueError):
            GradientBoosting(learning_rate=1.5)
        with self.assertRaises(ValueError):
            GradientBoosting(subsample=0.0)
        with self.assertRaises(RuntimeError):
            RandomForest().predict(self.X)


class DiagnosticsTests(unittest.TestCase):
    def test_spearman_ic_is_rank_based(self):
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertAlmostEqual(spearman_ic(a, a), 1.0)
        self.assertAlmostEqual(spearman_ic(a, -a), -1.0)
        # A monotone transform leaves the rank correlation unchanged.
        self.assertAlmostEqual(spearman_ic(a, np.exp(a)), 1.0)

    def test_decile_spread_isolates_the_extremes(self):
        y = np.arange(100.0)
        self.assertAlmostEqual(decile_spread(y, y), 90.0)

    def test_permutation_importance_finds_the_informative_feature(self):
        rng = np.random.default_rng(21)
        X = rng.standard_normal((500, 3))
        y = 3.0 * (X[:, 0] > 0) + 0.1 * rng.standard_normal(500)
        tree = RegressionTree(max_depth=4, min_samples_leaf=20).fit(X[:350], y[:350])
        perm = permutation_importance(tree, X[350:], y[350:], repeats=3, seed=1)
        self.assertEqual(int(np.argmax(perm)), 0)
        self.assertGreater(perm[0], 0.5)
        self.assertLess(abs(perm[2]), 0.05)

    def test_diagnostics_reject_bad_input(self):
        with self.assertRaises(ValueError):
            spearman_ic(np.ones(2), np.ones(2))
        with self.assertRaises(ValueError):
            decile_spread(np.ones(5), np.ones(5), q=10)


if __name__ == "__main__":
    unittest.main()
