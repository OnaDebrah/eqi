"""Regression trees, random forests and gradient boosting, implemented from
scratch so that the chapter's claims can be checked against code that is small
enough to read.

Design notes
------------
* Splits are found on a pre-binned copy of the features (32 quantile bins by
  default). Binning makes the split search ``O(n p B)`` with vectorised
  accumulation instead of ``O(n p log n)`` sorts per node, which is what allows
  the experiments to run in seconds; it is also the histogram method used by the
  boosting libraries of the 2010s.
* The criterion is squared error. The impurity of a node is its variance, and a
  split's gain is the reduction in the weighted variance.
* Everything is deterministic given a seed; no global state is used.
* Trees can be exported to flat arrays for inference in another language; the
  C++ implementation in ``evoquant/cpp/include/evoquant/ml/trees.hpp`` consumes
  exactly that representation and is tested against it.
"""
from __future__ import annotations

import numpy as np

__all__ = ["RegressionTree", "RandomForest", "GradientBoosting",
           "bin_edges", "apply_bins", "spearman_ic", "decile_spread",
           "permutation_importance", "impurity_importance",
           "partial_dependence"]


# --------------------------------------------------------------------------- #
# Binning
# --------------------------------------------------------------------------- #
def bin_edges(X: np.ndarray, bins: int = 32) -> np.ndarray:
    """Quantile bin edges per feature, shape ``(bins + 1, p)``."""
    X = np.asarray(X, dtype=float)
    q = np.linspace(0.0, 1.0, bins + 1)
    edges = np.quantile(X, q, axis=0)
    # Make the edges strictly increasing so that a constant feature has one bin.
    for j in range(edges.shape[1]):
        col = edges[:, j]
        for i in range(1, col.size):
            if col[i] <= col[i - 1]:
                col[i] = np.nextafter(col[i - 1], np.inf)
    return edges


def apply_bins(X: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin indices in ``[0, bins)`` for every element of ``X``."""
    X = np.asarray(X, dtype=float)
    B = edges.shape[0] - 1
    out = np.empty(X.shape, dtype=np.int32)
    for j in range(X.shape[1]):
        idx = np.searchsorted(edges[1:-1, j], X[:, j], side="right")
        out[:, j] = np.clip(idx, 0, B - 1)
    return out


# --------------------------------------------------------------------------- #
# A single regression tree
# --------------------------------------------------------------------------- #
class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "value", "n")

    def __init__(self, value: float, n: int):
        self.feature = -1
        self.threshold = 0.0
        self.left = None
        self.right = None
        self.value = float(value)
        self.n = int(n)

    @property
    def is_leaf(self) -> bool:
        return self.feature < 0


class RegressionTree:
    """CART regression tree with histogram splits.

    Parameters
    ----------
    max_depth : int
        Maximum depth; ``1`` is a stump.
    min_samples_leaf : int
        Minimum number of observations in a leaf.
    max_features : int or None
        Features considered at each split; ``None`` means all of them.
    bins : int
        Number of quantile bins used for the split search.
    seed : int
        Seed for the feature subsampling.
    """

    def __init__(self, max_depth: int = 4, min_samples_leaf: int = 50,
                 max_features: int | None = None, bins: int = 32,
                 seed: int = 0):
        if max_depth < 0:
            raise ValueError("max_depth must be non-negative")
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be at least 1")
        if bins < 2:
            raise ValueError("bins must be at least 2")
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bins = bins
        self.seed = seed
        self.edges_: np.ndarray | None = None
        self.root_: _Node | None = None
        self.n_features_: int = 0
        self._importances: np.ndarray | None = None

    # -- fitting ---------------------------------------------------------- #
    def fit(self, X: np.ndarray, y: np.ndarray,
            edges: np.ndarray | None = None) -> "RegressionTree":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.size:
            raise ValueError("X is (n, p) and y is (n,) with matching n")
        if y.size < 2 * self.min_samples_leaf:
            raise ValueError("too few observations for the leaf size")
        self.n_features_ = X.shape[1]
        # The bin edges are computed once per ensemble and shared by its trees:
        # histogram binning is a property of the training set, not of a bootstrap
        # sample, and recomputing it per tree would dominate the runtime.
        self.edges_ = (bin_edges(X, self.bins) if edges is None
                       else np.asarray(edges, dtype=float))
        binned = apply_bins(X, self.edges_)
        self._importances = np.zeros(self.n_features_)
        rng = np.random.default_rng(self.seed)
        idx = np.arange(y.size)
        self.root_ = self._build(binned, y, idx, depth=0, rng=rng)
        return self

    def _build(self, binned: np.ndarray, y: np.ndarray, idx: np.ndarray,
               depth: int, rng) -> _Node:
        node = _Node(y[idx].mean(), idx.size)
        if depth >= self.max_depth or idx.size < 2 * self.min_samples_leaf:
            return node
        feature, bin_idx, gain = self._best_split(binned, y, idx, rng)
        if feature < 0 or gain <= 0.0:
            return node
        left_mask = binned[idx, feature] <= bin_idx
        left_idx, right_idx = idx[left_mask], idx[~left_mask]
        if (left_idx.size < self.min_samples_leaf
                or right_idx.size < self.min_samples_leaf):
            return node
        edges = self.edges_[:, feature]
        node.feature = feature
        # The prediction rule is x < edges[bin_idx + 1]; it is the exact
        # inverse of "bin <= bin_idx" because apply_bins uses side="right".
        node.threshold = float(edges[bin_idx + 1])
        self._importances[feature] += gain * idx.size
        node.left = self._build(binned, y, left_idx, depth + 1, rng)
        node.right = self._build(binned, y, right_idx, depth + 1, rng)
        return node

    def _best_split(self, binned: np.ndarray, y: np.ndarray,
                    idx: np.ndarray, rng) -> tuple[int, int, float]:
        """Best (feature, bin index, weighted SSE reduction) for this node."""
        p = self.n_features_
        consider = p if self.max_features is None else min(self.max_features, p)
        features = (np.arange(p) if consider == p
                    else rng.choice(p, size=consider, replace=False))
        ys = y[idx]
        n = idx.size
        total = float(ys.sum())
        parent = total * total / n
        best = (-1, -1, 0.0)
        for f in features:
            b = binned[idx, f]
            counts = np.bincount(b, minlength=self.bins).astype(float)
            sums = np.bincount(b, weights=ys, minlength=self.bins)
            n_left = np.cumsum(counts)[:-1]
            s_left = np.cumsum(sums)[:-1]
            n_right = n - n_left
            s_right = total - s_left
            valid = ((n_left >= self.min_samples_leaf)
                     & (n_right >= self.min_samples_leaf)
                     & (n_left > 0) & (n_right > 0))
            if not np.any(valid):
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                gain = (np.where(valid, s_left ** 2 / n_left, -np.inf)
                        + np.where(valid, s_right ** 2 / n_right, -np.inf)
                        - parent)
            b_idx = int(np.argmax(gain))
            if valid[b_idx] and gain[b_idx] > best[2]:
                best = (int(f), b_idx, float(gain[b_idx]))
        return best

    # -- prediction ------------------------------------------------------- #
    def _leaf(self, x: np.ndarray) -> float:
        node = self.root_
        while not node.is_leaf:
            node = node.left if x[node.feature] < node.threshold else node.right
        return node.value

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.root_ is None:
            raise RuntimeError("fit the tree before predicting")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[None, :]
        out = np.empty(X.shape[0])

        def walk(node: _Node, idx: np.ndarray) -> None:
            if idx.size == 0:
                return
            if node.is_leaf:
                out[idx] = node.value
                return
            mask = X[idx, node.feature] < node.threshold
            walk(node.left, idx[mask])
            walk(node.right, idx[~mask])

        walk(self.root_, np.arange(X.shape[0]))
        return out

    def apply(self, X: np.ndarray) -> np.ndarray:
        """Leaf index for each row, useful for diagnostics."""
        X = np.asarray(X, dtype=float)
        out = []
        for x in X:
            node = self.root_
            path = []
            while not node.is_leaf:
                left = x[node.feature] < node.threshold
                path.append(0 if left else 1)
                node = node.left if left else node.right
            out.append(tuple(path))
        return out

    @property
    def depth(self) -> int:
        def walk(node):
            if node is None or node.is_leaf:
                return 0
            return 1 + max(walk(node.left), walk(node.right))
        return walk(self.root_)

    @property
    def n_leaves(self) -> int:
        def walk(node):
            if node is None or node.is_leaf:
                return 1
            return walk(node.left) + walk(node.right)
        return walk(self.root_)

    def feature_importances(self) -> np.ndarray:
        if self._importances is None:
            raise RuntimeError("fit the tree first")
        total = self._importances.sum()
        return self._importances / total if total > 0 else self._importances

    # -- export for another language -------------------------------------- #
    def to_arrays(self) -> dict:
        """Flat node arrays: feature (-1 for a leaf), threshold, left, right,
        value. Children are indices into the arrays; -1 for a leaf's children."""
        feature, threshold, left, right, value = [], [], [], [], []

        def visit(node) -> int:
            i = len(feature)
            feature.append(node.feature)
            threshold.append(node.threshold)
            left.append(-1)
            right.append(-1)
            value.append(node.value)
            if not node.is_leaf:
                left[i] = visit(node.left)
                right[i] = visit(node.right)
            return i

        visit(self.root_)
        return {"feature": feature, "threshold": threshold, "left": left,
                "right": right, "value": value}


# --------------------------------------------------------------------------- #
# Random forest
# --------------------------------------------------------------------------- #
class RandomForest:
    """Bagged trees with per-node feature subsampling."""

    def __init__(self, n_trees: int = 100, max_depth: int = 6,
                 min_samples_leaf: int = 25, max_features: int | None = None,
                 bins: int = 32, seed: int = 0, bootstrap: bool = True):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bins = bins
        self.seed = seed
        self.bootstrap = bootstrap
        self.trees_: list[RegressionTree] = []
        self.oob_pred_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForest":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, p = X.shape
        rng = np.random.default_rng(self.seed)
        max_features = self.max_features or max(1, int(np.sqrt(p)))
        edges = bin_edges(X, self.bins)
        self.trees_ = []
        oob_sum = np.zeros(n)
        oob_count = np.zeros(n)
        for b in range(self.n_trees):
            if self.bootstrap:
                idx = rng.integers(0, n, size=n)
            else:
                idx = np.arange(n)
            tree = RegressionTree(max_depth=self.max_depth,
                                  min_samples_leaf=self.min_samples_leaf,
                                  max_features=max_features, bins=self.bins,
                                  seed=int(rng.integers(1 << 31)))
            tree.fit(X[idx], y[idx], edges=edges)
            self.trees_.append(tree)
            if self.bootstrap:
                mask = np.ones(n, dtype=bool)
                mask[np.unique(idx)] = False
                if mask.any():
                    oob_sum[mask] += tree.predict(X[mask])
                    oob_count[mask] += 1
        self.oob_pred_ = np.where(oob_count > 0, oob_sum / np.maximum(oob_count, 1),
                                  np.nan)
        return self

    def predict(self, X: np.ndarray, n_trees: int | None = None) -> np.ndarray:
        """Average the first ``n_trees`` trees, for a learning curve."""
        if not self.trees_:
            raise RuntimeError("fit the forest first")
        k = len(self.trees_) if n_trees is None else int(n_trees)
        if not 1 <= k <= len(self.trees_):
            raise ValueError("n_trees must lie between 1 and the fitted count")
        return np.mean([t.predict(X) for t in self.trees_[:k]], axis=0)

    @property
    def oob_prediction(self) -> np.ndarray:
        if self.oob_pred_ is None:
            raise RuntimeError("fit the forest first")
        return self.oob_pred_

    def feature_importances(self) -> np.ndarray:
        if not self.trees_:
            raise RuntimeError("fit the forest first")
        return np.mean([t.feature_importances() for t in self.trees_], axis=0)


# --------------------------------------------------------------------------- #
# Gradient boosting
# --------------------------------------------------------------------------- #
class GradientBoosting:
    """Squared-loss gradient boosting with shrinkage and optional subsampling."""

    def __init__(self, n_trees: int = 100, learning_rate: float = 0.05,
                 max_depth: int = 3, min_samples_leaf: int = 25,
                 subsample: float = 1.0, bins: int = 32, seed: int = 0):
        if not 0.0 < learning_rate <= 1.0:
            raise ValueError("learning_rate must lie in (0, 1]")
        if not 0.0 < subsample <= 1.0:
            raise ValueError("subsample must lie in (0, 1]")
        self.n_trees = n_trees
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.bins = bins
        self.seed = seed
        self.init_: float = 0.0
        self.trees_: list[RegressionTree] = []
        self.train_loss_: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoosting":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n = y.size
        rng = np.random.default_rng(self.seed)
        self.init_ = float(y.mean())
        edges = bin_edges(X, self.bins)
        pred = np.full(n, self.init_)
        self.trees_ = []
        self.train_loss_ = []
        for _ in range(self.n_trees):
            resid = y - pred
            if self.subsample < 1.0:
                idx = rng.choice(n, size=max(1, int(self.subsample * n)),
                                 replace=False)
            else:
                idx = np.arange(n)
            tree = RegressionTree(max_depth=self.max_depth,
                                  min_samples_leaf=self.min_samples_leaf,
                                  bins=self.bins,
                                  seed=int(rng.integers(1 << 31)))
            tree.fit(X[idx], resid[idx], edges=edges)
            pred += self.learning_rate * tree.predict(X)
            self.trees_.append(tree)
            self.train_loss_.append(float(np.mean((y - pred) ** 2)))
        return self

    def predict(self, X: np.ndarray, n_trees: int | None = None) -> np.ndarray:
        if not self.trees_:
            raise RuntimeError("fit the model first")
        k = len(self.trees_) if n_trees is None else n_trees
        pred = np.full(np.asarray(X).shape[0], self.init_)
        for tree in self.trees_[:k]:
            pred += self.learning_rate * tree.predict(X)
        return pred


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #
def impurity_importance(model, n_features: int) -> np.ndarray:
    """Normalised impurity importance from a fitted model."""
    return np.asarray(model.feature_importances()[:n_features], dtype=float)


def permutation_importance(model, X: np.ndarray, y: np.ndarray,
                           repeats: int = 5, seed: int = 0) -> np.ndarray:
    """Increase in MSE when a feature is shuffled, averaged over repeats."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    base = float(np.mean((y - model.predict(X)) ** 2))
    out = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        losses = []
        for _ in range(repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            losses.append(float(np.mean((y - model.predict(Xp)) ** 2)))
        out[j] = np.mean(losses) - base
    return out


def spearman_ic(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Rank correlation between a prediction and the realised value."""
    a = np.asarray(y_true, dtype=float)
    b = np.asarray(y_pred, dtype=float)
    if a.size != b.size or a.size < 3:
        raise ValueError("matching vectors of length >= 3 required")
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.sqrt((ra @ ra) * (rb @ rb))
    return float(ra @ rb / denom) if denom > 0 else 0.0


def decile_spread(y_true: np.ndarray, y_pred: np.ndarray, q: int = 10) -> float:
    """Mean ``y`` in the top score group minus the bottom one."""
    a = np.asarray(y_true, dtype=float)
    b = np.asarray(y_pred, dtype=float)
    if a.size != b.size or a.size < q:
        raise ValueError("need at least q observations")
    order = np.argsort(b)
    k = a.size // q
    low = a[order[:k]].mean()
    high = a[order[-k:]].mean()
    return float(high - low)


def partial_dependence(model, X: np.ndarray, feature: int,
                       grid: np.ndarray | None = None,
                       n_grid: int = 25) -> tuple[np.ndarray, np.ndarray]:
    """Average prediction as one feature is swept, with the rest held at their
    observed values. Returns (grid, mean prediction) with ``grid`` sorted."""
    X = np.asarray(X, dtype=float)
    if not 0 <= feature < X.shape[1]:
        raise ValueError("feature index out of range")
    if grid is None:
        grid = np.quantile(X[:, feature], np.linspace(0.02, 0.98, n_grid))
    grid = np.sort(np.asarray(grid, dtype=float))
    out = np.empty(grid.size)
    Xp = X.copy()
    for k, v in enumerate(grid):
        Xp[:, feature] = v
        out[k] = float(np.mean(model.predict(Xp)))
    return grid, out
