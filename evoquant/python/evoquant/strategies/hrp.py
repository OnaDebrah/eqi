"""Hierarchical risk parity: correlation distances, agglomerative clustering,
quasi-diagonalisation and recursive bisection allocation.

The distance is ``d_ij = sqrt((1 - rho_ij) / 2)``, which maps a correlation of
one to zero distance and a correlation of minus one to one. Clustering is
agglomerative with single, average or complete linkage. The allocation is the
recursive bisection of Lopez de Prado (2016): split the ordered list in half,
compute each half's inverse-volatility variance, and allocate inversely to it.
"""
import numpy as np

__all__ = ["corr_distance", "linkage", "leaf_order", "hrp_weights",
           "inverse_vol_weights", "cluster_labels", "rand_index"]


def corr_distance(corr):
    """Correlation distance matrix ``sqrt((1 - rho) / 2)`` with zero diagonal."""
    c = np.asarray(corr, dtype=float)
    if c.ndim != 2 or c.shape[0] != c.shape[1]:
        raise ValueError("square correlation matrix required")
    if np.any(np.abs(c) > 1.0 + 1e-9):
        raise ValueError("correlations must lie in [-1, 1]")
    c = np.clip(c, -1.0, 1.0)
    d = np.sqrt(np.maximum((1.0 - c) / 2.0, 0.0))
    np.fill_diagonal(d, 0.0)
    return d


def _cluster_distance(d, a, b, method):
    vals = d[np.ix_(a, b)]
    if method == "single":
        return float(vals.min())
    if method == "complete":
        return float(vals.max())
    if method == "average":
        return float(vals.mean())
    raise ValueError("linkage must be single, average or complete")


def linkage(dist, method="single"):
    """Agglomerative clustering; returns merges ``(left, right, height, size)``.

    Cluster ids start at ``n`` for the first merge and increase. The returned
    tree is a list of tuples in merge order.
    """
    d = np.asarray(dist, dtype=float)
    n = d.shape[0]
    if d.shape != (n, n) or n < 2:
        raise ValueError("square distance matrix of dimension >= 2 required")
    clusters = {i: [i] for i in range(n)}
    next_id = n
    merges = []
    while len(clusters) > 1:
        keys = sorted(clusters)
        best = None
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                value = _cluster_distance(d, clusters[a], clusters[b], method)
                if best is None or value < best[0]:
                    best = (value, a, b)
        height, a, b = best
        merged = clusters[a] + clusters[b]
        merges.append((a, b, height, len(merged)))
        del clusters[a], clusters[b]
        clusters[next_id] = merged
        next_id += 1
    return merges


def leaf_order(merges, n):
    """Quasi-diagonal leaf order from a merge tree."""
    if n < 2 or not merges:
        return list(range(n))
    children = {}
    for new_id, (a, b, _, _) in enumerate(merges, start=n):
        children[new_id] = (a, b)
    root = n + len(merges) - 1

    def visit(node):
        if node < n:
            return [node]
        a, b = children[node]
        return visit(a) + visit(b)

    return visit(root)


def inverse_vol_weights(cov):
    v = np.sqrt(np.diag(np.asarray(cov, dtype=float)))
    if np.any(v <= 0):
        raise ValueError("positive variances required")
    w = 1.0 / v
    return w / w.sum()


def _cluster_var(cov, idx):
    sub = cov[np.ix_(idx, idx)]
    w = inverse_vol_weights(sub)
    return float(w @ sub @ w)


def hrp_weights(cov, method="single"):
    """Recursive-bisection weights from a covariance matrix."""
    cov = np.asarray(cov, dtype=float)
    n = cov.shape[0]
    if cov.shape != (n, n) or n < 2:
        raise ValueError("square covariance of dimension >= 2 required")
    vol = np.sqrt(np.diag(cov))
    if np.any(vol <= 0):
        raise ValueError("positive variances required")
    corr = cov / np.outer(vol, vol)
    np.fill_diagonal(corr, 1.0)
    order = leaf_order(linkage(corr_distance(corr), method), n)
    weights = np.ones(n)
    items = list(order)
    queue = [items]
    while queue:
        idx = queue.pop(0)
        if len(idx) < 2:
            continue
        split = len(idx) // 2
        left, right = idx[:split], idx[split:]
        var_l = _cluster_var(cov, left)
        var_r = _cluster_var(cov, right)
        alpha = 1.0 - var_l / (var_l + var_r)
        weights[left] *= alpha
        weights[right] *= 1.0 - alpha
        queue.append(left)
        queue.append(right)
    return weights / weights.sum()


def cluster_labels(merges, n, n_clusters):
    """Cut the merge tree into ``n_clusters`` clusters and return labels."""
    if n_clusters < 1 or n_clusters > n:
        raise ValueError("1 <= n_clusters <= n required")
    parent = list(range(n + len(merges)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    for new_id, (a, b, _, _) in enumerate(merges, start=n):
        union(new_id, a)
        union(new_id, b)
    # Keep the last (n - n_clusters) merges un-done by unioning only the first
    # merges that produce the requested number of groups.
    parent = list(range(n + len(merges)))
    for new_id, (a, b, _, _) in enumerate(merges[:n - n_clusters], start=n):
        union(new_id, a)
        union(new_id, b)
    roots = [find(i) for i in range(n)]
    mapping = {r: k for k, r in enumerate(sorted(set(roots)))}
    return np.array([mapping[r] for r in roots])


def rand_index(labels_true, labels_pred):
    """Rand index: fraction of pairs on which two labellings agree."""
    a = np.asarray(labels_true)
    b = np.asarray(labels_pred)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("matching one-dimensional label vectors required")
    n = a.size
    if n < 2:
        return 1.0
    agree = 0
    total = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += 1
            agree += int((a[i] == a[j]) == (b[i] == b[j]))
    return agree / total
