"""Reference algorithms for diagonal convex quadratic programs on the unit simplex."""
import numpy as np


def simplex_projection(values):
    """Euclidean projection onto nonnegative weights summing to one."""
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or not v.size or not np.isfinite(v).all():
        raise ValueError("expected a nonempty finite vector")
    # Translation leaves the projection invariant. Values over one below
    # the maximum cannot be active on a simplex of total mass one.
    with np.errstate(over="ignore"):
        centered = np.maximum(v - v.max(), -1.)
    ordered = np.sort(centered)[::-1]
    threshold = (ordered.cumsum()-1) / np.arange(1, v.size+1)
    active = np.flatnonzero(ordered > threshold)
    return np.maximum(centered-threshold[active[-1]], 0.)


def simplex_quadratic(curvature, reward, method="projected", tolerance=1e-8, limit=2000):
    """Return feasible weights and the linearization gap from start through exit."""
    d, b = np.asarray(curvature, dtype=float), np.asarray(reward, dtype=float)
    if d.ndim != 1 or d.shape != b.shape or not d.size or not np.isfinite(b).all():
        raise ValueError("expected matching finite vectors")
    if not np.isfinite(d).all() or np.any(d <= 0):
        raise ValueError("curvatures must be finite and positive")
    if method not in ("projected", "admm") or not np.isfinite(tolerance) or tolerance < 0 or limit < 0:
        raise ValueError("invalid iteration settings")
    z = np.full(d.size, 1/d.size)
    u = np.zeros_like(z)
    gaps = []
    step = 1/d.max()
    for iteration in range(limit+1):
        gradient = d*z - b
        gap = float(gradient @ z - gradient.min())
        gaps.append(gap)
        if gap <= tolerance or iteration == limit:
            break
        if method == "projected":
            z = simplex_projection(z-step*gradient)
        else:
            x = (b+z-u)/(d+1)
            z = simplex_projection(x+u)
            u += x-z
    return z, gaps
