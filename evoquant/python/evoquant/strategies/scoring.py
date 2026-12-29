"""Cross-sectional factor scoring: winsorisation, standardisation, composites
and sector-neutral scores.

Conventions: ``X`` is an ``assets x months`` matrix of a characteristic; every
operation is cross-sectional, applied independently to each column. A score is
a standardised characteristic with a stated sign, so that a high score always
means "expected to outperform" under the hypothesis being tested.
"""
import numpy as np

__all__ = ["winsorize", "zscore_panel", "composite", "sector_neutral",
           "turnover"]


def winsorize(x, lower=0.01, upper=0.99):
    """Clip each column at its cross-sectional quantiles."""
    a = np.asarray(x, dtype=float)
    if a.ndim != 2:
        raise ValueError("assets x months matrix required")
    if not (0 <= lower < upper <= 1):
        raise ValueError("quantiles must satisfy 0 <= lower < upper <= 1")
    out = a.copy()
    for t in range(a.shape[1]):
        col = a[:, t]
        valid = np.isfinite(col)
        if valid.sum() < 3:
            continue
        lo, hi = np.quantile(col[valid], [lower, upper])
        out[valid, t] = np.clip(col[valid], lo, hi)
    return out


def zscore_panel(x, clip=3.0, winsor=(0.01, 0.99)):
    """Cross-sectional z-score per column, after winsorisation and clipping."""
    a = np.asarray(x, dtype=float)
    if a.ndim != 2:
        raise ValueError("assets x months matrix required")
    if clip <= 0:
        raise ValueError("positive clipping value required")
    b = winsorize(a, *winsor)
    out = np.full_like(b, np.nan)
    for t in range(b.shape[1]):
        col = b[:, t]
        valid = np.isfinite(col)
        if valid.sum() < 3:
            continue
        sd = float(np.std(col[valid]))
        if sd > 0:
            z = (col[valid] - col[valid].mean()) / sd
            out[valid, t] = np.clip(z, -clip, clip)
    return out


def composite(panels, weights=None):
    """Weighted sum of standardised characteristic panels.

    ``panels`` is a sequence of matrices in the same orientation; ``weights``
    defaults to equal weights. Signs must already be aligned so that a high
    score means expected outperformance.
    """
    mats = [zscore_panel(p) for p in panels]
    if not mats:
        raise ValueError("at least one panel required")
    shape = mats[0].shape
    if any(m.shape != shape for m in mats):
        raise ValueError("all panels must share a shape")
    if weights is None:
        w = np.full(len(mats), 1.0 / len(mats))
    else:
        w = np.asarray(weights, dtype=float)
        if w.shape != (len(mats),) or not np.all(np.isfinite(w)):
            raise ValueError("one finite weight per panel required")
    total = np.zeros(shape)
    count = np.zeros(shape)
    for weight, mat in zip(w, mats):
        total += weight * np.nan_to_num(mat, nan=0.0)
        count += np.isfinite(mat)
    with np.errstate(invalid="ignore"):
        return np.where(count > 0, total, np.nan)


def sector_neutral(scores, sectors):
    """Subtract each sector's cross-sectional mean from the scores.

    ``sectors`` is an integer array of length equal to the number of assets.
    The operation removes a sector's average score, so the ranking is within
    sector rather than across the whole market.
    """
    s = np.asarray(scores, dtype=float)
    g = np.asarray(sectors)
    if s.ndim != 2 or g.ndim != 1 or g.size != s.shape[0]:
        raise ValueError("scores must be assets x months and sectors asset-length")
    out = s.copy()
    for sector in np.unique(g):
        rows = g == sector
        for t in range(s.shape[1]):
            col = s[rows, t]
            valid = np.isfinite(col)
            if valid.sum() == 0:
                continue
            out[np.where(rows)[0][valid], t] = col[valid] - col[valid].mean()
    return out


def turnover(weights):
    """Mean daily (or monthly) sum of absolute weight changes, first date flat."""
    w = np.asarray(weights, dtype=float)
    if w.ndim != 2:
        raise ValueError("assets x periods weights required")
    if w.shape[1] < 2:
        return 0.0
    changes = np.abs(np.diff(w, axis=1))
    return float(np.mean(np.sum(changes, axis=0)))
