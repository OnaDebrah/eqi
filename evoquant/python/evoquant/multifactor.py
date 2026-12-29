"""Small, auditable multifactor construction and attribution kernels."""
import numpy as np
from numpy.typing import ArrayLike, NDArray


def six_portfolio_factors(returns: ArrayLike) -> tuple[float, float]:
    """Return size and high-minus-low spreads from six finite returns.

    Order: small low, small neutral, small high, big low, big neutral,
    big high. All legs use the same return units. No missing-leg imputation.
    """
    r = np.asarray(returns, dtype=float)
    if r.shape != (6,) or not np.isfinite(r).all():
        raise ValueError("expected six finite portfolio returns")
    return float(r[:3].mean()-r[3:].mean()), float((r[2]+r[5]-r[0]-r[3])/2)


def value_weighted_return(returns: ArrayLike, lagged_caps: ArrayLike) -> float:
    """One-period return using strictly positive, already lagged capitalizations.

    Inputs are aligned nonempty vectors. Availability and lagging are caller
    obligations; this kernel cannot infer economic timestamps from arrays.
    """
    r, cap = np.asarray(returns, dtype=float), np.asarray(lagged_caps, dtype=float)
    if (r.ndim != 1 or not r.size or cap.shape != r.shape
            or not np.isfinite(r).all() or not np.isfinite(cap).all()
            or np.any(cap <= 0)):
        raise ValueError("expected aligned finite returns and positive lagged caps")
    scaled = cap / cap.max()
    return float((scaled/scaled.sum()) @ r)


def attributed_returns(alpha: ArrayLike, beta: ArrayLike,
                       factors: ArrayLike) -> NDArray[np.float64]:
    """T by N contemporaneous fitted excess returns; beta is N by K.

    A realized factor row is not a forecast-time information set.
    """
    a, b, f = (np.asarray(x, dtype=float) for x in (alpha, beta, factors))
    if (b.ndim != 2 or f.ndim != 2 or a.shape != (b.shape[0],)
            or f.shape[1] != b.shape[1] or not a.size
            or not all(np.isfinite(x).all() for x in (a, b, f))):
        raise ValueError("incompatible finite attribution arrays")
    return a + f @ b.T
