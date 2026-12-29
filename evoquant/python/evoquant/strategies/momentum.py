"""Cross-sectional and time-series momentum on a monthly panel.

Conventions:

* ``R`` is an ``assets x months`` matrix of simple monthly returns.
* A score at month ``t`` uses only months up to ``t`` and skips the ``skip``
  most recent months to avoid the short-term reversal.
* Weights are dollar-neutral for the cross-sectional portfolios: equal positive
  weight on the top quantile and equal negative weight on the bottom, with gross
  exposure two by construction.
* Portfolio accounting applies weights set at ``t`` to returns of ``t+1`` and
  charges a proportional cost on the change in weights.
"""
import numpy as np

__all__ = [
    "xs_scores", "ts_scores", "quantile_weights", "residual_scores",
    "portfolio", "summary", "scale_constant_vol", "bear_scale",
]


def _check(R):
    r = np.asarray(R, dtype=float)
    if r.ndim != 2 or not np.all(np.isfinite(r)):
        raise ValueError("finite assets x months matrix required")
    return r


def xs_scores(R, lookback=12, skip=1):
    """Cumulative return over ``lookback`` months ending ``skip`` months ago.

    ``M_{i,t} = prod_{j=skip+1}^{skip+lookback} (1 + R_{i,t-j}) - 1``.
    Columns before the first full window are NaN.
    """
    r = _check(R)
    if lookback < 1 or skip < 0:
        raise ValueError("positive lookback and nonnegative skip required")
    n, m = r.shape
    out = np.full((n, m), np.nan)
    for t in range(lookback + skip, m):
        window = r[:, t - lookback - skip + 1:t - skip + 1]
        out[:, t] = np.prod(1.0 + window, axis=1) - 1.0
    return out


def ts_scores(R, lookback=12):
    """Time-series momentum: sign of the asset's own cumulative return."""
    r = _check(R)
    if lookback < 1:
        raise ValueError("positive lookback required")
    n, m = r.shape
    out = np.full((n, m), np.nan)
    for t in range(lookback, m):
        window = r[:, t - lookback + 1:t + 1]
        out[:, t] = np.where(np.prod(1.0 + window, axis=1) - 1.0 > 0, 1.0, -1.0)
    return out


def quantile_weights(scores, n_quantiles=5):
    """Dollar-neutral weights: long the top quantile, short the bottom.

    Assets with a NaN score receive zero weight. The number of names per
    quantile is ``n // n_quantiles``; the weights are equal inside each leg, so
    the gross exposure is two before any scaling.
    """
    s = np.asarray(scores, dtype=float)
    if s.ndim != 2:
        raise ValueError("scores must be assets x months")
    if n_quantiles < 2:
        raise ValueError("at least two quantiles required")
    n, m = s.shape
    k = n // n_quantiles
    w = np.zeros((n, m))
    for t in range(m):
        column = s[:, t]
        valid = np.where(np.isfinite(column))[0]
        if valid.size < 2 * k:
            continue
        order = valid[np.argsort(column[valid])]
        w[order[:k], t] = -1.0 / k
        w[order[-k:], t] = 1.0 / k
    return w


def residual_scores(R, market, lookback=12, skip=1, window=36):
    """Momentum in the residual of a rolling market regression.

    For each asset and month, a market beta is estimated on the trailing
    ``window`` months, the residual return is formed, and the residual returns
    are cumulated over ``lookback`` months skipping the most recent ``skip``.
    This removes the part of past performance that is market beta, which is the
    component most exposed to a market rebound.
    """
    r = _check(R)
    mkt = np.asarray(market, dtype=float)
    if mkt.ndim != 1 or mkt.size != r.shape[1] or not np.all(np.isfinite(mkt)):
        raise ValueError("matching finite market return series required")
    if window < 3 or lookback < 1:
        raise ValueError("window >= 3 and positive lookback required")
    n, m = r.shape
    resid = np.full((n, m), np.nan)
    for t in range(window, m):
        x = mkt[t - window:t]
        xc = x - x.mean()
        sxx = float(np.sum(xc * xc))
        if sxx <= 0:
            continue
        y = r[:, t - window:t]
        beta = (y - y.mean(axis=1, keepdims=True)) @ xc / sxx
        alpha = y.mean(axis=1) - beta * x.mean()
        resid[:, t] = r[:, t] - alpha - beta * mkt[t]
    out = np.full((n, m), np.nan)
    for t in range(window + lookback + skip, m):
        window_slice = resid[:, t - lookback - skip + 1:t - skip + 1]
        out[:, t] = np.prod(1.0 + window_slice, axis=1) - 1.0
    return out


def portfolio(weights, R, cost_rate=0.0):
    """Monthly portfolio returns with weights at ``t`` applied to ``t+1``."""
    w = np.asarray(weights, dtype=float)
    r = _check(R)
    if w.shape != r.shape:
        raise ValueError("matching weights and returns required")
    if cost_rate < 0 or not np.isfinite(cost_rate):
        raise ValueError("nonnegative finite cost rate required")
    previous = np.zeros(r.shape[0])
    gross = np.empty(r.shape[1] - 1)
    turnover = np.empty(r.shape[1] - 1)
    for t in range(r.shape[1] - 1):
        gross[t] = float(np.sum(w[:, t] * r[:, t + 1]))
        turnover[t] = float(np.sum(np.abs(w[:, t] - previous)))
        previous = w[:, t]
    return {"net": gross - cost_rate * turnover, "gross": gross,
            "turnover": turnover}


def summary(returns, ann=12):
    """Annualised mean, volatility, Sharpe, skew, maximum drawdown and worst month."""
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or r.size < 2 or not np.all(np.isfinite(r)):
        raise ValueError("finite series of length at least two required")
    equity = np.cumprod(1.0 + r)
    drawdown = equity / np.maximum.accumulate(equity) - 1.0
    from scipy.stats import skew
    mean = float(np.mean(r) * ann)
    vol = float(np.std(r, ddof=1) * np.sqrt(ann))
    return {"mean": mean, "vol": vol,
            "sharpe": mean / vol if vol > 0 else float("nan"),
            "skew": float(skew(r)), "max_drawdown": float(drawdown.min()),
            "worst": float(r.min()), "cagr": float(equity[-1] ** (ann / r.size) - 1.0)}


def scale_constant_vol(weights, R, target=0.10, lookback=6, ann=12,
                       max_scale=1.0):
    """Scale each column by ``target / trailing annualised volatility``.

    The trailing volatility is computed from the strategy's own gross returns
    up to the previous month, so the scale is causal. The scale is capped at
    ``max_scale``; no leverage above the base weights is added.
    """
    w = np.asarray(weights, dtype=float)
    r = _check(R)
    if w.shape != r.shape or lookback < 2:
        raise ValueError("matching weights and lookback >= 2 required")
    base = portfolio(w, r, 0.0)["gross"]
    out = w.copy()
    for t in range(lookback, r.shape[1] - 1):
        hist = base[max(0, t - lookback):t]
        if hist.size < 2:
            continue
        vol = float(np.std(hist, ddof=1) * np.sqrt(ann))
        if vol > 0:
            out[:, t] *= min(max_scale, target / vol)
    return out


def bear_scale(weights, market, lookback=24, factor=0.5):
    """Halve exposure when the trailing market return is negative.

    A deliberately simple version of the bear-market conditioning used in the
    crash literature: it is a scenario device, not a reproduction of any
    published dynamic strategy.
    """
    w = np.asarray(weights, dtype=float)
    mkt = np.asarray(market, dtype=float)
    if w.shape[1] != mkt.size:
        raise ValueError("weights and market must share the month axis")
    out = w.copy()
    for t in range(lookback, mkt.size):
        trailing = np.prod(1.0 + mkt[t - lookback:t]) - 1.0
        if trailing < 0:
            out[:, t] *= factor
    return out
