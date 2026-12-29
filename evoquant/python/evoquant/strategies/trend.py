"""Causal daily-close indicators; signals are not fills."""
import numpy as np

def _prices(p):
    p=np.asarray(p,dtype=float)
    if p.ndim!=1 or not len(p) or not np.isfinite(p).all() or (p<=0).any():
        raise ValueError('positive finite one-dimensional prices required')
    return p

def sma(p,n):
    p=_prices(p)
    if not isinstance(n,int) or n<1: raise ValueError('positive integer window')
    out=np.full(len(p),np.nan)
    if n<=len(p): out[n-1:]=np.convolve(p,np.ones(n)/n,'valid')
    return out

def ema(p,alpha):
    p=_prices(p)
    if not 0<alpha<=1: raise ValueError('alpha in (0,1]')
    out=p.copy()
    for i in range(1,len(p)): out[i]=alpha*p[i]+(1-alpha)*out[i-1]
    return out

def crossover(p,fast,slow):
    if fast>=slow: raise ValueError('fast < slow required')
    return (sma(p,fast)>sma(p,slow)).astype(float)

def breakout(p,n):
    p=_prices(p)
    if not isinstance(n,int) or n<1: raise ValueError('positive integer window')
    out=np.zeros(len(p))
    for i in range(n,len(p)):
        out[i]=1 if p[i]>max(p[i-n:i]) else 0 if p[i]<min(p[i-n:i]) else out[i-1]
    return out

def evaluate(p,signal,cost=.001):
    """Signal at close t, fill at close t+1; long/cash only, zero cash yield."""
    p=_prices(p); s=np.asarray(signal,float)
    if s.shape!=p.shape or not np.isin(s,[0,1]).all() or not 0<=cost<1: raise ValueError('invalid signal or cost')
    w=np.ones(len(p)); position=0.; turnover=0.
    for i in range(1,len(p)):
        target=s[i-1]
        traded=abs(target-position)
        w[i]=w[i-1]*(1+position*(p[i]/p[i-1]-1))*(1-cost*traded)
        turnover+=traded; position=target
    return w,turnover


def regression_signal(p, n):
    """Rolling least-squares slope of log price; +1 above zero slope, else -1.

    The regression uses only the window ending at ``t`` (causal) and is computed
    with cumulative sums, so the whole series costs O(T) rather than O(nT).
    For a binary signal the sign of the slope and the sign of its t-statistic
    coincide, because the standard error is positive; the t-statistic is
    therefore informative only about the magnitude of the trend, not about its
    direction.
    """
    p = _prices(p)
    if not isinstance(n, int) or n < 3:
        raise ValueError("window of at least three observations required")
    if n > len(p):
        return np.full(len(p), np.nan)
    y = np.log(p)
    t = np.arange(len(p), dtype=float)
    cs_y = np.concatenate(([0.0], np.cumsum(y)))
    cs_iy = np.concatenate(([0.0], np.cumsum(t * y)))
    sxx = n * (n * n - 1) / 12.0
    xbar = (n - 1) / 2.0
    out = np.full(len(p), np.nan)
    for end in range(n - 1, len(p)):
        lo = end - n + 1
        sum_y = cs_y[end + 1] - cs_y[lo]
        sum_iy = cs_iy[end + 1] - cs_iy[lo]
        # Local index i = global index - lo, so centre the global index at lo.
        sxy = sum_iy - (lo + xbar) * sum_y
        out[end] = 1.0 if sxy > 0.0 else -1.0
    return out


def tsmom(returns, lookback):
    """Time-series momentum: sign of the cumulative return over ``lookback``."""
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or not np.all(np.isfinite(r)):
        raise ValueError("finite one-dimensional returns required")
    if not isinstance(lookback, int) or lookback < 1:
        raise ValueError("positive integer lookback required")
    out = np.full(len(r), np.nan)
    for i in range(lookback, len(r)):
        total = float(np.sum(r[i - lookback + 1:i + 1]))
        out[i] = 1.0 if total > 0 else -1.0
    return out


def ewma_vol(returns, halflife=60, ann=252):
    """Annualised EWMA volatility from daily returns.

    Uses the recursive variance ``var_t = lam var_{t-1} + (1-lam) r_t^2`` with
    ``lam = 0.5^{1/halflife}``. The first observation initialises the variance
    with its own square, so the first few estimates are unstable; callers
    should discard a burn-in period.
    """
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or not len(r) or not np.all(np.isfinite(r)):
        raise ValueError("finite one-dimensional returns required")
    if halflife <= 0 or ann <= 0:
        raise ValueError("positive halflife and annualisation required")
    lam = 0.5 ** (1.0 / halflife)
    var = np.empty(len(r))
    var[0] = r[0] ** 2
    for i in range(1, len(r)):
        var[i] = lam * var[i - 1] + (1.0 - lam) * r[i] ** 2
    return np.sqrt(var * ann)


def vol_target_weights(signal, sigma, target=0.10, max_leverage=3.0):
    """Position ``signal * target / sigma``, clipped to the leverage cap.

    Missing signals or volatilities produce a zero position rather than a
    carried-over one, so the function never trades on stale information.
    """
    s = np.asarray(signal, dtype=float)
    v = np.asarray(sigma, dtype=float)
    if s.shape != v.shape or s.ndim != 1:
        raise ValueError("matching one-dimensional signal and volatility")
    if target <= 0 or max_leverage <= 0:
        raise ValueError("positive target and leverage cap required")
    w = np.where(np.isfinite(s) & np.isfinite(v) & (v > 0),
                 s * target / np.where(v > 0, v, 1.0), 0.0)
    return np.clip(w, -max_leverage, max_leverage)


def backtest(returns, weights, cost_rate=0.0, ann=252):
    """Daily portfolio P&L from weights set at ``t`` and applied to ``t+1``.

    ``returns`` and ``weights`` are matching ``assets x days`` arrays. The cost
    is charged on the change in weights at the rebalancing date, including the
    initial position, and is expressed as a fraction of traded notional. The
    returned net series has ``days - 1`` observations.
    """
    r = np.asarray(returns, dtype=float)
    w = np.asarray(weights, dtype=float)
    if r.ndim != 2 or r.shape != w.shape:
        raise ValueError("matching assets x days arrays required")
    if cost_rate < 0 or not np.isfinite(cost_rate):
        raise ValueError("nonnegative finite cost rate required")
    previous = np.zeros(r.shape[0])
    gross = np.empty(r.shape[1] - 1)
    turnover = np.empty(r.shape[1] - 1)
    for t in range(r.shape[1] - 1):
        gross[t] = float(np.sum(w[:, t] * r[:, t + 1]))
        turnover[t] = float(np.sum(np.abs(w[:, t] - previous)))
        previous = w[:, t]
    net = gross - cost_rate * turnover
    return {"net": net, "gross": gross, "turnover": turnover}


def performance(returns, ann=252):
    """Annualised mean, volatility, Sharpe, skew, maximum drawdown and CAGR."""
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or r.size < 2 or not np.all(np.isfinite(r)):
        raise ValueError("finite return series of length at least two required")
    equity = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(equity)
    drawdown = equity / peak - 1.0
    mean = float(np.mean(r) * ann)
    vol = float(np.std(r, ddof=1) * np.sqrt(ann))
    from scipy.stats import skew
    return {"mean": mean, "vol": vol,
            "sharpe": mean / vol if vol > 0 else float("nan"),
            "skew": float(skew(r)), "max_drawdown": float(drawdown.min()),
            "cagr": float(equity[-1] ** (ann / r.size) - 1.0)}
