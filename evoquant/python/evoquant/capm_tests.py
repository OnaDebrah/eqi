"""Dated two-pass pricing test and paired forecast losses."""
import numpy as np
from .capm import market_fit


def two_pass(market, excess, window):
    """Pricing and loss rows, one per target after the first window.

    Pricing columns: intercept, price of beta, price minus market.
    Loss columns: zero forecast, own trailing mean, beta forecast.
    """
    x, y = np.asarray(market, dtype=float), np.asarray(excess, dtype=float)
    if (x.ndim != 1 or y.ndim != 2 or len(x) != len(y) or y.shape[1] < 3
            or not 2 <= window < len(x)):
        raise ValueError("expected aligned series and at least three assets")
    pricing, losses = [], []
    for t in range(window, len(x)):
        past_x, past_y = x[t-window:t], y[t-window:t]
        beta = market_fit(past_x, past_y)[1]
        intercept, price = market_fit(beta, y[t])
        pricing.append([intercept, price, price-x[t]])
        forecasts = [0*beta, past_y.mean(axis=0), beta*past_x.mean()]
        losses.append([np.mean((y[t]-f)**2) for f in forecasts])
    return np.array(pricing), np.array(losses)


def mean_and_error(values, lags=5):
    """Average of a monthly series and its autocorrelation-robust error."""
    g = np.asarray(values, dtype=float)
    if g.ndim != 1 or not 0 <= lags < len(g) or not np.isfinite(g).all():
        raise ValueError("expected a finite series longer than the lag count")
    d = g - g.mean()
    variance = d @ d/len(d)
    for k in range(1, lags+1):
        variance += 2*(1-k/(lags+1))*(d[k:] @ d[:-k])/len(d)
    return float(g.mean()), float(np.sqrt(variance/len(d)))
