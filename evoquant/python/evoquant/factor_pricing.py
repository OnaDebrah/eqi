"""Arbitrage diagnostics, factor prices and risk contributions."""
import numpy as np


def arbitrage_trade(mean, loadings, tolerance=1e-12):
    """Zero-cost, zero-exposure trade with unit gross size, and its payoff."""
    mu, b = np.asarray(mean, dtype=float), np.asarray(loadings, dtype=float)
    if mu.ndim != 1 or b.ndim != 2 or len(b) != len(mu):
        raise ValueError("expected one row of loadings per asset")
    design = np.column_stack((np.ones(len(mu)), b))
    trade = mu - design @ np.linalg.lstsq(design, mu, rcond=None)[0]
    gross = np.abs(trade).sum()
    if gross <= tolerance:
        return np.zeros_like(mu), 0.
    trade /= gross
    return trade, float(trade @ mu)


def factor_prices(mean_excess, loadings):
    """Least-squares prices with no intercept, and the pricing errors."""
    y, b = np.asarray(mean_excess, dtype=float), np.asarray(loadings, dtype=float)
    if y.ndim != 1 or b.ndim != 2 or len(b) != len(y):
        raise ValueError("expected one row of loadings per asset")
    prices, _, rank, _ = np.linalg.lstsq(b, y, rcond=None)
    if rank != b.shape[1]:
        raise ValueError("loadings do not identify every price")
    return prices, y - b @ prices


def risk_contributions(weights, loadings, factor_cov, residual_cov):
    """Volatility, its asset parts and the variance from each factor."""
    w, b = np.asarray(weights, dtype=float), np.asarray(loadings, dtype=float)
    c, d = np.asarray(factor_cov, dtype=float), np.asarray(residual_cov, dtype=float)
    exposure = b.T @ w
    marginal = b @ (c @ exposure) + d @ w
    variance = float(w @ marginal)
    if not variance > 0:
        raise ValueError("contributions need positive variance")
    volatility = np.sqrt(variance)
    return float(volatility), w*marginal/volatility, exposure*(c @ exposure)
