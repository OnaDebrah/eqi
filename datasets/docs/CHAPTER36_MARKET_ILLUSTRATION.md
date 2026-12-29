# Chapter 36 market illustration

## Scope and method

The market example adds a monthly capital-allocation overlay to the existing eleven-ETF 12-month time-series-momentum strategy return series. The underlying return series uses Yahoo Finance adjusted-close ETF histories for SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD, GLD, VNQ and DBC and already includes its 10 bp per-dollar ETF turnover-cost scenario. Yahoo Finance price histories can be downloaded as CSV. The extra 5 bp and 20 bp scenarios in this experiment are separate costs for changing capital allocated to the strategy.

At each decision, the forecast is the arithmetic mean of the prior 36 completed strategy returns. Future planned forecasts decay by 0.85 per month. The preceding 36 observations also estimate variance; risk aversion is fixed at four. The existing finite-grid Bellman engine searches exposures from zero to one in 0.05 increments, allows at most a 0.4 change per month, charges quadratic impact of 0.0002, and replans after each realized month. Horizons are 1, 3 and 6 months; overlay costs are 5 and 20 bp. The 201-month evaluation runs from March 2010 through November 2026. A static full-exposure holding of the strategy stream and cash are references.

## Results

| Policy | CAGR | Volatility | Sharpe, zero cash rate | Maximum drawdown | Annualized turnover |
|---|---:|---:|---:|---:|---:|
| H1, 5 bp overlay | 3.77% | 8.46% | 0.48 | -23.05% | 0.34 |
| H3, 5 bp overlay | 3.55% | 8.28% | 0.46 | -22.48% | 0.44 |
| H6, 5 bp overlay | 3.49% | 8.26% | 0.46 | -22.48% | 0.44 |
| H1, 20 bp overlay | 3.83% | 8.50% | 0.49 | -24.00% | 0.21 |
| H3, 20 bp overlay | 3.38% | 8.25% | 0.45 | -22.88% | 0.31 |
| H6, 20 bp overlay | 3.11% | 8.01% | 0.42 | -22.51% | 0.34 |
| Static full, 5 bp overlay | 6.42% | 9.87% | 0.68 | -26.03% | 0.06 |
| Static full, 20 bp overlay | 6.42% | 9.86% | 0.68 | -26.03% | 0.06 |

The dynamic planner lowers some drawdowns but has lower CAGR and Sharpe than the full-exposure reference in this sample. Its results are descriptive for the declared forecast and one historical return stream; they do not establish that a horizon is superior.

## Limits and reproduction

This experiment does not validate the trailing-mean forecast. It is an outer allocation to a strategy series, not a new ETF-selection study. ETF proxies differ from futures in fees, liquidity, financing and tracking error; adjusted histories are retrospective. The fixed universe, signal, horizons, decay, risk aversion, grid, costs and cash return are pedagogical choices. The experiment makes no live-performance claim.

Detailed monthly exposures and forecasts are retained locally under ignored `datasets/private/chapter36-market-mpc-v1/`. Aggregate tables, chart and manifest are under `research/experiments/ch36/`.

Reproduce from the repository root:

```bash
PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
  .venv/bin/python research/experiments/ch36/run_market_illustration.py
```
