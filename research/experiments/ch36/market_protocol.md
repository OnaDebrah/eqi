# C36-MKT-01 market-data protocol v1

Declared before running the Chapter 36 market overlay. The controlled synthetic
protocol in `protocol.md` remains unchanged and is the only setting with known
signal dynamics and independent replications.

## Input and target

Use the existing eleven-ETF 12-month time-series-momentum strategy return series
from `datasets/private/multiasset-tsmom-eleven-etfs-v1/monthly_strategy_returns.csv`,
selecting the 10 bp underlying-strategy cost scenario. These are monthly returns
derived from Yahoo Finance adjusted-close ETF histories for SPY, QQQ, IWM, EFA,
EEM, TLT, IEF, LQD, GLD, VNQ and DBC. Do not select assets by observed performance.
This study allocates capital between that already-costed strategy return stream
and zero-return cash; it is not a new ETF-selection or signal-profitability test.

## Walk-forward planner

Begin after 36 prior monthly strategy returns are available. At each month, use
only the prior 36 completed strategy returns to estimate an arithmetic-mean
forecast and sample variance. The forecast vector for horizon H is
`mean * (0.85 ** k)` for k=0,...,H-1. Compare H=1, 3 and 6. Replan monthly after
the latest observed return. Use the existing exact finite-grid Bellman engine
with exposure grid 0, 0.05, ..., 1; initial exposure zero; maximum change 0.4 per
month; curvature `4 * trailing_sample_variance`; quadratic impact 0.0002; and
outer linear transaction costs of 5 or 20 bp per dollar of exposure traded.
Future returns are not passed to the optimizer. Terminal value is zero and
positions are marked open at the final observation without forced liquidation.

Compare all six planner/cost combinations and the fixed full-exposure strategy
at each cost. Report CAGR, volatility, zero-cash-rate Sharpe, maximum drawdown
and annualized turnover. Report the full history and the complete table; the
single chronological market path does not support a significance claim or
selection of a winning horizon.

The input strategy's 10 bp ETF trading cost and the overlay's 5/20 bp capital
allocation cost are separate layers. They are intentionally both retained and
must be identified as such in the chapter.

## Limits

This is an exploratory overlay on a selected fixed set of ETF proxies, not a
point-in-time universe, futures portfolio, or live trading record. Its trailing
mean is a simple forecast proxy, not a validated alpha model. The fixed decay,
risk aversion, grid, horizon, turnover limit and costs are pedagogical choices.
The output is descriptive, not a recommendation or a general advantage claim.
