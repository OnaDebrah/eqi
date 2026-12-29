# C38-MKT-COST-01 — exploratory market-conditioned scenario

This analysis was added after the chapter's synthetic experiments. It is an
exploratory scenario, not a confirmatory execution-cost study and not a
calibration of realized market impact.

## Source and sample

Read the locally retained Yahoo Finance daily OHLCV bars for eleven ETFs in
`datasets/raw/market-pilot-20261212T152702Z/`. Use the common interval
2006-02-06 through 2026-12-11. For each ETF, compute dollar volume as
split-adjusted close times reported volume, a trailing 60-session median dollar
ADV, and a trailing 20-session standard deviation of daily close returns. The
candidate scan reports the median of those rolling measures over the common
sample.

Select the highest-, median-ranked-, and lowest-ADV assets among the eleven for
the detailed illustration. In the current snapshot these are SPY, EFA and DBC.
No provider request is made by the script.

## Scenario method

Use the chapter's power-law model

`cost_bp = 3.3 + 0.5 * daily_volatility_bp * sqrt(order_notional / ADV)`.

The 3.3 bp cost floor, impact coefficient 0.5, square-root exponent, one-day
execution horizon and 10% ADV cap are assumptions. For the capacity table, hold
annual gross alpha at 400 bp, vary annual turnover among 100%, 300% and 1000%,
use 252 rebalances, and apply the 10% participation cap. The resulting figure
is a conditional liquidity limit under those assumptions. Gross alpha,
turnover, cost coefficients and the cap are not measured from the ETF history.

## Interpretation boundary

The daily bars do not contain quotes, trades, order-book depth, trade direction,
decision timestamps or broker fills. Thus this analysis cannot calculate
realized implementation shortfall or estimate an execution policy. The market
observations supply ADV and realized daily volatility; the model supplies all
cost coefficients. The $1 million modeled cost and capacity estimates are
scenario outputs, not observed costs, forecasts or AUM recommendations.

## Reproduction

```sh
PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
  .venv/bin/python research/experiments/ch38/run_market_illustration.py
```

`market_cost_manifest.json` records hashes for the input snapshots, script and
outputs. Aggregate candidate scan and scenario results are in
`market_cost_metrics.json` and `market_cost_scan.csv`; no raw observations are
copied into the manuscript.
