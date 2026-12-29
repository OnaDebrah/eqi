# Chapter 46 market-data illustration

This descriptive example applies performance-measurement conventions to
Yahoo Finance daily adjusted-close histories for SPY and TLT. The common sample
runs from 2002-07-31 through 2026-12-11. It compares SPY buy-and-hold with a
hypothetical portfolio formed by investing 60% of initial capital in SPY and
40% in TLT, buying fixed units, and allowing weights to drift.

Over the sample, the 60/40 basket has a 9.0% CAGR, 11.4% annualized volatility,
0.81 conventional annualized Sharpe using a zero-return reference, 0.88 under
the 12-lag autocovariance horizon estimate, and a -28.9% maximum drawdown. SPY
buy-and-hold has a 10.8% CAGR, 18.8% annualized volatility, corresponding
Sharpe estimates of 0.64 and 0.76, and a -55.2% maximum drawdown. The basket's
annualized arithmetic active return versus SPY is -2.72%; the conventional
information ratio is -0.26. These are sample summaries, not evidence that the
allocation is preferable or that a strategy has skill.

Sharpe ratios use a zero-return reference because the illustration does not
include a synchronized risk-free series. The 12-lag autocovariance estimate is
a truncated estimator, not a confidence interval. Adjusted closes are
retrospective total-return proxies and do not provide point-in-time executable
marks. The data omit account flows, trading costs, fees, financing, taxes, and
rebalancing. The 60/40 weights are fixed at inception and drift thereafter.

The cached SPY and TLT snapshots are kept locally in
`datasets/raw/market-pilot-20261212T152702Z/` and are not part of manuscript
distribution. Rebuild the table, figure, metrics, and hashes from the
repository root with:

```sh
MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch46/run_market_illustration.py
```

Outputs and the input/output hash manifest are under `research/experiments/ch46/`.
