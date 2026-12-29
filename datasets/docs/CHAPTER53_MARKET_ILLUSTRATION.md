# Chapter 53: frozen volatility and correlation clusters

This exploratory example complements Chapter 53’s registered synthetic experiment. It uses cached Yahoo Finance adjusted-close bars for SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD, GLD, VNQ and DBC. Each month-end feature row summarizes trailing 63 common trading sessions: annualized SPY volatility, mean pairwise ETF return correlation, and annualized cross-sectional return dispersion. The measured outcomes are next-month SPY realized volatility and mean pairwise ETF correlation.

A two-centroid k-means model is fit on standardized features through December 2014 (104 months), using training-only means and scales, and then frozen for the 142-month holdout from January 2015 through October 2026. The higher-volatility centroid is identified using its training-only SPY-volatility coordinate. This cluster contains 11 training months, but just three holdout months: March, April and May 2020. Those months are associated with mean next-month SPY volatility of 30.6% annualized; the other holdout months average 14.5%. The higher-volatility group’s next-month pairwise correlation is 0.251 versus 0.290 for the remaining months.

These are descriptive summaries, not evidence of a persistent latent market regime or a predictive trading signal. The higher-volatility assignment is based on trailing returns through month end and captures a single contiguous episode. The ETF universe is current-symbol and not point-in-time; features overlap; no uncertainty interval is claimed. The illustration uses adjusted prices only, without order-book liquidity, macroeconomic vintages, portfolio rules or costs.

Raw histories remain in ignored local data directories and are not included in the manuscript distribution. Reproduce from the cached snapshot with:

```sh
MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch53/run_market.py
```

Metrics, charts, a LaTeX table and an input/output hash manifest are written under `research/experiments/ch53/market/`.
