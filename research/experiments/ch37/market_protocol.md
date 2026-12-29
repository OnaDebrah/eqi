# C37-MKT-ILLIQ-01 — exploratory daily-bar illustration

This analysis was added after the chapter's synthetic experiments had been
completed. It is descriptive and exploratory; it was not preregistered and is
not presented as a confirmatory test of a market-microstructure hypothesis.

## Question and method

What low-frequency liquidity information can be obtained from long-history
daily bars, and how does that differ from message-level book evidence? Compute
Amihud's daily illiquidity measure for SPY and IWM over their common available
sample. For session *t*, use the split-adjusted close-to-close return and
reported volume, with dollar volume equal to split-adjusted close times
volume. Report `1e6 * abs(return) / dollar_volume`, its median, mean and 95th
percentile, median dollar volume, and the trailing 252-session mean. Plot the
rolling series sampled at each calendar month end.

The common bars run from 2000-05-30 through 2026-12-11 (6,675 observations per
asset). Inputs are the local Yahoo Finance responses in
`datasets/raw/market-pilot-20261212T152702Z/`. No provider requests occur in the
analysis script.

## Interpretation boundary

The measure is a daily price-impact proxy. Daily OHLCV does not identify quoted
or effective spreads, signed trades, depth, queue position, cancellations,
venues, or achievable execution cost. Corporate-action adjustments are
retrospective. These data cannot validate the synthetic imbalance, queue-fill,
or routing results in the chapter. The SPY/IWM contrast is a sample description,
not evidence that one asset is always more liquid or a causal estimate.

## Reproduction

```sh
MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch37/run_market_illustration.py
```

`market_illiq_manifest.json` records hashes for the two inputs, analysis code,
and generated outputs. `market_illiq_metrics.json` contains aggregate results;
no raw price observations are copied into manuscript artifacts.
