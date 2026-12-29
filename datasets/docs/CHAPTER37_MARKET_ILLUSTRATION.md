# Chapter 37 market-data illustration

Chapter 37's order-book experiments remain controlled synthetic studies because
no historical message-level book is available locally. A separate descriptive
illustration computes the Amihud daily illiquidity proxy for SPY and IWM from
Yahoo Finance OHLCV bars over the common period 2000-05-30 to 2026-12-11.

The chapter reports aggregates only. The local raw inputs are the SPY and IWM
responses in `datasets/raw/market-pilot-20261212T152702Z/` (ignored by Git).
Reproduce the calculation and figure from the repository root with:

```sh
MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch37/run_market_illustration.py
```

Generated outputs are `research/experiments/ch37/market_illiq_summary.tex`,
`market_illiq.pdf`, `market_illiq_metrics.json`, and
`market_illiq_manifest.json`; the analysis note is `market_protocol.md`.

This is an exploratory low-frequency proxy, not a quoted/effective spread,
order-book depth, queue fill, venue comparison, or execution-cost estimate.
Daily bars do not contain the message-level data needed for those claims.
Yahoo price histories can be downloaded from Yahoo Finance; the project's
local response is retained for reproducibility. The chapter does not reproduce
or distribute raw market observations.
