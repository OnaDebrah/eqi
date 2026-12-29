# Chapter 38 market-data illustration

Chapter 38 combines Yahoo Finance daily-bar liquidity inputs with an explicitly
assumed square-root cost model. The candidate scan covers eleven ETFs over
2006-02-06 to 2026-12-11. SPY, EFA and DBC were selected as the highest-,
median-ranked- and lowest-median-ADV assets in that scan.

Observed inputs are trailing 60-session median dollar ADV and trailing
20-session daily return volatility. The 3.3 bp cost floor, impact coefficient
0.5, 400 bp gross-alpha scenario, turnover levels and 10% participation cap are
assumptions. This is not a realized execution-cost study: the daily bars do not
include quotes, trade direction, order-book depth, decision timestamps or fills.

The raw Yahoo Finance snapshots are retained locally under
`datasets/raw/market-pilot-20261212T152702Z/`. Reproduce the analysis from the
repository root with:

```sh
PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
  .venv/bin/python research/experiments/ch38/run_market_illustration.py
```

Aggregate outputs are in `research/experiments/ch38/market_cost_metrics.json`,
`market_cost_scan.csv`, `market_cost_scan.tex`, `market_capacity.tex`, and
`market_cost_curve.pdf`. `market_protocol.md` records the method and limitations;
`market_cost_manifest.json` contains hashes. The manuscript reports aggregates
and modeled scenarios, not raw observations.
