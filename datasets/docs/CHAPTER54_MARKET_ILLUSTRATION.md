# Chapter 54: momentum ensemble and meta-label filter

This exploratory example complements Chapter 54’s preregistered synthetic ensemble study. It uses cached Yahoo Finance adjusted-close bars for 11 ETFs: SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD, GLD, VNQ and DBC. Monthly 1-, 3-, 6- and 12-month log momentum and 3-month volatility features predict next-month adjusted-close returns.

The primary side is the sign of 6-month momentum. The equal-vote ensemble takes the sign of the mean 1/3/6-month momentum directions. A logistic meta-model predicts whether the primary side’s next-month signed return is positive. Training runs through December 2013; validation covers 2014–2017; the holdout runs from January 2018 through October 2026 feature dates (returns through November 2026). The validation score quantile sets a fixed acceptance threshold for 50% validation coverage, without choosing the threshold by outcomes. The refitted model then accepts 99.3% of holdout opportunities. Accepted-trade success is 53.5%, barely above the unfiltered primary’s 53.3%.

An equal-notional monthly portfolio comparison charges an illustrative 10 bp per unit one-way turnover, not an observed fill cost. Holdout net Sharpe ratios are 0.13 for the six-month primary signal, -0.14 for the equal-vote ensemble, and 0.19 for the meta-filtered primary. These are single-history descriptive statistics, without dependence-adjusted uncertainty. The changed meta coverage and small success-rate increment show why validation behavior must be monitored after refitting.

The ETF list is current-symbol and not point-in-time. Features and outcomes share market shocks; prices are retrospectively adjusted. The example uses a mechanical primary signal rather than out-of-fold learned predictions and omits borrow costs, financing, taxes, impact, capacity, and execution records. It does not establish an investment result.

Raw histories remain in ignored local data directories and are not included in the manuscript distribution. Reproduce from the cached local snapshot:

```sh
MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch54/run_market.py
```

Metrics, charts, a LaTeX table and an input/output hash manifest are written under `research/experiments/ch54/market/`.
