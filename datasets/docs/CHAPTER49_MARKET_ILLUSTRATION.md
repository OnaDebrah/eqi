# Chapter 49 market-data illustration

This chronological feature example uses cached Yahoo Finance daily
adjusted-close bars for 11 ETF proxies (SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD,
GLD, VNQ, and DBC). The common price sample begins 2006-02-06. Training feature
dates end by 2016-12-30; the holdout begins 2017-01-03. The target is each
asset's forward five-session log return. Training labels whose end date crosses
the cutoff are purged.

The three prespecified features are log adjusted-close level, one-session log
return, and fixed-width fractional difference of the log level with d=0.4,
threshold 1e-4, and maximum lag 250. Each feature is standardized using
training-only statistics and evaluated in a per-asset univariate linear model
with intercept. The test target is never used for fit, scaling, or feature
selection.

| Feature | Median holdout MSE / baseline | Mean ratio | ETFs below baseline |
|---|---:|---:|---:|
| Log level | 1.005 | 1.038 | 4 / 11 |
| Daily log return | 1.001 | 1.003 | 5 / 11 |
| Fractional difference, d=0.4 | 1.017 | 1.020 | 3 / 11 |

The baseline predicts the training-sample mean target for each ETF. Ratios
above one indicate that the feature model has larger holdout MSE than this
baseline. These results are descriptive for this universe and one split, not a
general ranking of transformations or evidence of trading profitability.

Forward five-session targets overlap, so observations are dependent. The
universe contains current symbols only and is not point-in-time or
survivorship-free. Adjusted closes are retrospective total-return proxies.
There is no portfolio construction, transaction-cost model, or confidence
interval based on independent observations.

Cached raw snapshots are stored locally under
`datasets/raw/market-pilot-20261212T152702Z/` and are excluded from manuscript
distribution. Rebuild the table, figure, per-asset metrics, and hashes from the
repository root with:

```sh
MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch49/run_market_features.py
```

The output bundle is under `research/experiments/ch49/`.
