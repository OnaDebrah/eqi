# Chapter 51: tree ensembles on a small equity panel

The chapter retains five synthetic studies for controlled analysis of tree depth, bagging, boosting, importance and leakage. A separate exploratory illustration adds an observed-return check using cached Yahoo Finance daily adjusted-close bars sampled monthly.

The target universe is GOOG, GOOGL, XOM, CVX, WMT, TGT, JPM and BAC; SPY supplies shared market context. Month-end own-asset momentum (1, 3, 6 and 12 months), three-month own volatility, three-month SPY momentum and three-month SPY volatility predict the following month's adjusted-close log return. Training features end December 2014; validation covers 2015–2018; the later holdout covers feature dates 2019–October 2026 and target returns through November 2026. A depth-one tree and a 25-tree booster are chosen on validation. The forest uses a fixed 80 trees at depth four. All models are refit through validation before the holdout evaluation.

The holdout MSE ratios versus the training-plus-validation mean baseline are: OLS 1.034, depth-one tree 1.006, forest 1.004 and 25-tree boosting 0.981. Holdout $R^2$ ranges from -0.041 to 0.013; mean monthly rank IC ranges from -0.056 to 0.012. The tiny MSE reduction for boosting is descriptive and is not evidence of exploitable alpha.

Limitations are substantial: eight current surviving symbols, paired share classes and sector pairs, no point-in-time universe, shared time shocks, retrospective adjusted prices, one validation interval, and no transaction costs or portfolio construction. The small universe makes monthly cross-sectional rankings unstable; no independent-row uncertainty interval is claimed.

Raw Yahoo snapshots remain in ignored local data directories and are not included in the manuscript distribution. Reproduce from the cached local snapshot with:

```sh
MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch51/run_market.py
```

The script writes metrics, validation and holdout charts, a LaTeX table and an input/output hash manifest under `research/experiments/ch51/market/`.
