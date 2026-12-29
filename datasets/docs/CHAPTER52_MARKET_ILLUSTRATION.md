# Chapter 52: SVM ETF direction classification

The chapter’s preregistered C52-KERNEL-05 study remains synthetic. This separate exploratory illustration uses cached Yahoo Finance daily adjusted-close bars for SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD, GLD, VNQ and DBC, sampled at month end. Four own-asset momentum features (1, 3, 6 and 12 months) and three-month realized volatility predict the sign of the following month’s adjusted-close log return. Exact zero returns are excluded.

Training features run through December 2014; validation covers 2015–2018; the holdout begins in 2019 and ends with October 2026 feature dates (target returns through November 2026). Training-only standardization is used. A linear hinge-loss SVM selects C from 0.1, 1, 10. The RBF approximation uses 128 random Fourier features and selects C from that grid and gamma from 1/p or 4/p. Both use a fixed 60-epoch full-batch Pegasos schedule. Choices are made on validation balanced accuracy, then models are refit through validation. Margin scores are not calibrated probabilities.

Validation selects linear C=10 and RFF-RBF C=0.1, gamma=1/p=0.2. Holdout balanced accuracy is 0.530 for linear and 0.480 for RFF-RBF against a 0.500 balanced reference. Mean monthly balanced accuracy across months with both classes is 0.537 and 0.478, respectively. Positive labels are 58.9% of the holdout, so an always-positive rule has raw accuracy 58.9% despite balanced accuracy of 0.500. The RFF model's raw accuracy is 55.7%, but its balanced accuracy is below reference. These are descriptive results, not evidence of profitable direction prediction.

Limitations include a current-symbol ETF universe with differing inceptions, common monthly shocks, no dependence-adjusted uncertainty, approximation and optimization error, and no probability calibration, portfolio rule, costs or utility analysis. The source histories remain local and ignored rather than distributed.

Reproduce from the cached local snapshot:

```sh
MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch52/run_market.py
```

Metrics, two figures, the LaTeX table and an input/output hash manifest are written under `research/experiments/ch52/market/`.
