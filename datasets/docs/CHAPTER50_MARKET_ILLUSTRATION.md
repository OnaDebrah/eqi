# Chapter 50: OLS and ridge with an ETF feature panel

This exploratory example complements the chapter's preregistered synthetic shrinkage experiment. It asks a narrow forecasting question: does validation-selected ridge improve next-month pooled ETF return MSE over OLS and a training-mean baseline?

## Data and design

The study uses cached Yahoo Finance daily adjusted-close bars for SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD, GLD, VNQ, and DBC. Prices are sampled at month end, and the incomplete December 2026 month is omitted. Five features are computed at each month end: 1-, 3-, 6-, and 12-month log-price momentum and 3-month monthly-return volatility. They predict the following month's adjusted-close log return.

Feature dates through December 2013 form the initial training set (913 asset-month rows). January 2014 through December 2016 is validation (396 rows); the ridge penalty is selected from 0.001, 0.01, 0.1, 1, 10, and 100 by minimum validation MSE. The selected penalty is 100. The model is refit through December 2016 (1,309 rows), then evaluated once on feature dates from January 2017 onward (1,298 rows, target returns through November 2026). Features are standardized using each model's training data; the intercept is unpenalized.

## Results

| Holdout model | MSE / training-mean baseline | Coefficient L2 norm |
|---|---:|---:|
| Training-mean baseline | 1.0000 | — |
| OLS | 1.0251 | 0.007746 |
| Ridge, lambda 100 | 1.0001 | 0.000079 |

Ridge shrinks the pooled coefficients almost to zero and performs approximately at the training-mean baseline. OLS has slightly higher holdout MSE. The result illustrates shrinkage under weak predictive signal; it is not evidence of exploitable alpha.

![Validation penalty selection and holdout comparison](../../research/experiments/ch50/market_regularization.pdf)

## Limitations and reproduction

The ETF list consists of current symbols, not a point-in-time or survivorship-free universe. Adjusted closes are retrospective total-return proxies. Asset-month rows share dates and shocks, so independent-row confidence intervals are not reported. This is a forecast-error illustration only: it does not construct a portfolio or include fees, turnover, financing, taxes, impact, or portfolio constraints. The one validation period and one holdout period support descriptive conclusions for this feature family and history only.

Raw provider snapshots remain in ignored local data directories and are not included in the manuscript distribution. To regenerate from the cached local snapshot:

```sh
MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch50/run_market_regularization.py
```

The script writes aggregate metrics, a LaTeX table, a PDF figure, and an input/output hash manifest under `research/experiments/ch50/`.
