# Chapter 55 market illustration

## Experiment record

- **ID:** C55-MKT-MLP-01
- **Question:** Does a small regularized MLP reduce next-month adjusted-price return MSE relative to ridge regression and a training-mean forecast?
- **Source:** Cached Yahoo Finance daily adjusted-close bars, sampled at month end. The experiment reads the existing local snapshot and makes no live request.
- **Symbols:** GOOG, GOOGL, XOM, CVX, WMT, TGT, JPM, BAC; SPY supplies market context.
- **Coverage:** Complete common panel from 2004-08 through 2026-12; feature months through 2026-10 have a next-month target.
- **Target:** Next-month simple return calculated from adjusted month-end closes.
- **Features:** Own 1/3/6/12-month log momentum, own 3-month volatility, SPY 3-month log momentum, and SPY 3-month volatility.
- **Splits:** Training feature dates through 2013-12; validation 2014-01 through 2017-12; holdout 2018-01 through 2026-10. Feature and target scaling are fit within each training window.
- **Models:** Training mean; ridge with validation-selected penalty from 0.001, 0.01, 0.1, 1, 10; and a seven-input, 16-unit ReLU MLP with Adam, dropout 0.10, weight decay 0.0002, validation early stopping, and at most 80 epochs. Selected ridge penalty is 10; selected MLP epoch is 77.

## Results

| Holdout forecast | MSE / training-mean MSE | R² | Mean monthly cross-sectional rank IC |
|---|---:|---:|---:|
| Training-mean baseline | 1.000 | -0.002 | Undefined for constant forecasts |
| Ridge | 1.00045 | -0.0024 | -0.0119 |
| One-hidden-layer MLP | 1.05369 | -0.0557 | -0.0146 |

The MLP did not improve on the mean forecast in validation or holdout. This is one small exploratory study, not evidence that MLPs generally fail or that a model can or cannot earn returns. No portfolio is formed and no trading costs are simulated.

## Limitations

The eight symbols are current survivors, not a point-in-time or survivorship-free universe. The adjusted history is retrospective. This is a single historical path with common date shocks, one fixed split, and a narrow feature and hyperparameter design. There is no independent-row confidence interval, delisted-security handling, point-in-time fundamental or macro panel, portfolio construction, turnover, financing, borrow, taxes, market impact, or capacity analysis. The monthly cross-sectional rank IC is descriptive only.

## Reproduction

From the repository root:

```sh
MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch55/run_market.py
```

The script writes `market_metrics.json`, `market_manifest.json` (input and output SHA-256 digests), `market_results_table.tex`, `market_validation.pdf`, and `market_holdout.pdf` beneath `research/experiments/ch55/market/`. The source script and its cached input snapshot are required. The manuscript uses aggregate results and figures; the raw price bars are not included in the chapter.
