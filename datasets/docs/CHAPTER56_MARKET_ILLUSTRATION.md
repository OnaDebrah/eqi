# Chapter 56 market illustration

## Experiment record

- **ID:** C56-MKT-TEMP-01
- **Question:** Does a compact causal recurrent model improve next-session return forecast MSE over a training-mean baseline, AR(5), and ridge ARX on the same multivariate sequences?
- **Source:** Cached Yahoo Finance daily adjusted-close and volume bars. The script makes no fresh provider request.
- **Target ETFs:** EWA, EWC, EEM, and VWO. SPY is the separate market-context series.
- **Common history:** 2005-03-10 through 2026-12-11. The final feature/forecast origin is 2026-12-10 because the target is next session.
- **Target:** Next-session ETF adjusted-close log return.
- **Sequence:** 20 US trading sessions with five channels: asset log return, absolute asset log return, log volume relative to its trailing 20-session median, SPY log return, and absolute SPY log return.
- **Splits by forecast origin:** Training through 2013-12-31; validation 2014-01-01 through 2017-12-31; holdout 2018-01-01 through 2026-12-10. All scaling uses training data only; final estimation uses training plus validation.
- **RNN:** Five inputs, one 12-unit tanh layer, linear output, Adam learning rate 0.001, batch 128, weight decay 0.0001, gradient norm cap 1, early stopping patience 7, maximum 60 epochs. Validation selected epoch 1.
- **Ridge ARX:** Same flattened windows; validation-selected penalty from 0.01, 0.1, 1, 10, 100. Selected penalty: 100.
- **AR(5):** Least-squares model using the five latest ETF returns.
- **Sample sizes:** 8,724 training rows; 4,028 validation rows; 8,992 holdout rows.

## Holdout results

| Model | MSE / training-mean MSE | R² |
|---|---:|---:|
| Training-mean baseline | 1.000 | approximately 0 |
| AR(5) | 0.9941 | 0.0059 |
| Ridge ARX | 0.9998 | 0.0002 |
| One-layer RNN | 0.9997 | 0.0003 |

The RNN was effectively tied with the training-mean baseline and did not improve materially over it; AR(5) had slightly lower error in this holdout. These are descriptive point estimates for one historical path. No confidence interval is claimed because windows overlap and returns share date-level shocks. There is no portfolio or trading-cost result.

## Limitations

The target universe comprises current surviving ETFs, without delisted funds or point-in-time eligibility. EEM and VWO have overlapping emerging-market exposure. Adjusted prices are retrospective. Only one lookback, feature set, RNN, and chronological split were assessed. No convolutional, LSTM, GRU, or TCN market comparison is made. The experiment has no transaction costs, turnover, taxes, financing, borrow, capacity, or market impact; forecast MSE does not establish investable value.

## Reproduction

From the repository root:

```sh
MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch56/run_market.py
```

The script writes `market_metrics.json`, `market_manifest.json` (input and output SHA-256 digests), `market_results_table.tex`, `market_validation.pdf`, and `market_holdout.pdf` beneath `research/experiments/ch56/market/`. Raw bars stay in the local cached snapshot; the chapter reports aggregate results and figures.
