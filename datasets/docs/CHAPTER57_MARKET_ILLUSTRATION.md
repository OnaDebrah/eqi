# Chapter 57 market illustration

## Experiment record

- **ID:** C57-MKT-ATTN-01
- **Question:** Does a small attention-pooling component improve next-session ETF return MSE over a training-mean forecast, AR(5), and ridge ARX?
- **Source:** Cached Yahoo Finance daily adjusted-close and volume bars. The script makes no fresh provider request.
- **Target ETFs:** EWA, EWC, EEM, and VWO. SPY is the separate market-context series.
- **Common history:** 2005-03-10 through 2026-12-11. The last forecast origin is 2026-12-10 because the target is next session.
- **Target:** Next-session ETF adjusted-close log return.
- **Sequence:** 20 sessions with asset log return, absolute asset log return, log volume relative to the trailing 20-session median, SPY log return, and absolute SPY log return.
- **Splits by forecast origin:** Training through 2013-12-31; validation 2014-01-01 through 2017-12-31; holdout 2018-01-01 through 2026-12-10. Scaling is fit on training data only; final estimation uses training plus validation.
- **Attention:** Single query/key/value pooling component, sinusoidal position encoding, eight-dimensional embedding, linear output; Adam learning rate 0.001, batch 128, weight decay 0.0001, gradient norm cap 1, early stopping patience 7, maximum 60 epochs. Validation selected epoch 4.
- **Ridge ARX:** Same flattened 20-session windows; validation-selected penalty from 0.01, 0.1, 1, 10, 100. Selected penalty: 100.
- **AR(5):** Least-squares model using the five latest ETF returns.
- **Sample sizes:** 8,724 training rows; 4,028 validation rows; 8,992 holdout rows.

## Holdout results

| Model | MSE / training-mean MSE | R² |
|---|---:|---:|
| Training-mean baseline | 1.000 | approximately 0 |
| AR(5) | 0.9941 | 0.0059 |
| Ridge ARX | 0.9998 | 0.0002 |
| Attention pooling | 0.9813 | 0.0187 |

Attention's holdout MSE was about 1.9% below the training-mean baseline, but its validation MSE was about 0.6% above that baseline. This is a single-path point estimate; no confidence interval is claimed because windows overlap and the ETFs share date-level shocks. It is not a full stacked Transformer benchmark and does not establish an investable signal.

## Limitations

The target panel contains current surviving ETFs only, with no delisted funds or point-in-time eligibility. EEM and VWO have overlapping emerging-market exposure. Adjusted prices are retrospective. Only one attention component, feature set, lookback, and chronological split were assessed. No portfolio, cost, turnover, taxes, financing, borrow, capacity, or market-impact analysis is included.

## Reproduction

From the repository root:

```sh
MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch57/run_market.py
```

The script writes metrics, input/output SHA-256 digests, a result table, and figures beneath `research/experiments/ch57/market/`. The source inputs are in the local cached snapshot; the chapter reports aggregate results and charts.
