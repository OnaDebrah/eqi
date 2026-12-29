# Chapter 34 market illustration

## Scope

The synthetic calibration study in `research/experiments/ch34/run.py` remains the controlled experiment with a known data-generating process. The separate market illustration uses Yahoo Finance adjusted-close total-return histories for SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD, GLD, VNQ and DBC. The daily series are publicly downloadable from Yahoo Finance; this project retains a local copy for reproducibility.

The eleven common histories run from 6 February 2006 through 11 December 2026. The portfolio starts with equal dollars in each ETF, then holds fixed quantities. It is a buy-and-hold basket, not a rebalanced strategy. A 250-session trailing window produces one-day historical and normal VaR and ES forecasts at 95% and 99%; forecasts are tested on the next session and then advanced by one day. The out-of-sample evaluation runs from 6 February 2007 to 11 December 2026 (4,995 sessions).

## Results

| Forecast | 95% exceptions | 99% exceptions | Kupiec p, 99% | Independence p, 99% | Realised exception loss / forecast ES |
|---|---:|---:|---:|---:|---:|
| Historical | 5.71% | 1.62% | 0.00005 | 0.0021 | 1.11 |
| Normal | 5.21% | 2.08% | <0.000001 | 0.0003 | 1.27 |

Both methods exceed their target exception rates and show clustered hits on this long sample. These outcomes are descriptive for this ETF basket and are not an estimator ranking or a regulatory validation.

## Limits and reproduction

The basket contains only surviving ETFs and adjusted histories are retrospectively constructed. The illustration has no transaction costs, financing, taxes, point-in-time universe, liquidity adjustment or market-impact model. Kupiec and independence tests use the full sequence of rolling exceptions; window overlap and regime changes limit simple interpretations of their p-values. The exception-loss/ES ratio is a descriptive diagnostic, not a standalone ES scoring rule.

Reproduce from the repository root:

```bash
PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
  .venv/bin/python research/experiments/ch34/run_market_illustration.py
```

The runner writes aggregate table and figure files to `research/experiments/ch34/`, and detailed forecasts to ignored local experiment output. Yahoo price histories can also be downloaded from the Yahoo Finance website as CSV.
