# Chapter 35 market illustration

## Scope and method

This separate exploratory illustration uses Yahoo Finance adjusted-close total-return histories for SPY and TLT. Both are publicly traded ETFs with long histories that are downloadable as CSV from Yahoo Finance. The two assets give a simple view of the changing equity/Treasury relationship, including the 2022 inflation and rate shock.

Daily levels are sampled at the last available session of each completed month. A partial final month is omitted. The model uses a two-state Gaussian HMM, refitted every 12 months on the prior 120 monthly observations. States are ordered by fitted SPY volatility. The filtered probability is updated with data available before each tested month; no smoothed probabilities are used for allocation. The policy blends 60/40 SPY/TLT in the lower-volatility state with 20/80 in the higher-volatility state. Static 60/40 and 20/80 serve as references. All targets are long-only, and the illustration charges 10 bp per dollar traded.

The common monthly levels run from July 2002 through November 2026. After the first 120 months are used for estimation, the out-of-sample period runs from August 2012 through November 2026 (172 months). The filtered stress probability averages 0.60 in the top quartile of trailing 12-month SPY volatility, versus 0.25 in the other months.

| Portfolio | CAGR | Volatility | Sharpe, zero cash rate | Maximum drawdown | Mean monthly turnover |
|---|---:|---:|---:|---:|---:|
| Static 60/40 | 8.61% | 10.27% | 0.86 | -26.21% | 0.006 |
| Static 20/80 | 2.63% | 11.02% | 0.29 | -36.20% | 0.006 |
| Filtered regime | 5.58% | 10.01% | 0.59 | -34.58% | 0.118 |

The filtered overlay does not beat static 60/40 on this sample and turns over more. Full monthly returns and filtered probabilities are retained under ignored `datasets/private/chapter35-market-regime-v1/` for local reproducibility; the experiment manifest and generated table/figure are in `research/experiments/ch35/`.

## Limits

The statistical states are not observed business-cycle regimes. Two assets and a short monthly record cannot establish a stable stock-bond relationship or a generally superior policy. The weights are transparent scenario choices, not estimates of optimal weights. Adjusted histories are retrospective, and the example omits financing, taxes, and market impact. It supplements the synthetic study; it does not replace the known-state experiment or validate live performance.

Reproduce from the repository root:

```bash
PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
  .venv/bin/python research/experiments/ch35/run_market_illustration.py
```
