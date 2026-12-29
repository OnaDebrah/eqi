# Chapter 32 robust allocation market-data illustration

Status: exploratory historical walk-forward comparison added 2026-12-12. The synthetic experiments remain separate and retain their known-moment evaluation design.

## Data and method

Inputs are Yahoo Finance adjusted-close total-return histories for SPY, IEF, GLD and DBC. Monthly levels use the last observed date in each month. The common level sample is February 2006--December 2026. A trailing 60-month window estimates annualized means and a covariance matrix with 10% diagonal shrinkage; the first of 190 evaluation returns is March 2011.

At each month-end, long-only fully invested weights are computed using only the preceding 60 monthly returns and applied to the next month. Methods are nominal mean--variance; ellipsoidal mean uncertainty; combined mean/covariance/ridge penalties; minimum variance; and equal weight. Fixed annual objective settings are lambda=3, kappa=0.002, rho=0.05 and gamma=0.10. They are not selected on the evaluation period. The data are rebalanced monthly. Costs are 10 basis points per dollar traded on initial deployment and trades from target changes and market drift. Cash earns zero.

## Results

| Portfolio | CAGR | Annual volatility | Sharpe, zero cash rate | Maximum drawdown | Effective assets |
|---|---:|---:|---:|---:|---:|
| Nominal | 7.54% | 14.62% | 0.57 | -28.84% | 1.44 |
| Ellipsoidal | 7.56% | 14.54% | 0.58 | -28.60% | 1.45 |
| Combined | 8.18% | 9.91% | 0.85 | -15.32% | 2.63 |
| Minimum variance | 4.10% | 5.17% | 0.80 | -14.49% | 1.63 |
| Equal weight | 6.04% | 8.75% | 0.72 | -17.66% | 4.00 |

The combined portfolio's mean monthly turnover after deployment is 6.29%, versus 12.31% for nominal and 2.55% for equal weight. In this one window, combined penalties reduce concentration and drawdown relative to nominal allocation while producing higher sample CAGR and Sharpe. This does not isolate a causal robustness benefit or establish a future performance advantage.

## Limitations and reproduction

Adjusted histories are retrospective, not point-in-time executable prices. The chosen ETFs are proxies, not complete asset-class universes. No taxes, financing, leverage, shorting or market impact are modeled. The 60-month window, shrinkage, penalty radii and costs are fixed inputs; this comparison does not tune them on the evaluation period.

The input panel is under ignored `datasets/private/market-returns-market-pilot-20261212T152702Z-yahoo-only/`. Aggregate summaries and monthly target weights are under ignored `datasets/private/chapter32-market-robust-v1/`. Reproduce from the repository root with `PYTHONPATH=evoquant/python .venv/bin/python research/experiments/ch32/run_market_illustration.py`; it generates the aggregate table and `research/experiments/ch32/market_robust.pdf`. Yahoo price histories are publicly downloadable; the project copy is retained locally for reproducibility.
