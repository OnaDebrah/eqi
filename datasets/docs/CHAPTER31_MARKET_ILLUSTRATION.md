# Chapter 31 rolling risk-parity market-data illustration

Status: exploratory historical illustration added 2026-12-12. This is a fixed four-ETF comparison over one shared window, not a general claim about the risk-parity premium.

## Data and method

Yahoo Finance adjusted-close histories are used for SPY, IEF, GLD and DBC. Monthly levels use the last available observation in each calendar month; returns are month-to-month adjusted-close returns. The common level sample is February 2006--December 2026. A trailing 60-month covariance begins producing weights in February 2011; the first portfolio return is March 2011. There are 190 evaluation months through December 2026.

At each month-end, long-only fully invested equal-risk weights are estimated from only the preceding 60 monthly observations and applied to the next month. Equal weight and a 60/40 SPY/IEF benchmark are also monthly rebalanced. Each portfolio pays 10 basis points per dollar traded on initial deployment and monthly trades from weight changes and market drift. The cost is a scenario, not measured historical execution. Cash return is zero.

## Results

| Portfolio | CAGR | Annual volatility | Sharpe, zero cash rate | Maximum drawdown | Mean monthly turnover after deployment |
|---|---:|---:|---:|---:|---:|
| Rolling equal risk | 5.44% | 6.37% | 0.87 | -12.04% | 2.55% |
| Equal weight | 6.04% | 8.75% | 0.72 | -17.66% | 2.55% |
| 60/40 SPY/IEF | 8.85% | 8.86% | 1.00 | -20.52% | 1.62% |

The risk-parity portfolio reduces volatility and drawdown relative to equal weight in this window. The 60/40 portfolio has higher CAGR and Sharpe but a deeper maximum drawdown. It is an illustration of the objective trade-off, not evidence that any allocation dominates generally.

## Limitations and reproduction

Adjusted histories are retrospective total-return estimates, not executable prices. The chosen ETFs are imperfect proxies: IEF is an intermediate Treasury fund, GLD is a gold trust, and DBC is a futures-based commodity product. The example omits financing, taxes, leverage and investor-specific execution; it covers one selected portfolio universe and one historical period.

The raw input panel is under ignored `datasets/private/market-returns-market-pilot-20261212T152702Z-yahoo-only/`. Aggregate summaries and rolling weights are under ignored `datasets/private/chapter31-market-risk-parity-v1/`. Reproduce the market-data analysis from the repository root with `.venv/bin/python research/experiments/ch31/run_market_illustration.py`; it generates `research/experiments/ch31/market_risk_parity.pdf`. Yahoo histories are publicly downloadable; the project copy is retained locally for reproducibility.
