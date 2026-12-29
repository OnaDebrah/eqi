# Chapter 33 sector ETF HRP illustration

Status: exploratory historical illustration added 2026-12-12. The controlled 60-asset experiments remain synthetic; this market example uses a smaller nine-sector universe.

## Data and method

Yahoo Finance adjusted-close total-return histories are used for XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV and XLY. Monthly levels use the last observed market date in each month. The common level sample is December 1998--December 2026. A trailing 60-month covariance produces monthly target weights; the evaluation has 276 returns from January 2004 through December 2026.

The main portfolio uses average-linkage HRP. Single and complete linkage are sensitivity cases. Equal weight, ERC and minimum variance provide reference allocations. Strategies are long-only and fully invested; targets rebalance monthly after market drift. Costs are 10 basis points per dollar traded on initial deployment and subsequent trades. The recent correlation tree uses the final 60 monthly return observations. The choice of sector ETFs, linkage, window and costs is fixed for illustration, not selected for performance.

## Results

| Portfolio | CAGR | Annual volatility | Sharpe, zero cash rate | Maximum drawdown | Effective assets |
|---|---:|---:|---:|---:|---:|
| HRP, average linkage | 10.18% | 12.73% | 0.83 | -44.25% | 7.00 |
| HRP, complete linkage | 10.06% | 12.84% | 0.81 | -45.04% | 6.91 |
| HRP, single linkage | 10.09% | 12.63% | 0.83 | -44.28% | 6.62 |
| Equal weight | 10.29% | 14.26% | 0.76 | -49.16% | 9.00 |
| ERC | 10.27% | 13.25% | 0.81 | -46.74% | 8.20 |
| Minimum variance | 10.25% | 12.17% | 0.87 | -39.19% | 4.00 |

HRP is competitive in this sample, but minimum variance has the higher Sharpe and smaller drawdown. HRP average linkage has mean monthly turnover of 9.91% after deployment; equal weight has 2.43%. These results are descriptive, not a general strategy ranking.

## Limitations and reproduction

The nine funds are sector proxies, not a point-in-time security universe. Adjusted histories are retrospective, and the exercise does not include delisted companies, historical constituent membership, taxes, financing or market impact. It does not satisfy the blueprint's large-equity-universe data requirement; point-in-time D06 remains unaccessed.

The raw price panel is under ignored `datasets/private/market-returns-market-pilot-20261212T152214Z-yahoo-only/`. Aggregate summaries and monthly target weights are under ignored `datasets/private/chapter33-sector-hrp-v1/`. Reproduce from the repository root with `PYTHONPATH=evoquant/python .venv/bin/python research/experiments/ch33/run_market_illustration.py`; it generates the aggregate table, wealth/weight figure and recent tree/heatmap. Yahoo price histories are publicly downloadable; the project copy is retained locally for reproducibility.
