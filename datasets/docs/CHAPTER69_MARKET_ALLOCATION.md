# Chapter 69: historical ETF allocation illustration

Experiment C69-MKT-ALLOC-01 adds a descriptive historical asset-allocation example alongside the chapter's separate synthetic strategy-sleeve experiment C69-ALLOC-01.

## Data and methods

The market case uses monthly adjusted-close histories for SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD, GLD, VNQ, and DBC. Prices are inner-aligned through November 2026; the incomplete December observation is excluded. It compares equal weight, inverse 36-month volatility, 36-month equal-risk contribution (15% diagonal shrinkage, 20 iterations), an EWMA return tilt (decay 0.94, temperature 0.02), and SPY buy-and-hold. Estimated rules are long-only with a 35% asset cap. Weights use only data available at the monthly decision point and apply to the following month's returns.

The diagnostic interval is 2014–2019. The locked holdout has 82 decision months from January 2020 through October 2026, targeting February 2020 through November 2026. All holdout portfolios start from cash. The scenario cost is 10 bp per unit one-way turnover, defined as half the L1 change in risky asset and cash weights. This is not a measured execution-cost model.

## Holdout results

| Allocation | Annualized CE (γ=4) | Annual return | Annual volatility | Sharpe (rf=0) | Max drawdown | Annual one-way turnover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Equal weight | 5.56% | 8.03% | 12.07% | 0.70 | 21.1% | 30% |
| Inverse volatility | 4.37% | 6.21% | 10.53% | 0.63 | 20.7% | 32% |
| Equal risk contribution | 5.60% | 8.09% | 12.13% | 0.70 | 20.6% | 63% |
| EWMA return tilt | 6.44% | 8.95% | 11.98% | 0.78 | 19.6% | 55% |
| SPY buy-and-hold | 9.23% | 14.37% | 16.85% | 0.88 | 23.9% | 15% |

The EWMA tilt's CE exceeded equal weight by 0.88 percentage points at the point estimate, but its paired six-month circular block interval was -0.69 to +2.44 points and included zero. Inverse volatility had lower realized volatility but lower CE. SPY buy-and-hold had the highest return and CE estimates with higher volatility. These summarize one historical sample and do not rank allocation methods generally.

Limitations include a current-product rather than point-in-time universe, one market path, no actual strategy return streams, and no execution, financing, taxes, nonlinear exposures, or capacity model. The cost is a scenario. The comparison is not an investment recommendation or evidence of future alpha.

Reproduce from the repository root with `python3 research/experiments/ch69/run_market_allocation.py`. The script reads cached JSON histories and writes aggregate JSON, input hashes, monthly portfolio returns, and LaTeX table/figure fragments under `research/experiments/ch69/`.
