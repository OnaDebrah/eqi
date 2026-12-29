# Chapter 63 market-data illustration

## Experiment

**C63-MKT-SEARCH-01** compares one DeepSeek Flash formula-proposal call with an equal-budget seeded random proposer and a fixed 12-month momentum formula. The LLM received the six feature names, allowed expression operators, depth limit, and output schema. It received no prices, market observations, candidate scores, or evaluator feedback. The original request and response, model usage, experiment script, data hashes, metrics, table, and chart are archived in `research/experiments/ch63/`.

## Data and method

The market panel uses monthly adjusted closes for SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD, GLD, VNQ, and DBC from the cached Yahoo Finance snapshot `market-pilot-20261212T152702Z`. The common history begins in February 2006. The last raw observation is December 11, 2026; month-end resampling labels that partial month December 31, but it does not enter the evaluated origins. The locked holdout's final origin is November 2026.

Features are one-, three-, six-, and twelve-month momentum, six-month realized volatility, and one-month reversal. The target is the next month's adjusted return. The allowlisted parser admits only these feature names, `rank`, unary negation, addition, and subtraction, with maximum syntax depth three. All 24 returned LLM expressions were unique and valid. Random search received 24 formulas from the same grammar, using seed 630063. Selection maximizes mean monthly cross-sectional Spearman rank IC through December 2015. The 2016–2019 period is diagnostic validation; the frozen selected formulas are reported on the January 2020–November 2026 holdout. Each formula holds the three highest-ranked ETFs at equal weights monthly, with a stylized 10 bp per unit L1 turnover charge. The fixed baseline ranks by 12-month momentum.

## Results

Both LLM and random search selected `rank(mom_3m)`; their training mean rank IC was 0.1153. The fixed 12-month momentum baseline had training IC 0.0785. Because the proposer sets overlap and selected the same expression, the LLM did not outperform the random proposer in this experiment.

| Holdout metric | LLM proposal | Random proposer | Fixed 12-month momentum |
|---|---:|---:|---:|
| Cumulative net return | 107.2% | 107.2% | 99.9% |
| Annualized geometric return | 11.1% | 11.1% | 10.5% |
| Annualized volatility | 14.0% | 14.0% | 13.2% |
| Sharpe ratio, zero risk-free rate | 0.83 | 0.83 | 0.83 |
| Maximum drawdown | -20.5% | -20.5% | -18.7% |

The market result is an E3 exploratory calculation, not a confirmatory model comparison or investment-performance claim. There is one model call, one model version, one ETF panel, and no confidence interval or independent replication. The eleven currently existing ETF products do not form a point-in-time universe and create survivor/product-history bias. Adjusted histories are retrospective, month-end fills are idealized, and the 10 bp charge is not a measured execution-cost model. Financing, taxes, capacity, and operational constraints are not modeled.

## Reproduction

The cached response is used by default; no API call is made when reproducing the evaluation:

```bash
.venv/bin/python research/experiments/ch63/run_market_illustration.py
```

The proposal call is a separate explicit action and requires `DEEPSEEK_API_KEY`:

```bash
.venv/bin/python research/experiments/ch63/run_market_illustration.py --propose
```

The script reads credentials from `.env` or the environment and does not print the key. It uses cached local Yahoo Finance price histories for evaluation; no raw price data are redistributed in the manuscript.
