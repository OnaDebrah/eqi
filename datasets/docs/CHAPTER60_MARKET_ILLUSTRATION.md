# Chapter 60 market-data illustration

## Experiment record

- **ID:** C60-MKT-DRL-01
- **Question:** What does a small neural categorical policy learn when trained on historical daily ETF transitions, and how does its locked-period replay compare with transparent allocation baselines?
- **Source:** Cached Yahoo Finance adjusted-close bars, reused locally; no fresh provider request.
- **Assets:** SPY and IEF, aligned on common US trading dates.
- **Features:** 20- and 60-session log returns, 20-session return volatility for each asset, and current risky weights. Feature normalization is estimated on training observations only.
- **Actions:** cash, 100% SPY, 100% IEF, or 50/50 SPY/IEF.
- **Training:** Through 2015-12-31, 300 randomly sampled 252-session episodes, one-hidden-layer categorical policy, REINFORCE, learning rate 0.0005, discount 0.99, fixed seed 600060.
- **Validation:** 2016-01-01 through 2019-12-31; results reported without tuning.
- **Holdout:** 2020-01-02 through 2026-12-11; 1,745 forecast origins.
- **Accounting:** Decide at close t, trade to target weights at that close, charge 5 bp per unit L1 risky-weight turnover against NAV, and apply close-to-close adjusted return t to t+1. Weights drift after each return. Cash earns zero. Open positions are flattened at each evaluation endpoint.

## Holdout results

| Policy | Cumulative net return | Annualized return | Sharpe (zero risk-free rate) | Maximum drawdown |
|---|---:|---:|---:|---:|
| Cash | 0.0% | 0.0% | 0.00 | 0.0% |
| SPY buy-and-hold | 138.5% | 13.4% | 0.72 | -33.7% |
| IEF buy-and-hold | -1.2% | -0.2% | 0.01 | -23.9% |
| Daily 50/50 | 59.4% | 7.0% | 0.69 | -20.4% |
| Neural policy | -2.3% | -0.3% | -0.01 | -15.0% |

The neural policy chose cash on 1,364 of 1,745 holdout sessions and had average risky exposure of 21.8%. Its mean absolute daily risky-weight turnover was 12.8%, so the fixed cost assumption materially penalized its frequent reallocations. The replay shows a low-exposure, high-turnover policy on this one path; it does not show that the learned policy is profitable or that its apparent drawdown reduction generalizes.

## Limitations

This is a historical bar replay, not an interactive market simulator or execution backtest. The policy is trained from 300 overlapping windows of one realized pre-2016 market history; these are not independent market paths. There are two ETF proxies, four actions, one chronological holdout, zero cash yield, and no market impact, spread model, taxes, financing, fund tracking error, delisted-asset treatment, or point-in-time fund state. Adjusted prices are retrospective, and close-price execution is an idealization. Results are descriptive and have no independent-path confidence interval.

## Reproduction

From the repository root:

```sh
MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch60/run_market.py
```

Outputs and SHA-256 provenance are in `research/experiments/ch60/market/`.
