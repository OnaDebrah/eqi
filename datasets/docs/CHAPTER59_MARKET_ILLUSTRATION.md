# Chapter 59 market illustration

## Experiment record

- **ID:** C59-MKT-RL-01
- **Question:** Can a small tabular Q policy learn a long/cash entry and exit rule from historical momentum state transitions?
- **Source:** Cached Yahoo Finance daily adjusted-close bars. The script makes no fresh provider request.
- **Assets:** GOOG, GOOGL, XOM, CVX, WMT, TGT, JPM, BAC.
- **Portfolio:** Eight separately funded sleeves with equal initial capital; cash earns zero, and sleeve capital is not rebalanced across assets as relative wealth changes.
- **State:** Twenty-session log momentum is bucketed below -2%, between -2% and +2%, or above +2%; state also includes current cash/long position.
- **Action:** Target cash or long position. Reward is the new position times the next close-to-close return less 5 bp per unit of turnover.
- **Training:** Through 2013, including only transitions whose next-session return is also dated by 2013-12-31; 1,000 sampled one-year training episodes per asset; tabular Q-learning with gamma 0.95, step size 0.20, and epsilon decaying from 1.0 to 0.05.
- **Validation:** 2014-01-01 through 2017-12-31, reported but not used for hyperparameter selection.
- **Holdout:** 2018-01-02 through 2026-12-10; 2,248 forecast origins. Positions are flattened at the end.

## Holdout results

| Policy | Cumulative net return | Annualized return | Sharpe (zero risk-free rate) | Maximum drawdown |
|---|---:|---:|---:|---:|
| No trade | 0.000 | 0.000 | 0.00 | 0.000 |
| Buy and hold | 2.487 | 0.150 | 0.79 | -0.324 |
| Fixed momentum rule | 0.612 | 0.055 | 0.56 | -0.187 |
| Q-learning | 0.000 | 0.000 | 0.00 | 0.000 |

Even with the increased episode count and learning rate, the learned policy never enters from cash in any momentum bucket, so it remains flat in validation and holdout. This is a degenerate learned policy, not a successful strategy. The statistics are descriptive for one survivor-only historical path; no independent-market confidence interval is estimated.

## Limitations

This is a historical bar replay, not an execution simulator. Actions are assumed to execute at the close; the 5 bp charge is stylized, not measured execution cost. There is no spread, market impact, borrow, financing, delisted-security handling, point-in-time eligibility, or risk constraint. Sleeves retain equal initial capital and are aggregated by averaging their wealth; no cross-asset rebalancing is modeled. Adjusted prices are retrospective, and actions do not affect market prices.

## Reproduction

From the repository root:

```sh
MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch59/run_market.py
```

The script writes metrics (including the learned Q table), input/output SHA-256 digests, a result table, and the wealth chart beneath `research/experiments/ch59/market/`. Raw bars remain in the local cached snapshot.
