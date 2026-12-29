# Volume II market tests: protocol v1.0

Written 2026-12-28, before any Volume II rule was applied to these files.
`freeze.json` holds the SHA-256 of this file, the code and the data manifest. The runner
refuses to use real data if any of them has changed.

## What was already known

This is not a blind test. The files were downloaded for the Volume I tests, whose results
are known: from 2000 industry momentum earned 3.6% a year after costs (inconclusive), and
from 2013 equal-weighted industries had a Sharpe ratio of 0.74. The earlier ETF examples in
Chapters 31 to 54 are known too, including a regime overlay that lost to a static portfolio
and machine-learning forecasts close to a constant. The published literature is known in
outline. Settings come from those chapters or from library defaults; none was chosen by a
calculation on these files. Each main window starts in the January after the year of the
cited publication.

## Data

The Volume I snapshot of the Kenneth R. French Data Library (retrieved 2026-12-28): 49 US
industry portfolios, value-weighted, monthly; and the US market and Treasury-bill returns
from the five-factor file. All to October 2026. The industry tests start when all 49 series
and bills exist. These are research portfolios, not products a reader can buy. The provider
forbids redistribution: raw files stay in the ignored `datasets/raw/`, and permission for a
commercial book must be confirmed before publication.

## Tests

One rule and one primary measure each. "Sharpe above X" compares two net Sharpe ratios.
Weights are set at each month end from data up to that month and earn the next month.

| ID | Rule | Compared with | Main window | Publication |
|---|---|---|---|---|
| C31-MKT-02 | Equal risk contribution, 49 industries | equal weight | 2011-01 | Maillard, Roncalli and Teiletche (2010) |
| C32-MKT-02 | Robust mean-variance, 49 industries | the same without the robust terms | 2004-01 | Goldfarb and Iyengar (2003) |
| C33-MKT-02 | Hierarchical risk parity, average linkage, 49 industries | equal weight | 2017-01 | Lopez de Prado (2016) |
| C35-MKT-02 | Market share equal to the filtered probability of the calm state, rest in bills | the market | 2003-01 | Ang and Bekaert (2002) |
| C36-MKT-02 | Industry momentum traded only outside a no-trade band | the same, fully rebalanced | 2018-01 | Boyd and others (2017) |
| C48-MKT-02 | Momentum lookback re-chosen monthly from past results | fixed 12-month lookback | 2009-01 | Pardo (2008) |
| C50-MKT-02 | Ridge forecast of industry returns, long top nine, short bottom nine | zero | 2021-01 | Gu, Kelly and Xiu (2020) |
| C51-MKT-02 | The same with gradient-boosted trees | zero | 2021-01 | as above |
| C54-MKT-02 | Average rank of momentum, ridge and boosting | zero | 2021-01 | as above |

For the first six the primary measure is the Sharpe difference; for the last three it is the
net mean.

### Settings

* **31, 33**: covariance of the last 60 months, `cov_shrink` at its default.
* **32**: means and covariance of the last 60 months, 10% diagonal shrinkage, annualised;
  risk aversion 3; robust terms kappa 0.002, rho 0.05, gamma 0.10, as in Chapter 32.
* **35**: two-state Gaussian hidden Markov model on the market's excess return, refitted each
  December on the last 120 months (at most 60 iterations); the calm state has the lower variance. Filter
  over the last 120 months.
* **36**: target is 12-month momentum skipping one month, top nine against bottom nine of 49.
  Each position follows `threshold_trade` with cost 0.001 and curvature 5 x 0.06^2 (risk
  aversion 5, monthly volatility 6%), which gives a band of 0.056 around the target.
  A common shift in the target, solved each month, keeps longs and shorts equal.
* **48**: lookbacks 3, 6, 9 and 12 months, skipping one. Each month use the lookback with the
  best net Sharpe over the last 36 completed months; ties go to the shorter.
* **50, 51**: features are the past 1, 3, 6 and 12-month returns and the 36-month volatility,
  each ranked across industries to [-0.5, 0.5]. The target is next month's return less the
  industry average. Models are refitted each December on all earlier months, after at least
  120. Ridge penalty from 0.001 to 100 by powers of ten, times the number of rows divided by
  1,000, chosen on the last 60 training months and then refitted. Boosting: 100 trees, rate
  0.05, depth 3, leaf 250, seed 20261228.
* **54**: equal average of the cross-sectional ranks of the 12-month momentum score and the two
  forecasts.

## Costs

Main case 10 basis points per dollar traded, for strategies and benchmarks alike; also 0 and
25. Trades are measured from holdings after they have drifted with returns, and every window
pays to open its positions. This is stricter than Volume I, which ignored drift. Trading
inside the industry portfolios, borrowing fees, taxes and impact are omitted.

## Inference and verdicts

As in Volume I: Newey-West one-sided test (six lags) for means; recentred circular block
bootstrap (12-month blocks, 5,000 draws, seed 20261228) for Sharpe differences; Holm
adjustment across all nine tests.

* **Supported**: primary measure above zero and adjusted p below 0.05.
* **Positive, inconclusive**: above zero, adjusted p of 0.05 or more.
* **Not supported**: zero or below.

The windows from 2017 on are short. With 70 months, a long-short strategy needs a Sharpe ratio
of about 1.05 to reach even an adjusted p of 0.05 in the best case of the Holm ladder, so
"inconclusive" is the likely outcome for a real but modest effect.

## Reporting

All nine results are reported whatever their sign, with the full history and the period before
the main window as secondary results. Later changes go in `amendments.md`, are labelled
exploratory and replace nothing here. No result is a forecast or investment advice.

## Not covered

* Execution, market making and order flow (Chapters 37 to 41) need order-level data.
* Chapter 34 tests risk forecasts, not a strategy, and already has a daily backtest.
* Chapters 42 to 47 and 49 cover engineering, measurement and validation methods.
* Support vector machines (52) and clustering (53) are left out to limit the number of tests;
  both keep their existing examples.
