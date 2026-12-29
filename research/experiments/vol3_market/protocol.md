# Volume III market tests: protocol v1.0

Written 2026-12-28, before any Volume III rule was applied to these files.
`freeze.json` holds the SHA-256 of this file, the code and the data manifest. The runner
refuses to use real data if any of them has changed.

## What was already known

This is not a blind test. The same files were used for the Volume I and Volume II tests, whose
results are known. In particular, from 2021 the ridge book of Chapter 50 earned 7.6% a year after
costs and the boosted-tree book 3.1%, both inconclusive, and market timing by regime lost to the
market. The earlier examples in Chapters 55 to 72 are known, and the published literature is known
in outline. Settings come from those chapters, from Volume II or from common defaults; none was
chosen by a calculation on these files. Running times were measured on made-up data.

## Data

The Volume I snapshot of the Kenneth R. French Data Library (retrieved 2026-12-28): 49 US industry
portfolios, value-weighted, monthly, and the US market and Treasury-bill returns, to October 2026.
These are research portfolios, not products a reader can buy. Raw files stay in the ignored
`datasets/raw/`, and permission for a commercial book must be confirmed before publication.

## Tests

One rule and one primary measure each. Weights are set at each month end from data up to that
month and earn the next month. Each main window starts in the January after the year of the cited
publication. Chapter 72 cites no single source for its selector and uses the window of Chapter 69.

| ID | Rule | Compared with | Main window | Publication |
|---|---|---|---|---|
| C55-MKT-02 | Feed-forward network, long top nine, short bottom nine | zero | 2021-01 | Gu, Kelly and Xiu (2020) |
| C56-MKT-02 | LSTM on the last 12 months, same book | zero | 2019-01 | Fischer and Krauss (2018) |
| C57-MKT-02 | Attention on the last 12 months, same book | zero | 2018-01 | Vaswani and others (2017) |
| C58-MKT-02 | Ridge with features of correlated neighbours, same book | the same ridge without neighbours | 2018-01 | Kipf and Welling (2017) |
| C59-MKT-02 | Tabular Q-learning, market or bills | the market | 2002-01 | Moody and Saffell (2001) |
| C60-MKT-02 | Neural portfolio policy, long-only, 49 industries | equal weight | 2018-01 | Jiang, Xu and Liang (2017) |
| C63-MKT-02 | Formula search, long top nine, short bottom nine | zero | 2017-01 | Kakushadze (2016) |
| C69-MKT-02 | Adaptive capital shares across four strategies | equal shares | 2015-01 | Li and Hoi (2014) |
| C72-MKT-02 | Bounded selection among three allocation playbooks | equal shares | 2015-01 | as above |

Where the comparison is zero the primary measure is the mean after costs; otherwise it is the
difference between two Sharpe ratios after costs.

### Settings

* **Shared by 55 to 57**: the target is next month's return less the industry average. Models are
  refitted each December on all earlier months, after at least 120. The last 60 training months
  are used only to stop training (at most 60 epochs, patience 7). Adam with rate 0.001, gradients
  clipped to norm one (not in the LSTM), batches of 245 rows, average of three seeds (20261228 to 20261230).
* **55**: the five ranked features of Chapter 50; 16 ReLU units; weight decay 0.0002.
* **56, 57**: the last 12 monthly returns, each month standardised across industries. The LSTM is
  `evoquant.nn.baseline.LSTMForecaster` with 8 units. Attention is the single-head model of the
  Chapter 57 market example: width 8, sinusoidal positions, weight decay 0.0001.
* **58**: each month every industry is linked to the five whose returns, less the industry average,
  were most correlated with its own over 60 months; links are made symmetric. The neighbours'
  average features are added to the five own features. This is one linear graph-convolution step,
  not a deep graph network. The ridge penalty is chosen as in Chapter 50.
* **59**: states are the tercile of the market's past 12-month excess return, with cut points from
  the training data, and the current holding. The reward is the next month's excess return less
  costs. Discount 0.95; 500 episodes of 120 months; learning rate (1 + visits)^-0.7; exploration
  falling from 1 to 0.05; refitted each December.
* **60**: one network with 8 tanh units scores every industry from the five ranked features; a
  softmax gives the weights. It is trained by direct gradient ascent on mean log growth less costs,
  ignoring drift between months in training only. Adam with rate 0.01, at most 300 steps, stopped
  on the last 60 training months with patience 20; weight decay 0.001; three seeds averaged.
* **63**: 250 formulas are drawn once from the seed, using the five ranked features and +, -, *,
  min and max to depth 3; each is tried with both signs. Each December the 20 with the best net
  Sharpe ratio less 0.01 per node, before the last 60 months, go to validation, and the one with
  the best net Sharpe ratio in those 60 months is used for the next year.
* **69, 72**: the four strategies are one from each Volume I market chapter, all on the 49
  industries: the trend rule (25), 12-month momentum (26), one-month reversal (27) and low
  volatility, long the nine calmest and short the nine most volatile over 36 months (29). The
  playbooks, limits and selection rule are the code of `ch72/run_autonomy_benchmark.py`: equal
  shares, constrained mean-variance and an exponentially weighted tilt; 60% cap, 25% monthly limit
  on share changes. Costs in this test are 10 basis points. The selector uses equal shares until it
  has 24 months of evidence. Positions are netted across strategies before costs are charged.

## Costs

Main case 10 basis points per dollar traded for strategies and benchmarks alike; also 0 and 25.
Trades are measured from drifted holdings, and every window pays to open its positions. Borrowing
fees, taxes, impact and trading inside the industry portfolios are omitted.

## Inference and verdicts

As in Volumes I and II: Newey-West one-sided test (six lags) for means; recentred circular block
bootstrap (12-month blocks, 5,000 draws, seed 20261228) for Sharpe differences; Holm adjustment
across these nine tests. The adjustment does not cover the seventeen tests of Volumes I and II.

* **Supported**: primary measure above zero and adjusted p below 0.05.
* **Positive, inconclusive**: above zero, adjusted p of 0.05 or more.
* **Not supported**: zero or below.

Most windows are 70 to 142 months. Only a strong effect could pass, so "inconclusive" is the
likely outcome for a real but modest one.

## Reporting

All nine results are reported whatever their sign, with the full history and the period before the
main window as secondary results. Later changes go in `amendments.md`, are labelled exploratory and
replace nothing here. No result is a forecast or investment advice.

## Not covered

* Chapters 61, 62 and 64 need timestamped text or events. A language model's training data would
  also contain the period being tested.
* Chapters 65, 66 and 68 study research agents, federated training and search efficiency; Chapter
  63 covers the trading question they share.
* Chapters 67, 70 and 71 cover platforms, operations and governance.
