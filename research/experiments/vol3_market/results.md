# Volume III market tests: results

Run 2026-12-28 under the frozen protocol v1.0. All nine registered tests are shown. Generated from `results.json`.

**No test meets the registered standard of support.** Eight are positive but inconclusive and one is not supported.

## Main windows, to October 2026

Means are yearly, in excess of Treasury bills. Costs are 10 bp per dollar traded.

| ID | Strategy | From | After costs | Sharpe | Max drawdown | Compared with | Its mean | Its Sharpe | Raw p | Adjusted p | Verdict |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| C55-MKT-02 | Neural network, long-short | 202101 | 2.9% | 0.18 | -31.5% | zero | - | - | 0.322 | 0.96 | Positive, inconclusive |
| C56-MKT-02 | LSTM, long-short | 201901 | 9.7% | 0.59 | -25.2% | zero | - | - | 0.037 | 0.30 | Positive, inconclusive |
| C57-MKT-02 | Attention, long-short | 201801 | 8.6% | 0.55 | -18.8% | zero | - | - | 0.046 | 0.32 | Positive, inconclusive |
| C58-MKT-02 | Ridge with neighbours | 201801 | 8.9% | 0.55 | -25.4% | ridge alone | 10.5% | 0.68 | 0.781 | 0.96 | Not supported |
| C59-MKT-02 | Q-learning, market or bills | 200201 | 9.1% | 0.62 | -51.4% | the market | 9.2% | 0.61 | 0.441 | 0.96 | Positive, inconclusive |
| C60-MKT-02 | Neural portfolio policy | 201801 | 10.2% | 0.57 | -26.0% | equal weight | 10.1% | 0.56 | 0.030 | 0.27 | Positive, inconclusive |
| C63-MKT-02 | Formula search, long-short | 201701 | 6.1% | 0.42 | -29.5% | zero | - | - | 0.100 | 0.52 | Positive, inconclusive |
| C69-MKT-02 | Adaptive shares, four strategies | 201501 | -0.5% | -0.06 | -26.1% | equal shares | -1.5% | -0.22 | 0.198 | 0.79 | Positive, inconclusive |
| C72-MKT-02 | Selector among playbooks | 201501 | 2.6% | 0.30 | -15.1% | equal shares | -1.5% | -0.22 | 0.087 | 0.52 | Positive, inconclusive |

## Earlier window, trading and cost sensitivity

| ID | Earlier window | After costs, earlier | Sharpe, earlier | Traded per year, main | Mean at 0 bp | at 10 bp | at 25 bp |
|---|---|---:|---:|---:|---:|---:|---:|
| C55-MKT-02 | 198207-202012 | 2.6% | 0.18 | 24.0x | 5.3% | 2.9% | -0.7% |
| C56-MKT-02 | 198207-201812 | 2.5% | 0.17 | 22.7x | 11.9% | 9.7% | 6.3% |
| C57-MKT-02 | 198207-201712 | 2.4% | 0.17 | 23.8x | 10.9% | 8.6% | 5.0% |
| C58-MKT-02 | 198407-201712 | 4.0% | 0.26 | 23.7x | 11.3% | 8.9% | 5.4% |
| C59-MKT-02 | 197407-200112 | 3.7% | 0.34 | 0.8x | 9.2% | 9.1% | 9.0% |
| C60-MKT-02 | 198207-201712 | 9.6% | 0.61 | 0.4x | 10.3% | 10.2% | 10.2% |
| C63-MKT-02 | 198207-201612 | 5.3% | 0.35 | 12.8x | 7.4% | 6.1% | 4.1% |
| C69-MKT-02 | 197707-201412 | 2.3% | 0.24 | 10.4x | 0.6% | -0.5% | -2.0% |
| C72-MKT-02 | 197707-201412 | 4.4% | 0.42 | 7.9x | 3.4% | 2.6% | 1.4% |

## Reading the results

* The LSTM (9.7% a year) and attention (8.6%) books have low unadjusted p-values, but neither survives adjustment for nine tests. Both earned about 2.5% a year in the much longer earlier window. Their main windows also start in different years, so they cannot be ranked against each other or against Chapter 55.
* Adding neighbours' features lowered the ridge Sharpe ratio from 0.68 to 0.55. In the earlier window it raised it.
* Two verdicts say 'positive' although the rule barely differs from its benchmark. The Q-learner held the market 97% of the time, and the neural policy stayed close to equal weight: a check made after the run (exploratory) found weights between 1.8% and 2.3%, against 2.0% for equal weight. Their returns are the market's, not evidence of skill.
* The adaptive allocation lost money: -0.5% a year, against -1.5% for equal shares. Its verdict is positive only because the registered measure is a difference in Sharpe ratios.
* The selector earned 2.6% a year with a drawdown of -15.1%, against -1.5% and -35.1% for equal shares. The four strategies were a weak set in this window, so this is a comparison between poor alternatives. A breakdown made after the run (exploratory) shows why equal shares did badly: after costs, reversal and low volatility lost 8.4% and 8.6% a year, while the trend rule earned 5.6% and momentum 4.4%. The selector held on average 6% in reversal and 12% in low volatility.
* The network of Chapter 55 turns negative at 25 bp.

## Checks and limits

Seven checks on made-up data passed before the freeze, including one that changes future returns and confirms earlier positions do not move, and gradient checks for every network. A separate calculation reproduced the Chapter 58 and 59 results exactly. It matched both Chapter 69 portfolios to within 0.003 percentage points a year. The gap comes from the order given to industries with equal monthly returns; with the same order the figures agree. The networks, the policy, the formula search and the selector were not recomputed separately.

The tests reuse the data of Volumes I and II, so they are not independent of those results, and they were not blind to published findings. The Holm adjustment covers these nine tests only, not all 26 in the three volumes. These are research portfolios without borrowing fees, taxes or market impact. Permission to use statistics from this source in a commercial book is unconfirmed. Nothing here is a forecast or advice.

Reproduce with `PYTHONPATH=evoquant/python .venv/bin/python research/experiments/vol3_market/run.py run` (35 minutes on the machine used); the runner will not overwrite `results.json`.
