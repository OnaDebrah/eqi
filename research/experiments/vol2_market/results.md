# Volume II market tests: results

Run 2026-12-28 under the frozen protocol v1.0. All nine registered tests are shown. Generated from `results.json`.

**No test meets the registered standard of support.** Seven are positive but inconclusive and two are not supported.

## Main windows, to October 2026

Means are yearly, in excess of Treasury bills. Costs are 10 bp per dollar traded.

| ID | Strategy | From | After costs | Sharpe | Max drawdown | Compared with | Its mean | Its Sharpe | Adjusted p | Verdict |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---|
| C31-MKT-02 | Equal risk contribution | 201101 | 11.1% | 0.76 | -24.3% | equal weight | 11.2% | 0.71 | 0.46 | Positive, inconclusive |
| C32-MKT-02 | Robust mean-variance | 200401 | 10.1% | 0.51 | -63.2% | non-robust version | 11.4% | 0.51 | 1.00 | Positive, inconclusive |
| C33-MKT-02 | Hierarchical risk parity | 201701 | 9.9% | 0.65 | -23.4% | equal weight | 11.1% | 0.65 | 1.00 | Positive, inconclusive |
| C35-MKT-02 | Regime switching, market or bills | 200301 | 2.4% | 0.30 | -40.4% | the market | 10.6% | 0.71 | 1.00 | Not supported |
| C36-MKT-02 | Momentum with a no-trade band | 201801 | 2.0% | 0.16 | -28.9% | full rebalancing | 5.2% | 0.33 | 1.00 | Not supported |
| C48-MKT-02 | Walk-forward lookback choice | 200901 | 3.3% | 0.20 | -32.5% | fixed 12 months | 3.3% | 0.19 | 1.00 | Positive, inconclusive |
| C50-MKT-02 | Ridge forecasts, long-short | 202101 | 7.6% | 0.46 | -21.7% | zero | - | - | 0.79 | Positive, inconclusive |
| C51-MKT-02 | Boosted trees, long-short | 202101 | 3.1% | 0.19 | -32.2% | zero | - | - | 1.00 | Positive, inconclusive |
| C54-MKT-02 | Ensemble, long-short | 202101 | 3.7% | 0.22 | -26.6% | zero | - | - | 1.00 | Positive, inconclusive |

## Earlier window, trading and cost sensitivity

| ID | Earlier window | After costs, earlier | Traded per year, main | Mean at 0 bp | at 10 bp | at 25 bp |
|---|---|---:|---:|---:|---:|---:|
| C31-MKT-02 | 197407-201012 | 8.0% | 0.5x | 11.1% | 11.1% | 11.0% |
| C32-MKT-02 | 197407-200312 | 10.9% | 2.9x | 10.3% | 10.1% | 9.6% |
| C33-MKT-02 | 197407-201612 | 8.2% | 2.5x | 10.1% | 9.9% | 9.5% |
| C35-MKT-02 | 197307-200212 | 2.9% | 2.0x | 2.6% | 2.4% | 2.1% |
| C36-MKT-02 | 197009-201712 | 4.3% | 3.4x | 2.3% | 2.0% | 1.5% |
| C48-MKT-02 | 197309-200812 | 9.1% | 17.7x | 5.0% | 3.3% | 0.6% |
| C50-MKT-02 | 198207-202012 | 3.7% | 23.3x | 9.9% | 7.6% | 4.1% |
| C51-MKT-02 | 198207-202012 | 4.2% | 25.4x | 5.6% | 3.1% | -0.7% |
| C54-MKT-02 | 198207-202012 | 4.9% | 15.9x | 5.3% | 3.7% | 1.3% |

## Reading the results

* All nine strategies earned a positive mean after costs in the main window. For the six compared with a benchmark that is not the test, and none clearly beat it.
* Equal risk contribution has the smallest unadjusted p (0.051): Sharpe 0.76 against 0.71, with slightly less volatility and drawdown. After adjustment for nine tests it is 0.46.
* Hierarchical risk parity, the robust terms and the walk-forward choice left the Sharpe ratio almost unchanged. All three reduced volatility and drawdown against their comparison, and the first two also reduced the mean.
* Regime switching held 49% in the market on average. It earned 2.4% against 10.6%, with a drawdown of -40.4% against -51.4%. The lower drawdown did not pay for the lost return.
* The no-trade band cut trading from 12.5 to 3.4 times capital a year but gave up more return than it saved. At 10 bp trading is too cheap for a band this wide. Another width would be a new, exploratory test.
* The three forecasting strategies are positive, but the window is only 70 months. Boosting turns negative at 25 bp.

## Checks and limits

Six checks on made-up data passed before the freeze, including one that changes future returns and confirms earlier positions do not move. They exposed a net market exposure in the no-trade rule, which was removed before any real data was used. Separate calculations reproduced the main results for C31, C33, C35 and C50 exactly, and a second solver confirmed the C32 weights.

The tests reuse the Volume I data, so they are not independent of those results, and they were not blind to published findings. These are research portfolios without borrowing fees, taxes or market impact. Permission to use statistics from this source in a commercial book is unconfirmed. Nothing here is a forecast or advice.

Reproduce with `PYTHONPATH=evoquant/python .venv/bin/python research/experiments/vol2_market/run.py run` (about five minutes); the runner will not overwrite `results.json`.
