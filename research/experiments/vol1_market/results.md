# Volume I market tests: results

Run 2026-12-28 under the frozen protocol v1.0. All eight registered tests are shown. Generated from `results.json`.

**No test meets the registered standard of support.** Five are positive but inconclusive and three are not supported.

## Main windows, to October 2026

Means are yearly, in excess of Treasury bills where capital is invested. Main cost: 10 bp per dollar traded.

| ID | Strategy | From | Before costs | After costs | Sharpe | Max drawdown | Adjusted p | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---|
| C26-MKT-01 | Industry momentum | 200001 | 4.6% | 3.6% | 0.19 | -54.7% | 1.00 | Positive, inconclusive |
| C25-MKT-01 | Industry trend, long or bills | 201301 | 7.8% | 7.7% | 0.76 | -20.1% | 1.00 | Positive, inconclusive |
| C27-MKT-01 | Short-term reversal | 199101 | 2.1% | -2.7% | -0.22 | -76.5% | 1.00 | Not supported |
| C29-MKT-01 | Value | 199301 | 2.3% | 1.9% | 0.13 | -71.4% | 1.00 | Positive, inconclusive |
| C29-MKT-02 | Profitability | 201401 | 3.0% | 2.6% | 0.18 | -48.2% | 1.00 | Positive, inconclusive |
| C29-MKT-03 | Low variance, long only | 200701 | 10.3% | 7.9% | 0.62 | -39.9% | 1.00 | Not supported |
| C29-MKT-04 | Three-factor mix, US | 201401 | 1.2% | -0.7% | -0.11 | -24.1% | 1.00 | Not supported |
| C29-MKT-05 | Three-factor mix, Developed ex US | 201401 | 4.1% | 2.2% | 0.69 | -5.5% | 0.06 | Positive, inconclusive |

Two tests are judged against a benchmark, not zero. Trend: Sharpe 0.76 against 0.74 for equal weight, which earned more (11.6%) with a deeper drawdown (-26.3%). Low variance: Sharpe 0.62 against 0.64 for the market, which earned 10.2% with a drawdown of -51.4%.

## Before and after the main window starts

| ID | Earlier window | After costs, earlier | After costs, main | Break-even cost, main |
|---|---|---:|---:|---:|
| C26-MKT-01 | 197009-199912 | 11.1% | 3.6% | 43 bp |
| C25-MKT-01 | 197008-201212 | 5.8% | 7.7% | n/a |
| C27-MKT-01 | 192602-199012 | 5.8% | -2.7% | 4 bp |
| C29-MKT-01 | 192607-199212 | 5.8% | 1.9% | 57 bp |
| C29-MKT-02 | 196307-201312 | 2.1% | 2.6% | 71 bp |
| C29-MKT-03 | 196307-200612 | 3.3% | 7.9% | n/a |
| C29-MKT-04 | 196307-201312 | 3.5% | -0.7% | 6 bp |
| C29-MKT-05 | 199011-201312 | 4.3% | 2.2% | 22 bp |

## Reading the results

* All eight have a positive mean before costs, but most are too uncertain to separate from zero. This is an observation, not a registered test.
* The six long-short tests are compared with zero. Momentum, reversal, value and both factor mixes earned less in the main window than before it; profitability earned slightly more.
* Reversal, low variance and the US mix fail at 10 bp when full replacement is assumed. That assumption overstates trading, so these are conservative cost cases. Reversal breaks even near 4 bp and the US mix near 6 bp.
* The Developed ex US mix has the smallest adjusted p, just above 0.05. It is not a pass, and at 25 bp its mean is negative.

## Checks and limits

A separate calculation from the raw files reproduced all eight pre-cost main figures. Six checks on made-up data passed before the freeze. The provider confirms monthly formation for variance, momentum and reversal, and June formation for value and profitability.

These are research portfolios without borrowing fees, taxes or market impact. The tests were not blind to published findings. Permission to use statistics from this source in a commercial book is unconfirmed. Nothing here is a forecast or advice.

Reproduce with `PYTHONPATH=evoquant/python .venv/bin/python research/experiments/vol1_market/run.py run <snapshot>`; the runner will not overwrite `results.json`.
