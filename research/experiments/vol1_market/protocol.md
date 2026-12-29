# Volume I market tests: protocol v1.0

Written 2026-12-28, before any file listed below was downloaded or any return in
it was viewed. `freeze.json` holds the SHA-256 of this file and of the code. The
runner refuses to use real data if either has changed.

## What was already known

This is not a blind test. The author's earlier ETF experiments (Chapters 26, 28
and 29) had been seen, including losses for nine-sector momentum. The published
literature is also known in outline, including reports that several premia were
weaker after publication. Markets were chosen because the effect was documented
there, not from any calculation on these files. Each main window starts in the
January after the year of the cited publication, so the original samples cannot
support the main result.

## Data

Kenneth R. French Data Library, US and Developed ex US, monthly, value-weighted
portfolio returns, to October 2026 or the last month common to the files a test
uses. Files: 49 industries; five factors (2x3); momentum factor; short-term
reversal factor; portfolios formed on book-to-market, operating profitability
and variance; Developed ex US five factors and momentum factor.

These are research portfolios of individual stocks, not products a reader can
buy. History is revised by the provider; the snapshot is hashed. The library
forbids redistribution. Raw files stay in the ignored `datasets/raw/`; only
summary statistics and figures leave it. Permission for a commercial book must
be confirmed before publication.

## Tests

No parameter is searched. Each test has one rule and one primary measure.

| ID | Rule | Main window starts | Primary measure | Evidence |
|---|---|---|---|---|
| C26-MKT-01 | 49 industries, 12-month return skipping one month; long top nine, short bottom nine, monthly | 2000-01 | net mean > 0 | Moskowitz and Grinblatt (1999) |
| C25-MKT-01 | Hold each of 49 industries at 1/49 when its own 12-month return is positive, otherwise Treasury bills | 2013-01 | net Sharpe above equal weight | Moskowitz, Ooi and Pedersen (2012), documented on futures, so a weaker match |
| C27-MKT-01 | US short-term reversal factor | 1991-01 | net mean > 0 | Jegadeesh (1990) |
| C29-MKT-01 | Highest minus lowest book-to-market quintile | 1993-01 | net mean > 0 | Fama and French (1992) |
| C29-MKT-02 | Highest minus lowest operating-profitability quintile | 2014-01 | net mean > 0 | Novy-Marx (2013), who used gross profitability |
| C29-MKT-03 | Lowest-variance quintile, long only | 2007-01 | net Sharpe above the US market | Ang, Hodrick, Xing and Zhang (2006) |
| C29-MKT-04 | One third each in US value, profitability and momentum factors, reset monthly | 2014-01 | net mean > 0 | Asness, Moskowitz and Pedersen (2013); Novy-Marx (2013) |
| C29-MKT-05 | The same combination, Developed ex US | 2014-01 | net mean > 0 | as above |

The mean-reversion test uses stock-level reversal because industries were
reported to continue, not reverse, at one month.

## Costs

Main case: 10 basis points per dollar traded. Also 0 and 25, plus the break-even
cost. Industry tests use the turnover of their own weights, ignoring drift
between rebalances. The provider does not publish holdings, so ready-made
portfolios are charged as if **every holding were replaced** at each
reconstitution: yearly in July for value and profitability, monthly for
momentum, reversal and variance. For a long-short portfolio that is four dollars
traded per dollar of capital, and two for long only. This overstates turnover.
Resetting the factor mix is not charged separately. Benchmarks: equal-weight
industries pay their own trading; the market pays nothing. Borrowing fees,
taxes and market impact are omitted.

## Inference and verdicts

Net mean: one-sided test with Newey-West errors, six lags. Sharpe difference:
one-sided circular block bootstrap, 12-month blocks, 5,000 draws, seed 20261228,
recentred at zero. Holm adjustment across all eight tests.

* **Supported**: primary measure above zero and adjusted p below 0.05.
* **Positive, inconclusive**: above zero, adjusted p of 0.05 or more.
* **Not supported**: zero or below.

## Reporting

All eight results are reported whatever their sign, with the full available
history and the period before the main window as secondary results. Any later
change goes in `amendments.md`, is labelled exploratory, and does not replace a
result here. No result is a forecast or investment advice.

## Not covered

FX carry, stock pairs and option-premium strategies need data not cleared for
this book (forward rates, survivorship-free stock prices, option prices). They
remain untested here; this is not evidence for or against them.
