# Chapter 30 EUR/USD carry illustration

Status: descriptive market-data illustration, added 2026-12-12. This is not a point-in-time carry backtest or an executable portfolio result.

## Inputs and provenance

- FRED DEXUSEU: daily U.S. dollars per euro reference exchange rate.
- FRED/OECD IR3TIB01EZM156N: monthly euro-area three-month interbank rate.
- FRED/OECD IR3TIB01USM156N: monthly U.S. three-month interbank rate.
- Raw FRED/ALFRED responses, request parameters, retrieval time, and hashes: `datasets/raw/chapter30-fx-rates-20261212T180425Z/`.
- Acquisition: `python datasets/scripts/get_data.py fx`; requires `FRED_API_KEY` in the root `.env`.
- Analysis and figure: `research/experiments/ch30/run_fx_market_illustration.py` and `research/experiments/ch30/fx_carry_market.pdf`.
- Aligned rows and aggregate summary: ignored `datasets/private/chapter30-fx-market-v1/`.

FRED daily FX levels are sampled at the last available observation of each calendar month. The monthly interbank rates are annualized percentages and represent monthly averages. The rate input is lagged two full calendar months relative to each FX return month. The calculation uses the latest available vintage for each observation date, so historical revisions are not reconstructed as a point-in-time information set.

## Calculation and observed summary

With (S_t) in USD per EUR, the monthly funded-notional proxy is

\[
\frac{S_t}{S_{t-1}}\left(1+\frac{i_{EUR,t-2}}{1200}\right)
-\left(1+\frac{i_{USD,t-2}}{1200}\right),
\]

where the rates are annualized percentages. The resulting 322 observations span March 1999--January 2026. Mean lagged interest differential contribution is -0.048% per month; mean spot return is +0.059%; mean funded-notional proxy is +0.012%; 50.3% of monthly proxy observations are negative.

The rate inputs are interbank reference series, not the terms available to a particular investor. DEXUSEU is not an executable quote. The proxy omits forward basis, actual funding, collateral, trading costs, taxes, and market holidays. It illustrates the decomposition and the effect of spot changes; it does not support a profitability claim. OECD attribution is required for the interbank series. See [FRED DEXUSEU](https://fred.stlouisfed.org/series/DEXUSEU), [FRED IR3TIB01EZM156N](https://fred.stlouisfed.org/series/IR3TIB01EZM156N), and [FRED IR3TIB01USM156N](https://fred.stlouisfed.org/series/IR3TIB01USM156N).
