# Chapter 43 ALFRED point-in-time revision illustration

This exploratory example compares FRED/ALFRED's initial-release-only values
with the current vintage retrieved on 2026-12-12 for series `A191RL1Q225SBEA`,
Real GDP growth (quarter-over-quarter percent change, seasonally adjusted
annual rate). There are 46 matched quarterly observations from 2014Q3 through
2025Q4. Initial-release coverage returned by this product begins in 2014Q3.

Across the matched sample, mean absolute revision is 0.937 percentage points,
median absolute revision 0.600 points, and the 90th percentile 2.000 points.
The maximum is 4.9 points for 2020Q2, where the initial release was -32.9% and
the current vintage is -28.0%. Two quarterly growth observations change sign.
These are series- and sample-specific revision statistics; they do not measure
investment impact.

FRED/ALFRED `output_type=4` supplies initial-release-only observations;
`output_type=1` queried over a single real-time date supplies values as of that
date. The [official observations documentation](https://fred.stlouisfed.org/docs/api/fred/series_observations.html)
describes the output types and vintage parameters. A release-date vintage is
not by itself a vendor-ingestion timestamp or an intraday availability clock.
The chapter does not claim a point-in-time strategy backtest from this series.

The raw snapshot is retained locally under
`datasets/raw/chapter43-alfred-gdp-20261212/`. Rebuild aggregate files from the
repository root without another API request:

```sh
PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
  .venv/bin/python research/experiments/ch43/run_alfred_pit.py
```

Use `--fetch` to refresh the snapshot through the configured `FRED_API_KEY`.
The script writes the revision CSV, selected LaTeX table, PDF figure, metrics,
and a manifest with source and output hashes under `research/experiments/ch43/`.
