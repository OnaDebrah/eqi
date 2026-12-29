# Chapter 30 — Carry, Seasonality and Event-Driven Strategies


## Files

- `protocol.md`: fixed synthetic study design, written before implementation/run.
- `manifest.json`: execution command, environment, code/protocol/output hashes.
- `run_fx_market_illustration.py`: separate FRED/ALFRED EUR/USD and matched-rate market-data illustration; raw-source and limitations note in `datasets/docs/CHAPTER30_FX_MARKET_ILLUSTRATION.md`.

## Reproduction

Run from the repository root in an environment matching `manifest.json`:

```sh
PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch30/run.py
PYTHONPATH=evoquant/python .venv/bin/python -m unittest discover -s evoquant/tests -p test_carry_event.py -v
c++ -std=c++20 -O2 -Wall -Wextra -pedantic -I evoquant/cpp/include evoquant/cpp/tests/test_carry_event.cpp -o /tmp/qie-ch30-cpp
/tmp/qie-ch30-cpp
```

The first command regenerates the synthetic study's tables, figures, trials and manifest using NumPy/SciPy/Matplotlib; it makes no network requests.
The separate market-data runner uses acquired FRED/ALFRED response snapshots
without further network requests. Run the tests with assertions enabled
for C++; the documented compile command does so.

## Interpretation

C30-CARRY-01 evaluates deterministic FX/futures/bond identities. C30-SEASON-01
retains 24,000 candidate records and 300 selected-rule trials under a known null.
Its modest positive mean evaluation gross Sharpe is a retained sampling result,
not an anomaly in the generator. C30-EVENT-01 retains 500 replications comparing
naive and date-cluster uncertainty. C30-INTEGRATE-01 retains 40 paths times four
portfolios times three costs, or 480 records, under common risk rules.

Portfolio results use daily-reset synthetic excess-return swaps per current NAV,
a zero cash rate, and linear exposure-change costs. They do not purport to be
spot-position, futures-margin or earnings-market backtests. The event-study
experiment is not the event-trading sleeve. Inputs deliberately build signal
advantages and crashes into the simulation; their ranking is not discovered
market evidence. Final liquidation is charged in the integration study; the
calendar-null study follows its separately documented segment convention.

All experiment tables and figures come from the runner; the three-period ledger table is a separately worked deterministic example. Same-agent development tests
and source inspection are not independent publication review.
