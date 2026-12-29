# Chapter 39 market illustration

This illustration uses Yahoo Finance one-hour OHLCV bars for SPY, EFA and DBC
from 2024-12-12 through 2026-12-11. The three ETFs span the high, middle and low
median dollar-volume groups selected in Chapter 38. The local raw snapshot is
`datasets/raw/chapter39-intraday-20261212/`; it contains 3,486 hourly bars for
each symbol.

After filtering to complete regular sessions with seven hourly bars, the
sample contains 495 sessions per ETF. The first 330 sessions estimate median
hourly volume-share weights; the last 165 are a chronological holdout. The
training and holdout profiles' total-variation distances are 2.7% (SPY), 3.9%
(EFA), and 10.4% (DBC). Early closes and incomplete sessions are excluded.

The chapter uses the training profiles to make VWAP's time weights concrete.
It does not claim that these weights reduce realized execution costs. Hourly
bars do not provide quotes, trade direction, queue position, parent orders,
fills, or implementation shortfall. Execution cost and frontier results in the
chapter remain synthetic.

Rebuild aggregate outputs from the repository root without a network request:

```sh
PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
  .venv/bin/python research/experiments/ch39/run_market_illustration.py
```

Refresh the local Yahoo snapshot by adding `--fetch`. The output manifest
records source, dates, row counts, and hashes. The analysis script applies the
chronological split and writes the profile table, figure, and JSON metrics in
`research/experiments/ch39/`.
