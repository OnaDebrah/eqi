# Chapter 48 market-data illustration

This sequential walk-forward example uses cached Yahoo Finance daily
adjusted-close bars for 11 ETF proxies (SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD,
GLD, VNQ, and DBC). The common month-end panel spans 2006-02 through 2026-11.
The outer return period runs from 2014-02 through 2026-11 and contains 154
monthly returns. The incomplete December 2026 month in the source snapshot is
excluded.

At each month-end, each momentum lookback ranks ETFs by trailing total return
and invests equally in the top three for the next month. The comparison is
between a fixed 12-month rule, a selector choosing among 3, 6, 9, and 12 months
from trailing 36 completed candidate returns, and an expanding selector using
all completed candidate returns available to date. Selection uses information
available at that month-end; targets are applied to the following month's
returns. Earlier outer outcomes enter later selection only after their month
has ended.

| Procedure | CAGR | Annualized volatility | Zero-reference Sharpe | Maximum drawdown | Mean monthly gross turnover |
|---|---:|---:|---:|---:|---:|
| Fixed 12-month momentum | 7.5% | 12.1% | 0.66 | -19.9% | 0.47 |
| Rolling 36-month selector | 8.6% | 11.8% | 0.76 | -16.9% | 0.56 |
| Expanding selector | 8.1% | 12.4% | 0.69 | -19.8% | 0.80 |

The rolling selector used 3-, 6-, 9-, and 12-month lookbacks on 40, 33, 47, and
34 occasions. The expanding selector chose 3 months at every evaluated origin.
Turnover is the total absolute change in target weights, so buys and sells are
both counted. The performance statistics are descriptive, not evidence that a
selector is superior.

Returns are gross of spreads, commissions, financing, borrow, taxes, and market
impact. Sharpe uses a zero-return reference and square-root-of-12 scaling. The
ETF universe is composed of current symbols, not point-in-time constituents,
and the adjusted histories are retrospective total-return proxies. Adaptive
selectors update through the outer period, so this is not a single untouched
holdout that remains unused throughout.

The cached input snapshots are stored locally under
`datasets/raw/market-pilot-20261212T152702Z/` and are excluded from manuscript
distribution. Rebuild the table, chart, metrics, and input/output hash manifest
from the repository root with:

```sh
MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch48/run_market_walkforward.py
```

The output bundle is under `research/experiments/ch48/`.
