# Chapter 47 market-data illustration

This exploratory illustration uses the common daily adjusted-close history of
11 ETF proxies (SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD, GLD, VNQ, and DBC), from
2006-02-06 through 2026-12-11. It tests a fixed family of 77 simple trend
rules: long one ETF when its adjusted close exceeds its trailing simple moving
average, with lookbacks of 20, 40, 60, 100, 150, 200, or 250 sessions; otherwise
the rule holds cash. Signals are delayed one session before returns are
applied. Candidates are compared on the training period through 2016-12-30;
the training Sharpe winner is frozen and evaluated on the holdout from
2017-01-03 through 2026-12-11.

The selected candidate is LQD with a 100-session average. Its conventional
zero-reference annualized Sharpe is 1.01 in training and 0.24 in holdout; its
holdout rank is 59 of the same 77 candidates. LQD buy-and-hold has holdout
Sharpe 0.32. The selected rule has holdout CAGR 1.1% and maximum drawdown
-13.9%, compared with 2.4% and -25.0% for LQD buy-and-hold. These statistics are
descriptive and do not establish strategy skill or profitability.

The ETF universe is composed of current symbols, not a point-in-time or
survivorship-free universe. Adjusted closes are retrospective total-return
proxies; costs, financing, taxes, and market impact are omitted. Sharpe uses a
zero-return reference and square-root-of-252 scaling. Candidates are
correlated, and a single split cannot separate selection effects from changing
market conditions. The holdout should not be reused to tune this family.

Cached source snapshots are in
`datasets/raw/market-pilot-20261212T152702Z/` and are excluded from manuscript
distribution. Rebuild the table, figure, metrics, and hash manifest from the
repository root with:

```sh
MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch47/run_market_validation.py
```

The output bundle is under `research/experiments/ch47/`.
