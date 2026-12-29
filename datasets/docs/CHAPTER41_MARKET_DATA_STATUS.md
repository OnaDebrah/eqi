# Chapter 41 market-data illustration

Historical SIP prints were retrieved for SPY, EFA and DBC on 2026-12-11,
09:30–09:35 New York time. The snapshot contains 18,744 SPY prints (2,128,493
shares), 1,481 EFA prints (496,996 shares), and 129 DBC prints (48,623 shares).
SIP quote updates from the same five-minute window were used for a causal,
backward as-of quote match: each print is matched only to a valid quote that
strictly precedes it and is no more than one second old. Above-mid prints are
classified as buy-initiated, below-mid as sell-initiated; exact-midpoint and
unmatched prints remain unclassified.

The resulting signed-volume imbalance proxies are -24.2% (SPY), +9.5% (EFA),
and -88.2% (DBC). About 88.0%, 85.8%, and 82.9% of prints, respectively, were
side-classified. The sign rule is a quote-midpoint proxy, not exchange-reported
aggressor side. The five-minute one-date sample illustrates event-time joins
and measured trade intensity; it does not validate Hawkes parameters, a trading
policy, or strategy profitability.

The earlier IEX trade request timed out. The successful retry used historical
`feed=sip`, an end time 16 minutes before the freshness boundary, and paced
requests below Alpaca's 200-per-minute Basic-plan limit. Alpaca documents the
historical SIP delay and end-time rule in its [market-data overview](https://docs.alpaca.markets/us/docs/about-market-data-api)
and [market-data FAQ](https://docs.alpaca.markets/us/v1.1/docs/market-data-faq).
SIP is consolidated US trade/quote data; it still does not provide full-depth
order-book messages, queue priority, or our own executions.

Raw trades and quotes are retained locally under
`datasets/raw/chapter41-sip-trades-20261211/` and
`datasets/raw/chapter40-sip-quotes-20261211/`. The reproducible analysis script
and hashes are in `research/experiments/ch41/`.

Rebuild aggregate outputs from the repository root without another API request:

```sh
PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
  .venv/bin/python research/experiments/ch41/run_market_illustration.py
```
