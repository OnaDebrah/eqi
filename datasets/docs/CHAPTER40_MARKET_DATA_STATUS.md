# Chapter 40 market-data illustration

Historical quotes were retrieved from Alpaca's SIP feed for SPY, EFA and DBC
on 2026-12-11, 09:30–09:35 New York time. The raw snapshot contains 156,209
SPY, 14,237 EFA and 2,597 DBC quote updates. The analysis retains the last
valid, uncrossed quote in each minute, five observations per asset. Median
spreads are 0.57 bp (SPY), 1.02 bp (EFA) and 3.47 bp (DBC). These are displayed
quotes, not captured spreads or execution-cost estimates.

The earlier IEX quote requests timed out. The successful retry used historical
`feed=sip`, with the end time 16 minutes before the allowed freshness boundary
and at most 150 requests per minute. Alpaca's [market-data documentation](https://docs.alpaca.markets/us/docs/about-market-data-api)
describes the Basic plan's real-time IEX restriction and historical SIP access;
its [FAQ](https://docs.alpaca.markets/us/v1.1/docs/market-data-faq) specifies
that the historical request end must be at least 15 minutes old for SIP access
without an upgraded subscription. The fixed sample itself is from the prior
session, well outside that window.

The retrieved SIP messages expose the consolidated best bid and ask, not full
depth. This example does not identify queue position or dealer fills and makes
no profitability claim. The raw snapshot is retained locally at
`datasets/raw/chapter40-sip-quotes-20261211/`; the script and aggregate hashes
are in `research/experiments/ch40/market_sip_manifest.json`.

Rebuild aggregate outputs from the repository root without another API request:

```sh
PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
  .venv/bin/python research/experiments/ch40/run_market_illustration.py
```
