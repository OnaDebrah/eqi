# Chapter 61 market-data illustration

## Experiment record

- **ID:** C61-MKT-TIMING-01
- **Purpose:** Demonstrate symbol linkage and conservative timestamp-to-market-session alignment for alternative text data. No sentiment model or trading rule is estimated.
- **News source:** Alpaca Historical News API. The returned source field identifies Fiscal.ai. The endpoint documentation describes filtering by symbol and time interval, with provider `created_at` timestamps and related symbols.
- **News window:** 2026-06-01 00:00 UTC through 2026-12-12 00:00 UTC; queried symbols AAPL and GOOG; article content was not requested.
- **Observed coverage:** 861 unique articles, 434 linked to AAPL and 427 linked to GOOG at collection; 861 article-symbol links. The analysis matched 432 AAPL and 424 GOOG links; five links fell after the last price session with a following close available.
- **Market prices:** Cached Yahoo Finance adjusted-close histories for AAPL and GOOG, each through 2026-12-11.
- **Join rule:** Convert `created_at` to UTC, then assign each article to the first regular-session close at least 15 minutes after that timestamp. Attach the following close-to-close adjusted return for join diagnostics only.

## Interpretation

The requested interval starts on 1 June at 00:00 UTC, which is the evening of 31 May in US Eastern Time. The coverage chart therefore contains a partial May bucket. In the account's sampled date checks, AAPL queries for 2024 and January 2025 returned no articles, while June–December 2026 coverage was available. This is a recent, uneven slice and cannot support a long-history news backtest.

The API's `created_at` is treated as a provider timestamp proxy, not verified original publication time or strategy receipt time. The 15-minute buffer is a matching convention, not a measured latency guarantee. Multiple articles may map to the same security-session and their subsequent returns are dependent. The next-session return fields in the machine-readable output are descriptive join checks, not event effects. The manuscript reproduces only aggregate counts and a time-coverage chart; article headlines and summaries remain in the local raw snapshot.

## Reproduction

From the repository root, with Alpaca credentials configured locally:

```sh
.venv/bin/python research/experiments/ch61/fetch_alpaca_news.py
MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch61/run_market_illustration.py
```

The local source snapshot is `datasets/raw/chapter61-alpaca-news-2026/`; aggregate outputs and input/output hashes are under `research/experiments/ch61/market/`. The provider's [historical-news documentation](https://docs.alpaca.markets/us/docs/historical-news-data) describes its query and returned article fields.
