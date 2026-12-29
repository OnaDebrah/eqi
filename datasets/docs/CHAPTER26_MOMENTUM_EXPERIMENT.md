# Chapter 26 market-data momentum illustrations

Status: exploratory private experiments. The universe definitions follow the chapter's distinction between cross-sectional and time-series momentum. They were fixed for pedagogical fit rather than selected from observed performance. Results are not evidence of a general momentum premium.

## Data panels

- **Cross-sectional sector panel:** nine established Select Sector SPDR ETFs: XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, and XLY. Yahoo returned 7,036 daily rows for each, 1998-12-22 through 2026-12-11. The common portfolio test starts in January 2000 after history and signal warmup.
- **Multi-asset time-series panel:** SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD, GLD, VNQ, and DBC. The common signal-eligible monthly sample is March 2007 through November 2026. December 2026 is excluded because the source ends on December 11.

All inputs and derived panels remain in ignored private directories. Yahoo `Adj Close` is used to calculate daily total returns and monthly compounded returns. No raw or derived market data are to be distributed.

## Strategies

1. **Cross-sectional 12–1 momentum:** each month, compound the prior 12 monthly returns while skipping the most recently completed month; equally weight the top three sectors long and bottom three short, for 50% long and 50% short gross exposure. Compare with an equal-weight long-only sector portfolio.
2. **Time-series momentum:** for each ETF, go long when its prior 12 completed monthly total returns compound above zero; equal-weight the positive-signal assets and hold cash for negative signals. Compare with an equal-weight buy-and-hold portfolio across all eleven ETFs.

Both use monthly close-to-close returns, zero return on cash, and cost sensitivities of 0, 5, 10, and 25 bp per dollar traded. The holdout view starts in 2016, applies signals using prior data, and resets weights to zero at the holdout boundary so entry turnover is charged. The 2016 window is a chronological diagnostic, but it was not preregistered before the earlier pilot work; treat it as exploratory rather than confirmatory.

## Results at 10 bp per dollar traded

| Universe and period | Strategy | CAGR | Volatility | Sharpe (0% cash rate) | Maximum drawdown |
|---|---|---:|---:|---:|---:|
| Sectors, 2000-01 to 2026-11 | Equal-weight sectors | 8.84% | 14.69% | 0.65 | -49.12% |
| Sectors, 2000-01 to 2026-11 | Top-three / bottom-three | -0.45% | 7.01% | -0.03 | -28.23% |
| Sectors, 2016-01 to 2026-11 | Equal-weight sectors | 13.03% | 14.56% | 0.92 | -23.60% |
| Sectors, 2016-01 to 2026-11 | Top-three / bottom-three | -0.07% | 7.01% | 0.03 | -15.65% |
| Multi-asset, 2007-03 to 2026-11 | Equal-weight buy-and-hold | 7.04% | 11.22% | 0.66 | -34.21% |
| Multi-asset, 2007-03 to 2026-11 | 12-month time-series momentum | 6.22% | 10.46% | 0.63 | -26.03% |
| Multi-asset, 2016-01 to 2026-11 | Equal-weight buy-and-hold | 8.58% | 10.47% | 0.84 | -21.06% |
| Multi-asset, 2016-01 to 2026-11 | 12-month time-series momentum | 4.84% | 10.33% | 0.51 | -26.03% |

These fixed tests do not show a return advantage over their simple benchmarks. Time-series momentum has lower full-sample drawdown in the multi-asset panel, but did not improve CAGR or holdout drawdown. The sector long–short rule also has lower drawdown, alongside near-zero or negative net returns. The long–short and long-only portfolios have different net exposures, so their return metrics should not be read as a clean capital-matched contest.

## Chapter use and limits

For Chapter 26, the strongest data-backed illustration is a **risk and exposure comparison**, not a claim that momentum wins: show the complete multi-asset time-series portfolio next to equal-weight buy-and-hold, then use the sector long–short result to explain how universe breadth, implementation, and costs can erase a plausible signal. Do not select one winning ETF from this panel after reviewing its full history.

The private NAV/drawdown figure is `datasets/private/multiasset-tsmom-eleven-etfs-v1/chapter26_multiasset_tsmom_nav_drawdown.png`; it marks the 2016 chronological window and uses the 10 bp case. It shows the full-sample drawdown reduction and the weaker 2016-onward result without hiding the reversal in relative performance.

These ETFs are proxies, not individual stocks or futures total-return indices. Their inception dates, fees, tracking error, changing liquidity, and survivorship constrain inference. The test omits point-in-time constituents, borrow costs, cash yield, financing, taxes, and market impact. Yahoo-adjusted history is retrospective. The results are exploratory and do not support investment conclusions.

## Reproducibility

- Yahoo raw snapshot: `datasets/raw/market-pilot-20261212T151940Z` is a failed sandbox attempt with empty payloads and is marked `failed_network_attempt_do_not_use`.
- Valid sector snapshot: `datasets/raw/market-pilot-20261212T152214Z`.
- Valid diversified ETF snapshot: `datasets/raw/market-pilot-20261212T152702Z`.
- Sector return panel and experiment: `datasets/private/market-returns-market-pilot-20261212T152214Z-yahoo-only/` and `datasets/private/sector-momentum-12-1-nine-etfs-v1/`.
- Multi-asset return panel and experiment: `datasets/private/market-returns-market-pilot-20261212T152702Z-yahoo-only/` and `datasets/private/multiasset-tsmom-eleven-etfs-v1/`.
- Runners: `datasets/scripts/run_sector_momentum.py` and `datasets/scripts/run_multiasset_tsmom.py`.
- Figure generator: `datasets/scripts/plot_chapter26_momentum.py`.
