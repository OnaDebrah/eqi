# Chapter 28 market-data pairs experiment

Status: completed as exploratory studies using publicly downloadable Yahoo Finance ETF histories. The fixed nine-sector ETF universe is a teaching proxy, not a stock-level replication, and does not provide point-in-time constituent data. Raw bars and row-level derived panels are retained locally; the manuscript reports aggregate statistics and illustrative charts.

## Formation and test design

The nine Select Sector SPDR ETFs (XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY) provide 36 unordered pairs. Formation runs from 2000-01-03 through 2009-12-31 (2,515 shared daily observations). The test begins 2010-01-04 and runs through 2026-12-11. Prices are Yahoo `Adj Close` total-return levels. For each pair, the formation sample estimates a log-price hedge and residual scale and runs an Engle–Granger test. Benjamini–Hochberg correction is applied to all 36 p-values.

Two selection rules, both frozen at the end of formation, are evaluated with the same daily residual-z strategy: enter at `|z| >= 2`, exit on the 0.5 mean-crossing band, stop at `|z| >= 4`, and wait until `|z| < 2` before re-entry after a stop. The distance rule selects the three smallest normalized-total-return distances. The cointegration rule trades all pairs passing the 5% BH false-discovery threshold. Signals are observed at a close, positions are updated at that close, and the new exposure earns returns beginning the next session. Each selected pair receives an equal fixed gross allocation; overlapping ETF weights are netted.

Costs are 0, 10, and 25 bp per dollar traded; short borrow is fixed at 3% annually. The strategy is sized to no more than 100% gross before netting. The comparison window from 2016 onward is a chronological diagnostic, not a preregistered confirmatory holdout.

## Formation result

No pair passed the 5% BH threshold. The lowest nominal cointegration p-value was 0.0093 for XLV/XLY, but its BH-adjusted q-value was 0.334. The distance rule selected XLV/XLY, XLI/XLY, and XLI/XLV from formation data only. This is a direct example of why an unadjusted pairwise p-value should not be treated as confirmation after searching many pairs.

## Test results at 10 bp per dollar traded

| Selection | Period | CAGR | Volatility | Sharpe (0% cash rate) | Maximum drawdown | Entries / exits |
|---|---|---:|---:|---:|---:|---:|
| Distance top three | 2010-01 to 2026-12 | -0.61% | 1.68% | -0.36 | -15.34% | 5 / 5 |
| Distance top three | 2016-01 to 2026-12 | -0.45% | 1.87% | -0.23 | -10.60% | 1 / 2 |
| BH cointegration 5% | 2010-01 to 2026-12 | 0.00% | 0.00% | n/a | 0.00% | 0 / 0 |

The gated strategy holds cash because formation produced no BH-selected pairs. The distance strategy entered only five times in roughly seventeen years. It is not a strong profitability example; it is useful for showing that pair formation, multiple testing, sparse entry signals, and borrow/cost assumptions determine whether an apparent relationship becomes a trade.

These returns are based on adjusted closes, not executable bid/ask quotes. The study omits borrow availability and recalls, legging risk, market impact, margin, financing, taxes, and point-in-time constituents. The low activity and ETF proxy universe sharply limit inference.

## Reproducibility

Run from the repository root with `python datasets/scripts/run_pairs_market_experiment.py`. Machine-readable selections and returns are in ignored `datasets/private/chapter28-pairs-nine-sector-etfs-v1/`; the input Yahoo snapshot is `datasets/raw/market-pilot-20261212T152214Z/`. The versioned runner fixes the universe, formation/test dates, false-discovery rule, thresholds, borrow assumption, and cost sensitivities.

## Structural candidate-pair scan and window-sensitivity illustrations

The structural candidate scan uses Yahoo daily histories through 2026-12-11 for nine illustrative pairs selected from the economic hypotheses above: SPY/IVV, SPY/VOO, IVV/VOO, GOOG/GOOGL, XOM/CVX, WMT/TGT, JPM/BAC, EWA/EWC, and EEM/VWO. For each pair, the common `Adj Close` total-return histories are aligned by date, logged, and tested with the statsmodels Engle--Granger procedure (`trend="c"`, AIC lag selection). Benjamini--Hochberg correction is applied to the nine full-available-window pair p-values. No pair passes 5%; due to shared instruments, dependence assumptions behind BH should not be presumed. The executable analysis is `research/experiments/ch28/scan_candidate_pairs.py`; its outputs are in ignored `datasets/private/chapter28-structural-pair-scan-v1/`.

## Kalman market-data diagnostic

`research/experiments/ch28/run_kalman_market.py` applies a causal two-state intercept/slope filter to Yahoo adjusted-close histories for SPY and IVV. The formation period is 2011-01-03 through 2015-12-31; the locked evaluation period is 2016-01-04 through 2026-12-11 (2,752 observations). Formation OLS initializes the state and estimates the observation variance; `Q=1e-10 I` is fixed for illustration, not selected against evaluation data. The plotted slope and innovations are prior-state estimates/errors. Evaluation pre-update innovation RMSE is 0.000428 log-price units versus 0.004860 for the frozen OLS line; standardized innovation SD is 0.960. This prediction-error diagnostic neither tests profitability nor proves that the residual is a tradable equilibrium. The pair is structurally linked S&P 500 tracker funds. Figure: `research/experiments/ch28/figures/market_kalman_spy_ivv.pdf`; aggregate values: `research/experiments/ch28/kalman_market_summary.csv`.

| Pair | Shared observations | Return correlation | EG p-value | BH q-value |
|---|---:|---:|---:|---:|
| SPY/IVV | 6,681 | 0.9935 | 0.45423 | 0.63251 |
| SPY/VOO | 4,090 | 0.9986 | 0.44791 | 0.63251 |
| IVV/VOO | 4,090 | 0.9989 | 0.16721 | 0.63251 |
| GOOG/GOOGL | 5,615 | 0.9973 | 0.06270 | 0.56430 |
| XOM/CVX | 16,346 | 0.7049 | 0.54237 | 0.63251 |
| WMT/TGT | 13,567 | 0.4017 | 0.56223 | 0.63251 |
| JPM/BAC | 11,781 | 0.6917 | 0.93048 | 0.93048 |
| EWA/EWC | 7,735 | 0.6849 | 0.21557 | 0.63251 |
| EEM/VWO | 5,475 | 0.9789 | 0.46798 | 0.63251 |

For SPY/IVV, the constant-only Engle--Granger p-value varies across retrospective windows: full available history (2000-05-19 through 2026-12-11), 0.45423; 2011--2015, $2.21\times10^{-20}$; 2016--2020, 0.000535; and 2021--2026, 0.08078. This is window-sensitivity evidence, not proof that any one selected window captures a durable relation. The full-history result also changes with series construction and deterministic terms: split-adjusted Close price levels yield p=0.03712 for a constant and p=0.000238 for a constant plus trend; `Adj Close` total-return levels yield p=0.45423 and p=0.62145, respectively. The sensitivity output is `spy_ivv_spec_sensitivity.csv` in the private experiment directory. Price-only and total-return series represent different cash-flow conventions; neither specification is chosen as confirmatory here. A second, economically weaker contrast, QQQ/SPY, has full-period return correlation 0.8540 and p-value 0.27072, while the 2024--2026 window yields 0.03554. The windows and specifications are retrospective and not a confirmatory test family.

The figure is generated by `python research/experiments/ch28/plot_market_illustration.py` and saved as `research/experiments/ch28/figures/market_spy_ivv.pdf`. Adjusted histories are retrospective, not executable quotes. Raw bars and row-level derived panels remain private; the manuscript includes aggregate statistics and an illustrative chart.

## Structural-pair walk-forward strategy illustration

`python research/experiments/ch28/run_structural_walkforward.py` tests all nine candidate pairs on a fixed 2011-01-03 through 2015-12-31 formation window. Engle--Granger tests use the same constant/AIC specification and BH correction across the nine candidates. Only SPY/IVV passes (`p=2.2141e-20`, `q=1.9927e-19`). The estimated hedge, formation residual mean and scale are frozen; evaluation begins 2016-01-04 and runs through 2026-12-11. The strategy uses close-observed scores, next-close execution, entry/exit/stop thresholds 2/0.5/4, one-times gross, and a 3% annual short-borrow assumption. This preserves a chronological selection boundary but is not a preregistered confirmatory study.

| Trading cost (bp per dollar traded) | CAGR | Zero-rate Sharpe | Maximum drawdown | Round trips |
|---:|---:|---:|---:|---:|
| 0 | 0.008% | 0.089 | -0.13% | 4 |
| 1 | 0.0005% | 0.006 | -0.16% | 4 |
| 5 | -0.029% | -0.275 | -0.32% | 4 |
| 10 | -0.066% | -0.488 | -0.72% | 4 |

The result is near zero before costs and negative at 5 and 10 bp. The strategy is sparse (four round trips over the test interval) and uses Yahoo adjusted total-return closes as a research price proxy; costs are scenarios, not measured historical execution. Production work would need raw tradable prices, dividend/share accounting, bid/ask quotes, actual borrow availability and a netted holdings ledger. Machine-readable outputs are kept under ignored `datasets/private/chapter28-structural-walkforward-v1/`. `plot_market_illustration.py` writes the summary cost chart to `research/experiments/ch28/figures/market_spy_ivv_cost_sensitivity.pdf`.
