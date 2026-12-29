# Chapter 29 ETF proxy illustration

Status: exploratory market-data comparison. It complements, but does not replace, the controlled synthetic stock-characteristic experiments in `research/experiments/ch29/`.

## Data and scope

Yahoo daily adjusted histories were acquired for SPY, VTV, VUG, IWM, QUAL and USMV. Raw data are in the ignored snapshot `datasets/raw/market-pilot-20261212T174050Z/`; derived monthly panels are in `datasets/private/market-returns-market-pilot-20261212T174050Z-yahoo-only/`. The comparison runs from August 2013 through December 2026, 161 monthly returns, with common levels from July 2013. The common start is set by QUAL's inception.

Style labels are product proxies: VTV is large-cap value, VUG large-cap growth context, IWM the small-cap segment (not a pure SMB factor), QUAL a quality-screened mandate, USMV a minimum-volatility mandate, and SPY the S&P 500 benchmark. The four-sleeve basket holds VTV, IWM, QUAL and USMV at equal weights and rebalances monthly. It is long-only and compared with buy-and-hold SPY.

Monthly returns use each fund's Yahoo `Adj Close` total-return basis. The basket charges 0, 10 and 25 basis points per dollar traded on initial deployment and monthly gross turnover. These are illustrative cost scenarios, not observed fills. Expense ratios and index rules are embedded in fund returns.

## Results

| Portfolio | CAGR | Annualized volatility | Zero-rate Sharpe | Maximum drawdown |
|---|---:|---:|---:|---:|
| SPY buy-and-hold | 13.12% | 14.35% | 0.935 | -23.93% |
| VTV buy-and-hold | 11.38% | 13.79% | 0.854 | -25.03% |
| VUG buy-and-hold | 14.86% | 17.23% | 0.894 | -33.16% |
| IWM buy-and-hold | 8.56% | 19.43% | 0.521 | -32.29% |
| QUAL buy-and-hold | 12.86% | 14.49% | 0.911 | -27.78% |
| USMV buy-and-hold | 10.47% | 11.55% | 0.923 | -19.06% |
| Equal-weight basket, 0 bp | 11.00% | 13.89% | 0.824 | -23.11% |
| Equal-weight basket, 10 bp | 10.97% | 13.89% | 0.822 | -23.11% |
| Equal-weight basket, 25 bp | 10.93% | 13.89% | 0.819 | -23.12% |

The study is about implementation products over one common historical window. It does not identify characteristic premiums, estimate factor exposures, or establish causal effects. No point-in-time fundamentals, stock constituents, delisting returns, borrow or bid/ask data are used. The history is retrospective and the fund universe is conditioned on products that survived through the sample. Do not describe these figures as a factor anomaly replication or evidence of expected future returns.

## Reproduction

From the repository root, run:

```sh
.venv/bin/python research/experiments/ch29/run_etf_proxy.py
```

Machine-readable summaries and wealth paths are saved under ignored `datasets/private/chapter29-etf-proxy-v1/`. Figures are generated in `research/experiments/ch29/figures/` as `market_etf_proxy_paths.pdf` and `market_etf_proxy_costs.pdf`. The manuscript and this note report aggregate results and figures, not row-level observations.
