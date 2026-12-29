# Chapter 68: historical ETF strategy-search illustration

Experiment C68-MKT-SEARCH-01 is a preregistered exploratory example of the strategy-search and validation workflow. It uses cached Yahoo Finance adjusted-close bars for SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD, GLD, VNQ, and DBC. Monthly prices are inner-aligned through November 2026; the incomplete December observation is excluded.

The fixed rule ranks the eleven funds by trailing adjusted-price momentum, invests equally in up to the top `k` with positive momentum, and otherwise holds cash. The 35-candidate grid crosses lookbacks of 3, 6, 9, 12, 18, 24, and 36 months with `k` from 1 to 5. All candidates share a 36-month warm-up. The candidate with the highest 2016–2019 validation Sharpe (zero risk-free rate) is selected once. The 2020–2026 holdout is used only for the selected candidate and two fixed references.

The cost scenario is 10 bp per unit one-way turnover, where one-way turnover is half the L1 change in risky-asset and cash weights. Holdout portfolios start from cash and pay entry turnover. This is not a measured cost model.

The validation winner was 36-month momentum selecting one ETF, with a validation Sharpe of 1.38. On the 82-month locked holdout, it returned 6.3% annualized, with 19.6% annualized volatility, a 0.41 Sharpe, and 36.5% maximum drawdown. Equal-weight monthly rebalancing of the same ETFs returned 8.0% annualized (0.70 Sharpe, 21.1% drawdown); SPY buy-and-hold returned 14.4% annualized (0.88 Sharpe, 23.9% drawdown). The selected candidate did not retain a relative advantage. These historical figures are descriptive, not evidence about future returns.

Limitations include a current-product rather than point-in-time universe, one validation/holdout split, a narrow momentum family, no execution simulator, and a stylized cost assumption. No candidate was chosen using holdout results. The case illustrates selection workflow; it does not compare optimizer families or establish alpha.

Reproduce from the repository root with `python3 research/experiments/ch68/run_market_search.py`. The script reads cached JSON bars and writes aggregate JSON, a complete validation candidate CSV, and LaTeX table/figure inputs. It does not export raw price rows.
