# C53-MKT-REGIME-01 — exploratory frozen k-means market-state illustration

This companion market study is exploratory and separate from preregistered synthetic C53-REGIME-02. It uses cached Yahoo adjusted-close histories for SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD, GLD, VNQ and DBC. Common daily log returns begin 2006-02-06. Each monthly feature row uses trailing 63 common trading sessions through month end: annualized SPY volatility, mean off-diagonal correlation across all 11 ETF returns, and annualized average daily cross-sectional return dispersion. Outcomes are next complete calendar month's SPY realized volatility and mean pairwise ETF correlation.

K=2 is fixed for illustration, not selected against future outcomes. Standardization and k-means centroids (50 random starts, seed 530053, maximum 300 iterations) are fit on 104 feature months through December 2014 and frozen for 142 holdout months from January 2015 through October 2026. A cluster is named higher volatility only if its training centroid has higher standardized SPY volatility; names are descriptive and cluster indices otherwise arbitrary. The final partial December 2026 month is omitted.

The higher-volatility cluster contains 11/104 training months and 3/142 holdout months (March–May 2020). Mean next-month SPY volatility is 30.6% annualized for those three months and 14.5% for other holdout assignments. Mean next-month cross-asset correlation is 0.251 in the three-month group versus 0.290 in the remainder. The pattern is descriptive and reactive: the volatility signal is measured through each assigned month end, after that month’s returns have occurred.

Limitations include the survivor/current-symbol ETF universe, common time shocks, overlapping rolling windows, one contiguous high-volatility episode, no dependence-adjusted inference, and no policy or costed-utility study. The input snapshot omits macroeconomic and order-book data.

Reproduce from the cached local snapshot:

```sh
MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch53/run_market.py
```
