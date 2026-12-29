# C20-HEDGE-01 and C20-NUM-01, protocol version 1

Written before execution on 2026-12-04. Synthetic contracts and generated paths;
no historical option quotes or trading-profit claim.

C20-HEDGE-01: sell one cash-settled European call, S0=K=100, risk-free rate .03,
zero dividends, initial premium from BSM using hedge volatility .20. Buy
predictable call delta and finance the remaining cash at the same rate. Use
four nested grids of 4,12,84,252 intervals, sharing the same 252-step price
path within each panel. Final settlement liquidates stock and pays payoff.
Charge proportional fees on initial stock purchase, each rebalance and final
liquidation; finance fees to maturity. No option-sale fee, spreads beyond the
declared fee, margin or default. All are stated limitations.

Eight cells: baseline true GBM vol .20, drift .08, T=1, zero costs;
one-basis-point cost (.0001); ten-basis-point cost (.001);
underestimated volatility (true .30); overestimated volatility (true .15);
higher physical drift .15; compensated log jumps (diffusion vol .15,
intensity 2/year, normal log jump mean -.08, SD .10, price drift .08);
short expiry T=1/12 with one-basis-point cost.
Other parameters remain baseline unless changed. Jump log drift subtracts
lambda*(exp(jump_mean+.5*jump_sd**2)-1). States are generated under physical
dynamics, not under the pricing measure.

60 independent batches of 512 paths in each cell. Seed 20000+100*cell+batch,
zero-based indices. 480 batches, 245760 fine paths, shared across four hedge
grids; 1920 batch/grid records. No selection, search or early stopping.
For each batch report mean gross writer residual, mean net residual, net SD,
net RMSE, mean terminal financed costs, mean traded stock notional as a percentage of S0, and
5th sample percentile of net residual. Tables average those batch summaries
and report their MC standard errors. The average of batch quantiles is not
a pooled VaR; it is a specified tail diagnostic. All currency quantities are
terminal currency units per option on one share. Positive residual benefits
the writer. Within-batch comparisons are paired across grids.

Hypotheses: finer hedging can reduce diffusion replication dispersion, but
increases costs; confidence in a wrong volatility does not make the replication
correct; jumps leave gap risk; short expiry concentrates hedge sensitivity.
Results are conditional E3 evidence, not universal cost-optimal frequencies.

C20-NUM-01: implicit Euler stock-grid call PDE, S=K=100, sigma=.20, T=1,
r=.03, q=0, Smax=400. Grid cells 64,128,256,512, steps 64,256,1024,4096.
The strike is aligned on all grids. Report price, closed-form difference and
grid settings; no elapsed-time performance claim.

IV diagnostic fixes spots 60,80,100,120,160; vols .1,.2,.6; maturities .02,.5,2;
K=100,r=.03,q=.01; calls only. All 45 quotes retained. Invert with bracket
[0,8], price tolerance 1e-9 and vol tolerance 1e-12. Quotes rounded to the
zero-volatility floor are labeled rounded_floor and cannot identify the input
positive volatility; do not count these as accurate volatility recoveries.
Report original quote, true volatility, inversion, residual, vega and status.
Any genuine bracketing or convergence failure remains explicit in the ledger.

Clerical correction after first execution: the stated IV count was 135; the declared 5 x 3 x 3 grid contains 45 quotes. Grid, parameters and analysis are unchanged.
