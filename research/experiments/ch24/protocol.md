# C24-STRUCT-01, C24-SURF-01, C24-HEDGE-01, C24-VRP-01, C24-DISP-01 — protocol v1

Declared before execution, 2026-12-10. All data are synthetic. Nothing here is
historical option evidence, a replication of a published table, or a statement
about achievable returns. Deterministic calculations carry no sampling
uncertainty; Monte Carlo results report replication-level dispersion conditional
on the stated generators. All trials are retained.

## Common objects

Underlying spot 100, continuously compounded rate 3%, zero dividend yield unless
stated, one-year horizon unless stated. Prices are currency per unit underlying.
Option prices and Greeks use the Black--Scholes--Merton formula with the stated
implied volatility; the data-generating process is separate from the pricing
model and is stated in each study.

## C24-STRUCT-01: payoff geometry and terminal distributions

Deterministic. Strategies on spot 100, one year, 20% volatility, 3% rate:
covered call (long stock, short 110 call), protective put (long stock, long 90
put), bull call spread (long 100 call, short 120 call), long straddle and short
straddle at 100. Report net premium, breakevens, maximum loss and maximum gain
on the terminal grid [40,160] with 0.5 spacing. Premia are the model prices.

Monte Carlo. 20000 terminal draws under (a) geometric Brownian motion with 20%
volatility and (b) Merton jumps with 15% diffusion volatility, jump intensity
0.5 per year, log-jump mean -15%, log-jump standard deviation 10%. Seed
240000. Report mean, standard deviation, skewness, 5th percentile and 1%
expected shortfall of terminal profit and loss for each strategy, in currency
per unit underlying. The jump world is a stress generator, not a calibrated
market.

Hypotheses: protection costs premium and truncates the left tail; a covered
call caps upside and retains most of the downside; the jump world widens the
left tail of short-premium strategies beyond the Gaussian quantile.

## C24-SURF-01: implied-volatility surface fitting and static arbitrage

True surface: SVI total variance with, at maturity T, `a=0.02T, b=0.10T,
rho=-0.40, m=-0.02, sigma=0.15`. Maturities 0.25, 0.50, 1.00 and 2.00 years.
Quoted log-moneyness grid -0.8 to 0.8 with 17 points; observed implied
volatilities equal the true values plus independent Gaussian noise with
standard deviation 0.002 (0.2 volatility points), seed 241000. Forward equals
`100*exp(0.03T)`, strikes are `forward*exp(k)`.

For each slice, fit SVI by total-variance least squares (the reference
implementation), then compute fitted prices at the same strikes. Report the
in-sample root-mean-square error in volatility points; the number of negative
implied densities (butterfly arbitrage) in the raw noisy quote strip and in the
fitted strip, using the Breeden--Litzenberger second difference with rate 3%;
and the minimum implied density. On a common strike grid, check calendar
monotonicity of fitted call prices across the four maturities and report the
number of violations. The fit is unconstrained in shape, so violations are a
finding, not a bug to hide.

Hypothesis: the parametric fit reduces but does not eliminate butterfly
violations, and independently fitted slices need not be calendar-consistent.

## C24-HEDGE-01: delta hedging, gamma scalping and costs

Short one at-the-money call and one at-the-money put (a short straddle),
delta-hedged with the underlying at 21, 63 and 252 equally spaced rebalance
dates over one year. Paths: geometric Brownian motion with 20% realized
volatility, 5000 paths, seed 242000. Proportional costs of 0, 1, 5 and 10 basis
points of traded notional. Implied volatility 20% for marking and hedging, so
the gross gamma profit and loss should be centred near zero; the study reports
whether it is. A separate run marks and hedges at 15% implied volatility against
20% realized volatility to measure the sign of the gamma profit and loss.

Report mean, standard deviation and 5th percentile of net profit and loss per
straddle, and mean cost. Report the implied break-even cost rate at which the
mean net profit and loss is zero for daily rebalancing (linear interpolation in
the cost grid).

Hypothesis: matched-volatility hedging is approximately unbiased before costs,
costs reduce the mean monotonically, and a cheap option sold at 15% against 20%
realized volatility loses for the writer.

## C24-VRP-01: volatility risk premium and tail losses

Implied volatility 20% throughout. Three worlds with 20000 daily paths over one
year, seed 243000: (a) geometric Brownian motion with 15% realized volatility;
(b) geometric Brownian motion with 25% realized volatility; (c) jumps with 15%
diffusion volatility, intensity 1.0, log-jump mean -20%, standard deviation
15%.

Strategies: a short at-the-money straddle held to expiry, and a short variance
swap with fair variance strike 0.04 and vega notional chosen so that one unit
of vega is short. Realized variance uses daily log returns, `sum r^2 / T`.
Report mean, standard deviation, skewness, 1% expected shortfall and minimum
profit and loss. The risk premium is measured as implied variance minus average
realized variance, per world, and is an accounting identity of the generators,
not an empirical estimate.

Hypothesis: short volatility earns a positive mean in the calm world and a
negative skew everywhere; jump risk produces losses beyond the Gaussian 1%
quantile.

## C24-DISP-01: implied correlation and a dispersion trade

Five names, equal weights, single-name implied volatilities 20%, 25%, 30%, 22%
and 28%, each with realized variance equal to its implied variance. The index
implied volatility is set so that implied correlation is exactly 0.60. Realized
correlation takes values 0.20, 0.50 and 0.80. Report implied correlation
implied by index volatilities of 15%, 20% and 25% for the same constituents.

Dispersion trade: short one unit of index vega, long one fifth of a unit of
vega in each name, all variance swaps. Profit and loss per unit of index vega
equals `(K_I^2 - RV_I^2)/(2 K_I)` minus the constituent terms; because each
constituent's realized variance equals its implied variance, only the index
term remains. Report the profit and loss for the three realized correlations.

Hypothesis: the trade is monotone in realized minus implied correlation and
its sign is determined by the correlation assumption, not by the volatility
level.

## Reporting rules

All tables and figures are generated by `run.py`; no number in the manuscript
is typed by hand. `.tex` fragments are tabular bodies. `metrics.json` records
the scalars quoted in prose; `manifest.json` records the git head, library
versions, command and SHA-256 hashes. Reproduce with

    PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
      .venv/bin/python research/experiments/ch24/run.py

Limitations declared in advance: no option quotes, no bid--ask, no borrow, no
early exercise, no American contracts, no dividends, no stochastic volatility
in the path generator, no margin or capacity model, and no claim that any
simulated premium is obtainable.
