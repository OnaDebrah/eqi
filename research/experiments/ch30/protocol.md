# Chapter 30 synthetic protocol v1 — 2026-12-10

Declared in this authoring session before implementing or running these studies.
Educational synthetic evidence only; no historical replication or profitability claim.
Fixed parameters and full reporting; no tuning on evaluation results.

## C30-CARRY-01: deterministic identities

FX: spot home/foreign 1.10, home rate .02, foreign rate .06, horizon one year;
foreign terminal spot 1.10,1.05,1.00. Covered forward S*(1+home)/(1+foreign).
Compute funded foreign-deposit excess payoff per unit home capital, carry,
spot contribution, interaction, and covered payoff. Futures: a long contract
bought for 95 with terminal spot 90,100,105 and multiplier 10. Separate
convergence-at-unchanged-spot from surprise spot moves. Zero-coupon bond:
initial maturity five years, continuous yield .04, face 100; one year later
remaining-maturity yield .035, .04, .05; funding .02 continuously compounded.
Record exact price ratios and carry/roll decomposition with fixed initial curve.

## C30-SEASON-01: selection under the null

300 independent samples, each 1200 iid N(0,.01^2) synthetic daily returns;
seed 300100 + replication. First 600 observations are development, last 600
locked evaluation. Search 40 cyclic phase rules (periods 5,10,20,40; ten
phases each) and both signs, 80 candidates, including redundant masks.
Each rule holds one unit on half its cycle and cash otherwise. Select by
highest development annualized mean/std (sqrt252), apply identical selected
rule out of sample. Charge five basis points per absolute change in position,
including entry from cash at each segment boundary. Report all candidates,
selected in/out gross and net results and 95% t intervals across independent
replications. No market calendar is implied by these synthetic cycle lengths.

## C30-EVENT-01: event correlation and estimands

500 replications, seed 301000+rep. 100 firms, 20 calendar event dates, five firms
per date; 3-day event window. Abnormal returns = .001 + common date/day shock
N(0,.008^2) + firm/day shock N(0,.012^2). Date clusters independent, firms within
a date correlated. Oracle benchmark zero: no market-model estimation error.
Compute each firm's 3-day CAR, sample mean CAR, naive firm SE, and SE from
20 independent date-cluster means. Report average estimates, mean SEs and
95% interval coverage of true CAR .003 (t99 for naive, t19 for clusters).
This compares uncertainty estimates for the same estimand, not a trading rule.

## C30-INTEGRATE-01: common risk and cost treatment

40 replications, seed 302000+rep; 1512 synthetic daily periods, first 252
initialization, final 1260 evaluation. Three sleeve signals known before each
period: carry +1; season sign(sin(2*pi*(t+.5)/20)); event random +/-1 for
three sessions (positions 10,11,12 in each 20-period block), otherwise 0.
Event sign is observed at the preceding execution decision, not inferred from
the period return. It is an abstract post-announcement signal; the announcement
jump is excluded. No overlapping event positions.

Shared shock zc and separate zi are iid standard normal. Underlying unit
excess-return innovations = .006*zc + .006*zi. At each date an independent
Bernoulli(.003) crisis subtracts .08 from carry, .03 from seasonal underlying,
and .03 from event underlying. Carry adds .00035; seasonal underlying adds
.00030*season_signal; event underlying adds .0010*event_signal. Unit sleeve
return = signal*underlying. Annual risk target 10%, estimated from the
preceding 63 unit-sleeve returns only, sample sd, 252 convention, leverage cap2.
Fixed floor on annual estimated volatility .02; no parameter selection.
Exposure = signal*min(2,.10/max(.02,forecast_vol)). Turnover is absolute
exposure change for daily-reset synthetic excess-return swaps per unit current
NAV. Charge 0,5,20 bp per traded exposure, plus final liquidation in the last
period. Initial evaluation exposure is zero. Financing is already removed in
these unit excess returns; extra funding is not charged twice. This is a
stylized fully collateralized sleeve model, not actual spot/futures accounting.

Equal-budget combination puts one third NAV in each sleeve with daily reset;
costs sum sleeve turnover/3 (no assumed cross-instrument netting). Report each
sleeve and combined annualized mean, volatility, conventional Sharpe, maximum
drawdown of collateral account with zero cash rate, turnover, worst day, and
Monte Carlo intervals for net annual mean across replications. Preserve all
replications and cost scenarios. Illustrate replication zero only. No HAC-based
market inference, cost calibration, capacity claim or historical market data.
