# Chapter 22 prospective synthetic protocol v1 — 2026-12-10

Declared before executing the studies. These are educational numerical studies,
not historical evidence, exact paper replications, or investment performance.
All trials are retained. No test-set tuning or profitability inference.

C22-FCAST-01: 24 independent replications of each of two daily, zero-mean
return generators: iid Gaussian variance .0001; Gaussian GARCH(1,1) with
omega=.000002, alpha=.08, beta=.90. Seed 22000+rep for iid and 23000+rep
for GARCH. Burn 500, training 1000, evaluation 1000 observations. Fit Gaussian
GARCH to training returns only, using percentage returns for conditioning,
three fixed starts (.05,.90),(.10,.80),(.15,.70), unconditional initial
variance and SLSQP, maxiter=300, ftol=1e-9; preserve all optimizer statuses.
Compare frozen training variance, fixed EWMA(.94), fitted GARCH and oracle
conditional variance. Forecast before reading each evaluation return; then
update state. Loss is log(hhat/htrue)+htrue/hhat-1. Known simulated conditional
variance is the target, not a noisy squared-return proxy. Report means and
95% Student-t intervals across 24 independent replication-level means; these
are Monte Carlo intervals conditional on the generators. Record failures,
never silently remove a replication. No multiple-testing significance claims.

C22-PRICE-01: S=100, r=.03, q=.01, T=.25,1,2 years; K=70,80,...130.
BSM sigma=.20; Merton sigma=.15, lambda=.60, mJ=-.10, deltaJ=.20;
Heston v0=theta=.04, kappa=2, xi=.40, rho=-.70. Price all 63 synthetic
model/contract combinations, invert implied volatility; show prices and IV.
These are mechanism comparisons, not matched-total-variance fits or rankings.
Heston fixed Gauss-Legendre integration (256 nodes, cutoff 200) checked against
512 nodes/cutoff 300. Merton truncation bounded by discounted asset-weighted
Poisson tail <=1e-10 currency units. Heston MC: 40000 independent paths at
32,128,512 steps for T=1,K=100, seed 24000+steps, full-truncation variance
Euler and log-price Euler. Report mean, standard error, 95% normal interval,
mean discounted stock, negative auxiliary-variance update frequency, and
error against quadrature. Independent grid samples; intervals exclude bias.

C22-CAL-01: synthetic Heston prices at maturities .25,1,2 and strikes
80,90,100,110,120 generated with 512 nodes/cutoff 300. Fit five Heston
parameters with 256 nodes/cutoff 200, equal currency-price residual weights.
Bounds: kappa [.2,5], theta [.01,.12], xi [.1,.9], rho [-.95,-.05],
v0 [.01,.12]. Starts (1,.03,.3,-.4,.03), (3,.07,.7,-.8,.07),
(.5,.10,.5,-.2,.10). least_squares max_nfev=150, xtol=ftol=gtol=1e-9.
Retain three fits/statuses and singular values of their price Jacobians.
Hold-out strikes 85,95,105,115 at the same maturities test numerical
interpolation, not temporal generalization. Fixed BSM and Merton parameters
above are not competing calibrated estimators. Repeat calibration for one
prespecified perturbed surface: alternating +/- .01 currency units in quote
order. Perturbation is deterministic, not a sampled microstructure model.
Report parameter movement and held-out RMSE for all six fits, not just best.

No market data, transactions, spreads, fees, trading calendar or net strategy
returns enter these studies. Time is synthetic; 252 periods/year is used only
for daily volatility display. Future historical return/quote experiments need
separate point-in-time manifests, rights checks, locked dates and protocols.
