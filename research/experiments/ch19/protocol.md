# C19-GBM-01 and C19-BRIDGE-01, protocol version 1

Written before execution on 2026-12-04. All data synthetic; no historical
prices, trading performance or independent review is claimed.

C19-GBM-01 fixes eight designs, 80 independent replications each. Baseline
price drift .08/year, volatility .20/sqrt(year); training 252 observations
over one year and evaluation 252 over the next year. Fit exact Gaussian
log-increment MLE on training only. Cells:
1 baseline GBM; 2 ten-year training (2520 daily observations); 3 weekly
observations (52 over one training year, 52 over one evaluation year);
4 irregular durations independently uniform(.5,1.5), normalized to one year
in each block, 252 per block;
5 independent volatility mixture (.1 with probability .8, .4 with .2);
6 persistent two-state volatility with low-to-high .0125, high-to-low .05,
1000 burn-in steps then uninterrupted train/test state sequence;
7 compound-Poisson log jumps, intensity 3/year, jump mean -.06 and SD .08,
diffusion volatility .1; log increment drift .08-.5*.1**2-3*kappa,
kappa=exp(-.06+.5*.08**2)-1; this keeps mean price growth rate .08;
8 volatility break from .2 in training to .4 in evaluation.
Mixture increments conditionally use (.08-.5*sigma_state**2)dt and
sigma_state sqrt(dt) Z. States are drawn before the increment and independent
of its Z. For non-GBM cells fitted mu is an effective GBM parameter, not
asserted equal to the true arithmetic price drift.
Seeds 19000+100*cell+rep, zero based. Independent random streams per panel.
No search, post-result exclusion or early stopping.

Metrics: fitted annual drift and volatility; held-out coverage of fitted
Gaussian 95% log-increment interval; breach fraction of fitted lower 1%
quantile; excess moment kurtosis of standardized test log increments; lag-one
sample correlation of their squared values (training mean/volatility used).
Report means and Monte Carlo standard errors over 80 panel summaries.
QQ plot: per-panel empirical standardized quantiles at .01 through .99,
median and 5th/95th percentiles across panels against normal quantiles.
Pointwise descriptive bands, not confidence bands.
Hypotheses: longer span improves drift estimation; dense sampling over a fixed
span does not create drift information; marginal mixtures and persistent
volatility require distinct diagnostics; jumps and risk shifts challenge
Gaussian predictive intervals. No hypothesis rejection threshold is selected.

C19-BRIDGE-01 fixes 80 independent batches of 1024 paths each, S0=100,
barrier=80, mu=.08, sigma=.30, T=1. Use 252 fine increments, aggregate the
same Brownian paths to 4,12,84,252 intervals. Seed 199000+batch. Compare
grid endpoint crossing with bridge-conditional continuous crossing
1-product(1-p_segment) and the analytic continuous first-passage probability.
The bridge estimator integrates unobserved bridges; no bridge Bernoulli draws.
Retain per-batch estimates and paired bridge-minus-grid differences with
Monte Carlo SE across independent batches. Nested grids allow monotonicity
checks for endpoint monitoring. Hypothesis: grid monitoring misses crossings;
bridge conditioning removes monitoring bias under constant-parameter GBM.
There are 81920 fine paths, shared across resolutions, not independent samples
at each resolution. No continuous-bridge assertion is applied to jump or
stochastic-volatility cells.
