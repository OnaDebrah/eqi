# C18-VIEWS-01 protocol, version 1

Written before execution on 2026-12-04. This is a synthetic Gaussian
mean-estimation and one-period allocation study, not a historical backtest.
No price histories or realized wealth paths are used. The return moments
are annual decimal excess returns. Utility is mean minus delta/2 variance,
with delta=3, and all compared allocations are long only and fully invested.

Four assets have volatilities (.20,.15,.10,.25), with constant correlation .25.
The benchmark is (.4,.3,.2,.1), pi=3 Sigma benchmark and V=.05 Sigma.
P has rows (1,0,0,0), (0,1,-1,0), (0,0,1,-1).
True mean is drawn from N(pi,V); observations are q=P mu+noise.
Base Omega=diag(diag(P V P')). Eight cells:
1. Baseline, independent unbiased view errors.
2. Precise views: true Omega multiplied by .1.
3. Noisy views: true Omega multiplied by 10.
4. Biased views: add (.03,-.02,.02) to q, but fit unbiased likelihood.
5. Displaced prior: true prior center pi+(.03,-.02,0,.01); fit original pi.
6. Correlated view errors: pairwise correlation .8 with base marginal variances.
7. Duplicate source: append the first P row as fourth row; first/fourth
   view errors correlation .95, other correlations zero.
8. Risk shift: true return covariance becomes
   diag(1.5,.8,1.2,1.4) Sigma diag(1.5,.8,1.2,1.4);
   allocation still uses original Sigma; true mean law and view noise baseline.

80 independent replications per cell. Seed 18000+100*cell+rep, zero-based
cell and rep. No hyperparameter search or stopping based on results.
Six methods:
PRIOR: prior mean and V.
HARD: solve least squares on P and q to obtain its fitted view vector, then
      impose that vector exactly with minimum prior-metric displacement.
      This equals exact views for full row rank P; for duplicate P it projects
      conflicting observations to a consistent target without noise weighting.
BL: Gaussian update with the true view-noise covariance, but the specified
    potentially wrong prior center and zero-bias assumption.
OVER: same update using .05 times the true view-noise covariance.
DIAG: same update discarding off-diagonal view-error covariances.
EQUAL: equal-weight portfolio with no mean forecast or credible interval.

Each mean estimate enters the same known input Sigma and exhaustive simplex
utility solver. The population oracle uses true mean and true return covariance
and the identical simplex. Compare mean RMSE, oracle utility regret, gross
reallocation sum(abs(w-benchmark)), and marginal 95% mean-interval coverage.
Coverage averages four indicators within each replication; standard errors
use independent replication summaries, not 4x80 independent observations.
HARD and EQUAL have no coverage report; EQUAL has no mean-error report.
Report paired regret differences vs PRIOR. Utility and regret are annualized
moment objectives, not achieved trading returns. Turnover is one decision's
gross reallocation, not annualized trading. No costs in the primary objective;
a separate worked cost threshold explains the omitted execution decision.

Hypotheses: calibrated noisy views can improve mean estimation and allocation;
overconfidence can harm coverage and utility; shared sources defeat a diagonal
error model; biased views and a displaced prior challenge a nominal Bayesian
model; known-view covariance does not protect against a wrong risk matrix.
640 independent panels, 3840 method allocations, all retained. BL's known noise
covariance is idealized side information, disclosed rather than estimated
from historical forecast errors. Regret is computed against known population
truth; no historical claims follow.

## Amendment, 2026-12-28: portable random draws

The first results used NumPy's default Gaussian sampler, whose draws can differ between
linear-algebra libraries for the same seed. The study was rerun once with
`evoquant.sampling.cholesky_multivariate_normal`. Seeds, design, parameters and metrics are
unchanged, and the rerun replaces the earlier results in the chapter. The rerun was made
after the first results were known; it was not chosen for its outcome.
