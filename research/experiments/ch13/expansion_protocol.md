# E13-004: covariance estimation risk
Exploratory synthetic protocol fixed before execution. 100 independent replications per dimension (10, 30, 60), 60 training observations, 120 independent test observations, Gaussian zero-mean returns, covariance 0.3 common correlation and heterogeneous standard deviations 0.1 to 0.3. Compare equal weight, sample GMV when nonsingular (n<60), fixed shrinkage 0.2 and oracle GMV. Primary metric population variance ratio to oracle; secondary held-out variance ratio to population oracle. Report means and Monte Carlo standard errors; no costs, no trading profitability claim. Seed 20261203. No parameter tuning.

## Amendment, 2026-12-28: portable random draws

The first results used NumPy's default Gaussian sampler, whose draws can differ between
linear-algebra libraries for the same seed. The study was rerun once with
`evoquant.sampling.cholesky_multivariate_normal`. Seeds, design, parameters and metrics are
unchanged, and the rerun replaces the earlier results in the chapter. The rerun was made
after the first results were known; it was not chosen for its outcome.
