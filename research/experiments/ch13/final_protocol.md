# Rolling synthetic experiment
30 independent paths, 8 assets, 180 monthly returns, first 60 formation, rebalance every 3 months. Gaussian returns with means .004 to .009, vol .025 to .075, correlation .25 then .65 at month 120. Compare equal, long-only sample GMV, robust turnover-aware allocation with fixed 20% shrinkage, gamma 10, covariance radius .0005, cost .001 and turnover cap .3. All use trailing 60 observations. Charge .001 per unit absolute traded weight at each rebalance, starting from equal weight. Apply cost multiplicatively before return, drift weights after returns. Report mean annualized arithmetic net return, annualized volatility, turnover per rebalance, paired volatility difference standard error. Seed 1302026. Synthetic exploratory protocol, not historical or preregistered.

## Amendment, 2026-12-28: portable random draws

The first results used NumPy's default Gaussian sampler, whose draws can differ between
linear-algebra libraries for the same seed. The study was rerun once with
`evoquant.sampling.cholesky_multivariate_normal`. Seeds, design, parameters and metrics are
unchanged, and the rerun replaces the earlier results in the chapter. The rerun was made
after the first results were known; it was not chosen for its outcome.
