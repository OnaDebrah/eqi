# C17-MULTI-01, protocol version 1

Written before executing the experiment on 2026-12-04. This is a controlled
synthetic model-comparison study, not a replication of historical factor returns.
No price history or licensed fundamentals are used.

Eight cells: three-factor truth; momentum truth; five-factor truth; six-factor
truth; short training sample; near-collinear profitability and value; shifted
test exposures; zero premium with nonzero omitted-factor variance. Baseline
training length 240 monthly observations, evaluation 240, 24 test assets,
60 independent replications per cell. Short training uses 60 observations.
Seed = 17000 + 100*cell + replication, cell numbered from zero.

Six measured factors are named M,S,H,U,R,C as schematic labels. They have
standard deviations (4,2,2,3,2,2) and means (.5,.2,.3,.4,.25,.2), in monthly
percentage points. Independent Gaussian shocks except near-collinear cell
where R=.98H+.02Z (Z has R's original mean and scale). Asset loadings use
fixed trigonometric coordinates, specified in run.py. Market loading is
1+.2cos(theta); others .6sin((j+1)theta)+.2cos(j theta), j=1..5.
Only truth-design factors have nonzero loadings. Independent residual SD 2.
Shift cell adds .5 to momentum exposure in evaluation. Zero-premium cell
sets all factor means to zero while retaining six-factor truth.

Fit OLS with an intercept to CAPM [M], FF3 [M,S,H], C4 [M,S,H,U],
FF5 [M,S,H,R,C], and SIX [M,S,H,U,R,C]. SIX is a diagnostic union, not
a claim that this is a canonical named model. Identical sample for all models.
Evaluate training residual RMSE, held-out contemporaneous reconstruction RMSE,
RMS training intercept, and population expected-return RMSE of zero-alpha
pricing estimates Bhat times training factor means. Report full replication
ledger, mean and Monte Carlo standard error. Also report paired differences
in test reconstruction against FF3 with standard errors across replications.
Never select a model or change cells after viewing results. 480 simulations,
2400 fitted models; no search or early stopping. Gaussian measurements are
unbounded and cannot be interpreted as limited-liability trading wealth.
No costs apply to a regression diagnostic; a separate worked holdings example
shows cost accounting. No Sharpe or CAGR is computed from synthetic diagnostics.

Hypotheses: omitted active factors worsen reconstruction; extra irrelevant
regressors can raise test error; FF5 can miss momentum; near collinearity can
destabilize named exposures while retaining fitted returns; zero pricing
premiums do not imply zero covariance relevance. All are E3 conditional on
this design. Exact algebraic invariances are tested separately as E1 identities.
