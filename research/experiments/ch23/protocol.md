# C23-CURVE-01, C23-CAL-01, C23-HEDGE-01, C23-CREDIT-01 — protocol v1

Declared before execution, 2026-12-10. All data are synthetic and generated from
the stated parameters. Nothing in this directory is historical market evidence,
a replication of a published table, or a statement about achievable returns.
Deterministic calculations carry no sampling uncertainty; Monte Carlo studies
report replication-level dispersion conditional on the quoted generators. All
trials are retained. No result is selected after inspection.

## Common objects

True zero curve: Svensson with `b0=0.045, b1=-0.022, b2=-0.012, b3=0.018,
lambda1=1.2, lambda2=6.0`, evaluated on a display grid `tau = 0.5, 0.51, ...,
30`. Par-bond pillars are annual, `tau = 1, ..., 10`; a par coupon is computed
with `par_coupon` from the true zeros at and before its pillar, so the ten par
bonds are mutually consistent by construction. The instantaneous forward curve
is `f(0,tau) = y(tau) + tau * dy/dtau`, differentiated analytically from the
Svensson coefficients (no finite differences).

## C23-CURVE-01: bootstrap consistency and quote-noise sensitivity

Part A (deterministic). Bootstrap zeros from the noise-free par coupons and
report the maximum absolute deviation from the true zero curve over the pillars,
plus the maximum absolute repricing error of the par bonds. Claim under test:
this error is at solver precision, because the bootstrap and the quote
construction use the same cash-flow dates and the same interpolation-free
assumption.

Part B (Monte Carlo). 100 replications, seed `230100 + replication`. In each
replication, add independent Gaussian noise with standard deviation 5e-5 (0.5
basis point) to the ten par coupons, bootstrap, then fit Nelson-Siegel and
Svensson to the ten bootstrapped zero rates by least squares in rate space
(`fit_nelson_siegel`, `fit_svensson`, deterministic starts). Report across
replications: root-mean-square error of the fitted curve against the true curve
on the full display grid; the 10-year zero-rate error; parameter bias for
`beta0, beta1, beta2`; and the fraction of fits in which the estimated
`lambda` lies within 1% of a bound. The display grid extends to 30 years while
the quotes end at 10 years, so the reported error includes extrapolation; this
is deliberate and is reported separately for the in-pillar region (0.5 to 10
years) and the extrapolation region (10 to 30 years). No claim is made that one
parametric family dominates; the comparison is descriptive.

## C23-CAL-01: short-rate parameter recovery

Vasicek truth: `r0=0.02, kappa=0.8, theta=0.035, sigma=0.012`, horizon 10 years,
252 steps per year (2520 steps), exact AR(1) transitions, seed `232000 +
replication`, 100 replications, one path per replication. Estimate
`(kappa, theta, sigma)` by the OLS estimator (`vasicek_ols`) and report mean,
bias, root-mean-square error and a 95% Student-t interval half-width across the
100 replication-level estimates. Also report the 10-year zero yield computed
from estimated parameters minus the yield from true parameters, in basis
points.

CIR truth: `r0=0.02, kappa=1.0, theta=0.05, sigma=0.06` (Feller condition
`2*kappa*theta = 0.10 >= 0.0036`), same horizon and step count, full-truncation
Euler simulation, seed `233000 + replication`, 100 replications. Estimate by
`cir_moment_fit` and report the same statistics. Report the fraction of
simulated path-steps that hit the zero boundary, because full truncation is a
biased sampler and that fraction is the diagnostic.

Pricing check (deterministic + Monte Carlo). For the Vasicek truth, compare the
closed-form 5-year zero price with the mean of `exp(-integral of r)` over 20000
simulated paths at 252 steps per year, seed `234000`, using trapezoidal
integration. Report the difference in basis points and the Monte Carlo standard
error. The difference is expected to be dominated by the O(dt^2) trapezoidal
bias, not by sampling; the two are reported separately and neither is called an
error of the closed form.

Hull-White check (deterministic). With the true curve, `a=0.05, sigma=0.01`,
`r0 = f(0,0)`, evaluate `hull_white_zero_price` at `t=0` for 60 maturities and
report the maximum absolute repricing error against the input curve. The claim
under test is exact curve reproduction to floating-point precision, because the
formula is fitted to that curve by construction. At `t=3`, report the price for
maturities 3.5 to 30 and verify positivity and monotonicity in maturity; no
comparison with market prices is made.

## C23-HEDGE-01: duration and convexity approximation, and hedges

Instrument: 10-year annual 4% coupon bond, face 100, flat 4% continuously
compounded zero curve, so the bond trades at par. The yield-based risk table
uses `bond_risk` at a 4% annual yield-to-maturity; every shock and hedge below
uses zero-rate sensitivities computed from the same discounted cash flows, so
that repricing and approximation share one compounding convention. Mixing a
yield-to-maturity duration with a zero-curve shift is not permitted in the
study.

Part A (deterministic). Parallel yield shocks of
`-200, -100, -50, -10, +10, +50, +100, +200` basis points. Report exact
repricing error, first-order (modified duration) error and second-order
(duration plus convexity) error, in basis points of the initial price.

Part B (deterministic). Curve shocks applied to zero rates, with the 2-year
point moved and the 10-year point fixed, linear in maturity between them and
constant outside (a twist). Report the exact price change and the two
approximations, using the same bond.

Part C (deterministic). Hedge the 10-year bond with (i) a DV01-neutral position
in a 5-year 3% coupon bond, and (ii) a position in the 5-year and 2-year bonds
solving two equations for DV01 and convexity neutrality. Report residual profit
and loss under a parallel +100 basis point shock and under the twist of Part B,
as a percentage of the initial 10-year position value. Report hedge notionals.
Residuals are expected to be non-zero under the twist; the study measures the
size, it does not claim a superior hedge.

## C23-CREDIT-01: structural and reduced-form credit spreads

Merton inputs: `V=100`, `D=80`, `r=0.03`, `sigma in {0.15, 0.25, 0.40}`,
maturities 1 to 10 years. Report spreads in basis points at 1, 3, 5 and 10
years, and the equity value and risk-neutral default probability at 5 years.

Reduced form: annual premium dates 1 to 10, recovery `R=0.4`, flat hazard. The
flat hazard is calibrated to reproduce the 5-year Merton spread under the
chapter's illustrative par-spread convention (annual premium dates 1 to 5,
continuous protection, no accrual on default) using `implied_hazard_rate`.
Report the calibrated hazard and the two term structures side by side. Both
match at 5 years by construction; the comparison is about shape elsewhere, and
is an identification illustration, not a test of which model is true.

Recovery sensitivity: hold the calibrated hazard at the value above and report
5-year par spreads for `R in {0.0, 0.2, 0.4, 0.6}` on the annual 1-to-5
schedule, with the Merton spread for reference.

## Reporting rules

Every table is generated by `run.py`; no number in the manuscript is typed by
hand. The `.tex` fragments are tabular bodies without captions. Figures are
vector PDFs generated from the same run. `metrics.json` records the scalars
quoted in the prose. `manifest.json` records the git head, worktree status,
library versions, command, and SHA-256 hashes of inputs and outputs. The
experiment is reproducible with

    PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
      .venv/bin/python research/experiments/ch23/run.py

Limitations declared in advance: no historical curve, no credit event data, no
day-count or settlement conventions, no swaption or CDS quote conventions, no
liquidity or basis effects, and no claim that any calibrated parameter is
stable out of sample.
