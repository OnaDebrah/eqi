# Chapter 36 protocol — v1, 2026-12-11

Prepared before implementation and observation of results in this authoring session.
All studies are synthetic educational experiments; no historical performance or
replication of a cited paper is claimed. No parameters will be selected using results.

## C36-IDENTITY-01
Verify an exact self-financing two-asset cash ledger and the scalar soft-threshold
solution with quadratic risk and linear turnover cost. Verify a two-period
nonanticipativity example: root exposure in {-1,0,1}, equal-probability next-state
signals ±0.02, per-stage quadratic penalty 0.005*w², transaction charge 0.005*|trade|.
First-period return is the same ±0.02 branch shock, with ex-ante mean zero; root starts flat. The shock and future signals are revealed only at
period two. Compare adapted optimal policy with an explicitly infeasible clairvoyant
root; enumerate all root and branch decisions. No terminal liquidation in this toy.

## C36-MPC-01
60 independent replications, seeds 360000+rep, each 504 days, first126 burn-in and
378 evaluation days. Known before each return: f[t]; next signal = .85*f[t]+N(0,.001²).
Return = f[t]+N(0,.012²). Initialize f[0]=0. No historical calibration.
Daily-reset excess-return swap; zero cash rate; all exposures are per current NAV.
Grid21 equally spaced [-1,1], absolute exposure cap1, daily exposure-change cap.4.
Planning stage reward fhat[k]*w - .5*10*.012²*w² - c*abs(w-prev)
- .0002*(w-prev)². c=5 or20bp. Forecast fhat[k]=rhohat**k*f[t].
Strategies: H1 (myopic), H5 and H10 with rhohat=.85; H10-persistent with rhohat=.98.
Zero terminal value. At the final evaluation dates, horizon shortens to remaining
returns; no required terminal liquidation, and final mark is an open position.
All methods start flat at evaluation. Retain all 60*2*4=480 policy records.
Baselines cash and fixed target .5 under the same .4 daily change limit and costs:
60*2*2=240 records. No fee on merely holding constant daily-reset exposure.
No policy learns parameters. At each date only current signal, prior exposure and
prespecified forecast model enter optimization. New realized signal triggers replanning.
Metrics: arithmetic annual mean, CAGR, volatility, conventional Sharpe (cash undefined),
max drawdown, drawdown duration, annual turnover, cost, mean gross exposure and
mean daily risk-adjusted utility. Annualization252; no liquidation cost is hidden.
Primary comparisons: paired H5 minus H1 and H10 minus H1 annual mean at each cost.
Report replication-level t intervals; four primary comparisons use Bonferroni
98.75% intervals for 95% family coverage. All other comparisons descriptive.
Expected information: horizon can amortize entry costs but forecast error can erase
benefit. No directional performance claim is guaranteed. Retain negative results.

## C36-PARETO-01
Deterministic three-period forecast (.004,.003,-.002), initial0, grid21, dailychange
cap.4, risk aversion10, variance.012², quadratic impact.0002. Enumerate all feasible
paths; retain total expected gross return, quadratic risk and absolute turnover.
Find nondominated paths maximizing return and minimizing risk and turnover.
For17 linear turnover penalties uniformly spaced 0 to.004, solve the exact grid DP;
record all paths and compare against exhaustive maximum objective. Show the discrete
frontier without claiming weighted sums recover every nonconvex efficient point.

## C36-TERMINAL-01
Same three-period instance, c=.0005. Compare terminal value0 with terminal penalty
-.003*abs(final exposure), preserving all intermediate data. This illustrates
boundary-condition sensitivity; terminal penalty is not an empirically estimated
continuation value. No claim that more penalty is universally better.

## Execution and limitations
Python float64 with NumPy/SciPy; C++20 scalar threshold and exact grid DP companion.
Tie rule: first increasing-grid maximizer. Feasibility tolerance1e-12; cross-language
objective tolerance1e-12 for small normalized fixtures. Record versions, seeds,
command, git HEAD, code/protocol/output hashes and solver residuals. Retain all trials.
Complexity O(H*M²), O(H*M) reconstruction storage; no timing superiority claims.
No production cash-security ledger, market impact calibration, liquidity, funding,
short borrow, margin calls, taxes, or historical data. Gaussian returns are unbounded;
reject insolvency in reported metrics rather than silently clipping observations.
Independent mathematical, software, rights and research review remains pending.
