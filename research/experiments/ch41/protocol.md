# Chapter 41 protocol v1 — 2026-12-11

This specification was written before implementation and outcome inspection.
All observations are generated synthetic events. This is not a historical market
study or a replication of the cited literature.

## C41-FEAS-01: flow prediction after delay, depth, and costs

### Event process

Generate 300 independent replications, seeds `410000 + replication`, each 40 s
long on a 1 ms grid. Buy and sell event intensities are conditionally independent
Bernoulli hazards per grid interval, with continuous-time targets

`lambda_buy = mu + x_buy`, `lambda_sell = mu + x_sell`,
`mu = 30/s`, `alpha = 75/s`, `beta = 150/s`.

After each interval, excitation decays by `exp(-beta*dt)` and an event on a side
adds `alpha` to that side's excitation. The linear Hawkes branching ratio is
`alpha/beta = 0.5`, below its stability boundary. If both events occur in one
grid interval, both are retained and signed flow is their difference. Initial
excitation is zero. Midprice starts at 100 and moves by `0.001 * signed_events`
plus a Gaussian increment with volatility `0.001 price-units/sqrt(s)`. The model
is a discretized teaching generator; its sub-millisecond dynamics are not
represented.

### Decision and forecast

Every 10 ms, when the policy has no open position, observe the current two
intensities. Forecast signed event count over a 20 ms holding interval beginning
after latency `d` using the known conditional mean of the symmetric univariate
self-exciting models:

`m_hat(d,H) = (lambda_buy-lambda_sell)*exp(-(beta-alpha)*d)*
              (1-exp(-(beta-alpha)*H))/(beta-alpha)`.

The predicted price move is `0.001*m_hat`. Compare its absolute value with
round-trip execution cost. If the expected edge exceeds cost, submit one unit in
the predicted direction; otherwise do not trade. The direction is frozen at the
decision timestamp. No future event or price observation enters the action.

### Latency, depth, and accounting

Decision-to-arrival latency is `d in {0, 0.005, 0.020}` seconds. Displayed contra
depth is `D in {1, 5, 20}` units. Orders are marketable IOC orders of one unit and
fill fully because all scenarios have `D >= 1`. Round-trip cost is full spread
`0.0001`, two fees of `0.00001`, and linear impact `2*0.00002/D` price units.
The position is closed at mid after 20 ms. Net trade P&L is signed midprice
change from entry to exit minus these execution costs. Each strategy permits
only one open position; decisions while it is open are skipped. There is no
terminal open position.

Depth is an explicit liquidity/cost proxy, not a reconstruction of FIFO priority.
The study contains no historical queue depletion, partial fills, hidden depth,
order cancellation races, or market feedback. These omissions delimit the
interpretation.

### Outcomes and inference

Primary outcome is total net P&L per 40 s path for each of the nine latency/depth
conditions. The policy baseline is no trade, net P&L zero. Each condition uses
paired path-level differences from zero; report two-sided Student intervals with
99.444% marginal coverage, Bonferroni-adjusted for a 95% family-coverage target
over nine conditions. The independent sampling unit is the generated path, not
the decision interval. Secondary results are trade count, forecast MSE for
signed event count, zero-forecast MSE, directional accuracy conditional on a
nonzero realized count, and gross versus net P&L. Intervals describe Monte Carlo
uncertainty conditional on the generator only.

### Reproduction and limits

C++20 implements the generator, forecast, decision rule, path-level accounting,
and checks. Python reads the retained CSV, verifies row and invariant checks,
computes intervals, and writes tables and figures. Seeds, versions, commands,
and hashes are recorded in the manifest. No parameter tuning is permitted after
outcome inspection. There is no historical order-book data, trained model,
capacity estimate, or live performance claim. Review remains pending.
