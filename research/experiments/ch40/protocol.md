# Chapter 40 protocol v1 — 2026-12-11

This protocol is fixed before simulator implementation and outcome inspection.
All markets are synthetic. No historical market performance or paper replication
is claimed.

## C40-SIM-01: fixed versus inventory-aware quotes under flow toxicity

### Market path
300 independent replications, seeds 400000+rep; 1,000 decision events each.
Initial mid S0=100. Each interval has dt=0.001 and horizon T=1. At event t,
market order flow sign F_t is equally likely -1 (sell pressure) or +1 (buy pressure),
independent across intervals. Efficient-mid change after any fills is
ΔS_t=σ√dt Z_t + α F_t, where Z_t~N(0,1), σ=0.10. F and Z are generated once
per replication and reused by both quote policies and all α scenarios.
Adverse-selection conditions α∈{0,0.001,0.002}. A sell-pressure event can hit a
resting bid; a buy-pressure event can hit a resting ask. The signed-flow price
impact moves fair value in the direction of initiating flow. This is a reduced
form for information revealed by order flow, not a complete order-book model.

### Quotes and fills
Dealer starts flat with cash0=0 and inventory q0=0, integer unit fills, cap
|q|≤3, and no marketable quotes. γ=2, k=10, A=40. Reservation mid
r_t=S_t−q_t γσ²(T−t). Base half-width
h_t=γ⁻¹ log(1+γ/k)+0.5γσ²(T−t). Inventory-aware distances are
δ_bid=h_t+q_tγσ²(T−t), δ_ask=h_t−q_tγσ²(T−t). Fixed policy centers both quotes
on S_t using h_t and omits the inventory skew. Distances are positive for every
reachable inventory under these parameters. A side that would breach the inventory
cap is disabled. At most one fill can occur per event, only on the side hit by F.
Conditional fill probability is 1−exp(−A exp(−kδ)dt). Fill randomness is independent
uniform noise, separate by policy, with fixed seeds. No fill is selected using a
future price move. The same contemporaneous flow sign that reaches the quote moves
the efficient mid by αF.

Quotes are fixed at the start of the event. On bid fill, dealer buys one at
S−δ_bid; on ask fill, dealer sells one at S+δ_ask. Each fill pays fee 0.0002
price units. Cash and inventory update before the mid moves. Marked wealth is
cash+qS. At horizon, inventory is liquidated at mid with a charge 0.01 per unit
plus 0.0002 fee. Initial notional for normalization is S0*Qmax=300 dollars.
No rebates, funding, latency, hidden depth, queue priority, partial fills, or
cross-venue hedging are modeled. Integer inventory, terminal liquidation and all
charges are retained. The discretized Poisson hazard is exact for at most one
eligible fill in an interval conditional on the flow sign; the flow sign itself
is a one-event abstraction.

### Estimands and analysis
Primary outcome is terminal net P&L per replication, normalized to initial notional
and expressed in basis points. Primary comparison is inventory-aware minus fixed
policy within each α regime, paired on the common path. For three comparisons,
report two-sided 98.333% Student intervals, Bonferroni family coverage 95% under
the interval assumptions. Secondary descriptive outcomes: gross/net P&L, fills,
spread capture before mid moves, fees, terminal liquidation charge, absolute
terminal inventory, maximum absolute inventory, time-integrated q², and drawdown
of marked net equity. Also report paired changes in each policy across α as
sensitivity descriptions, not extra confirmatory tests.

Retain all 1,800 policy/scenario/replication rows and prespecified example paths.
No parameters are tuned to results. Reject any path with non-finite accounting;
never drop it silently. Hypothesis: inventory skew reduces inventory exposure
and can improve risk-adjusted outcomes; higher flow impact erodes gross spread
capture. Neither direction nor statistical significance is guaranteed. Costs,
fill intensities and impact are illustrative assumptions, not venue estimates.

## Software and reproducibility
A C++20 event simulator generates per-replication records. Python independently
checks cash/inventory identities, computes paired intervals, and makes figures.
Use common pre-generated exogenous paths; separate deterministic fill RNG streams
for each policy. Record compiler, standard library environment, Python versions,
seeds, commands, Git revision, input and output hashes. Exact tolerances are stated
in tests and validation. Complexity is O(RTN) for R replications, T events and
constant two-policy count; working memory O(T) per replication. Independent
source review, venue-data validation and publication sign-off remain pending.
