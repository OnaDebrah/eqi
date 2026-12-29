# Chapter 70: order lifecycle, controls, and fault simulations

Chapter 70 addresses paper-to-live operations, idempotency, pre-trade limits, reconciliation, monitoring, circuit breakers, recovery, and controlled rollout. Its C70 experiments use synthetic events and generated price paths. They do not consume order-book data, live broker connections, or licensed market feeds. This is appropriate for testing control logic; it does not measure market execution quality, slippage, queue priority, fill probability, or market impact.

## Registered experiment bundle

The protocol is in `research/experiments/ch70/protocol.md`; parameters and seeds are in `manifest.json`. The bundle uses 50 replications for daily fault scenarios and additional Monte Carlo fixtures for pre-trade tickets, reconciliation cadence, quote-gap monitoring, and latency versus generated price movement.

- **C70-FAULT-01:** With 30% duplicate fill delivery, disabling deduplication creates a 970-share internal-versus-broker position error in the reported scenario; fill-ID deduplication removes that mismatch. Other scenarios inject rejects, disconnects, stale feeds, and price shocks. A blanket staleness rule can block needed risk-reducing action, demonstrating why degraded-mode policy matters.
- **C70-PRETRADE-01:** A US$1 million notional limit rejects 7.2% of legitimate synthetic tickets while catching all generated fat fingers in this run. At US$10 million, the false-reject rate is much lower, but the fat-finger catch rate falls to 98.9%.
- **C70-RECON-01:** Mean peak position drift increases approximately linearly with reconciliation interval, from about 22 shares at one step to 1,300 at 60 steps under the declared fill-loss process.
- **C70-MONITOR-01:** Under exponential quote-gap assumptions, a five-step stale threshold yields a 5.5-step expected detection delay and an estimated 0.695% false-alarm rate per interval.
- **C70-LATENCY-01:** Generated random-walk price movement grows with the square root of delay and matches the declared diffusion calculation; this is not measured latency impact on an actual security.

These are synthetic mechanism demonstrations, not estimates of real execution quality or production reliability. The simulated prices cannot reproduce order-book depth, venue-specific matching, hidden liquidity, auctions, real spreads, or market impact. A future empirical execution study needs timestamped trades and quotes at minimum; order-book depth is required for queue position and depth-sensitive impact questions.

Reproduce the bundle using the command in `research/experiments/ch70/manifest.json` in an environment with the repository's `evoquant` and plotting dependencies. The chapter reports aggregate results and charts; it does not distribute market data.
