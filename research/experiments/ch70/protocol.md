# C70 studies — protocol v1

Registered 2026-12-11 before the reported runs. All data are synthetic.

## Shared design

One trading day of 390 steps. The mid price is a geometric random walk with a
per-step volatility of 6 basis points and, in the shock scenario, a −3% jump. The
strategy rebalances every ten steps toward a momentum target of ±20,000 shares and
sends child orders of 500 shares. "Controls" means deduplication on fill
identifiers, pretrade notional/position/collar/rate limits, a kill switch at a
US$2,000 drawdown and a staleness monitor at five steps; "no controls" switches
all of them off. Fifty replications per cell, seeds 7000–7049.

## C70-FAULT-01

Six scenarios: clean, 5% broker rejects, 30% duplicate fills, a 20-step
disconnect at step 120 with a shock at 125, a 15-step stale window at 150 with a
shock at 155, and a shock at 200. Reported: end-of-day internal-versus-broker
position error, and the loss relative to a clean day under the same control
setting. A third arm applies the staleness monitor with risk-reducing orders
allowed through.

## C70-PRETRADE-01

200,000 order tickets. Legitimate sizes are lognormal with a median of 2,000
shares at a US$100 price; 0.1% of tickets are fat fingers with a size multiplier
drawn uniformly from 100 to 5,000. Reported for six notional limits: the share of
legitimate flow rejected and the share of fat fingers caught.

## C70-RECON-01

A child order fills every two steps; 10% of fills never reach the internal book.
Reconciliation runs every c steps and resynchronises. Reported: mean drift at the
moment reconciliation runs, and the mean daily maximum, for c in {1, 5, 15, 30,
60}. Theoretical value: lambda q c / m with lambda = 0.85 x 0.10 and m = 2.

## C70-MONITOR-01

Quote gaps are exponential with a mean of one step. For thresholds S in {2, 5,
10, 20, 40}: expected detection delay S + mu/2 and the false-alarm rate per
interval, exp(-S/mu), estimated on 200,000 draws.

## C70-LATENCY-01

For delays d in {0, 1, 2, 5, 10, 20, 40} steps, the mean absolute log-price move
over d steps in basis points, compared with sigma sqrt(2d/pi).

## Reporting rules

Every table and figure is written by `run.py`; the control set, fault parameters
and seeds are in `manifest.json`. No live, paper or licensed market data were
used, and the results are claims about the controls, not about a market.
