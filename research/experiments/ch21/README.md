# Chapter 21 reproducibility bundle

Binomial and Trinomial Pricing Models. Two prospective deterministic studies
use synthetic contracts; no historical option quote or trading-profit claim.

- C21-CONV-01: eight European contracts × twelve grids = 96 records, each with
  CRR, grouped-half-step trinomial and adjacent CRR averaging versus BSM.
- C21-STOP-01: three contracts × six grids × two engines = 36 records, each
  with European, quarterly Bermudan and every-grid-date American values.
- 1,432 pre-expiry exercise-node summaries from N=256; three paired fine
  references use CRR 4096 and grouped trinomial 2048.

From the repository root:

    PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch21/run.py
    MPLCONFIGDIR=/tmp/qie-mpl make check PYTHON=.venv/bin/python

manifest.json records the executed input/output SHA-256 hashes, actual
environment, Git HEAD and uncommitted-worktree status. Generated plot
timestamps are omitted. See verification.json for final development checks.
Independent clean-environment replication remains pending.

convergence.csv retains even and odd grids and signed errors. stopping.csv
retains all rights comparisons and differences from both fine references.
boundaries.csv records layer, time, min/max exercised stock and count.
references.csv records both fine values and their difference. Generated
conv1–conv8 and stop1–stop3 TeX/PDF files are inserted into the manuscript.

There is no sampling uncertainty in these deterministic calculations. Figures
show numerical errors or mesh sensitivity, not confidence bands. Fine-grid
American references are not exact continuous-time prices or rigorous bounds.
They share half-step dynamics; the finer CRR permits extra exercise dates.

Boundary reporting excludes expiry, zero-payoff ties and exercise advantages
at or below 1e-12*max(1,K). This affects reporting only, not the pricing maximum.
Missing dates have no qualifying exercised nodes. A plotted node edge is not
an exact or interpolated continuous free boundary.

Python implements both trees, European/American/Bermudan rights and boundary
summaries. C++ implements both trees for European and grid-American vanilla
contracts. Neither implements fixed cash dividends, transaction costs,
stochastic carry, path-dependent contracts or a general volatility surface.

No timing performance claim is made. Linear working memory and quadratic
backward-induction work are derived analytically. Historical validation,
original-text verification of Boyle (1986), independent mathematical,
research/software/editorial review and publication approval remain pending.
