# Chapter 36 — Multi-Period and Multi-Objective Portfolio Optimization


## Deliverables

- `protocol.md`, `run.py`, `manifest.json`:design, implementation and execution record
- `market_protocol.md`, `run_market_illustration.py`:separate walk-forward overlay on existing Yahoo-derived ETF strategy returns
- `trials.csv`, `summary.csv`, `paired.csv`:all720 policy records and summaries
- `tree.csv`:all root choices and branch-optimal continuations
- `pareto_paths.csv`, `weighted_paths.csv`, `terminal.csv`:complete deterministic studies

## Reproduction

From repository root, with the versions recorded in the manifest:

```sh
PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch36/run.py
PYTHONPATH=evoquant/python .venv/bin/python -m unittest discover -s evoquant/tests -p test_multiperiod.py -v
c++ -std=c++20 -O2 -Wall -Wextra -pedantic -I evoquant/cpp/include evoquant/cpp/tests/test_multiperiod.cpp -o /tmp/qie-ch36-cpp
/tmp/qie-ch36-cpp
```

The runner batches independent replications while retaining the scalar planner as an oracle. It
regenerates all synthetic experiment tables and vector figures; simulations can
take several minutes. No network request is required. The separate market runner
uses the existing local Chapter 26 ETF strategy-return panel. The C++ fixture uses
assertions, so do not compile it with NDEBUG.

## Interpretation and boundaries

The primary engine is exact on its scalar finite exposure grid, not a general
continuous multi-asset optimizer. Both Python and C++ implement this constrained
planning problem. Scenario programming, convex/conic methods and mixed-integer
formulations are explained but not implemented as production solvers here.

The MPC comparison uses daily-reset synthetic excess-return swaps per current NAV,
zero cash interest, explicit linear/quadratic trading charges, and an open final
position marked without liquidation. A separate exact dollar-cash fixture shows
why cash-security trades require holdings and price drift. Simulation advantages
are built into a known signal process and are not market profitability evidence.
The separate market overlay is exploratory, uses a simple trailing-mean forecast,
and does not establish a superior planning horizon.
The terminal-penalty study retains its unchanged optimum; it is not tuned after
results to produce a more dramatic example. Four prespecified paired comparisons
use Bonferroni-adjusted intervals. Other comparisons are descriptive.

A server restart interrupted the first simulation attempt before completed
portfolio outputs. The same protocol and seeds were restarted without changing
the selection or reporting rule. No historical sample was opened or optimized for
the synthetic experiments; a separate prespecified overlay uses an existing
Yahoo-derived ETF strategy-return panel. All reported execution and review checks
are local development checks. Independent
review, rights decisions, and clean-environment reproduction remain pending.

Before a completed MPC output was observed, the slow scalar simulation was interrupted and replaced with a batched evaluation of the same recursion. An eighth test checks batched/scalar first-action equality. Protocol parameters and seeds were unchanged.
