# Chapter 18 reproduction bundle

C18-VIEWS-01 studies synthetic Gaussian mean estimation and a one-period
long-only allocation objective. It is not a historical backtest or a trading
performance claim. Eight fixed designs, 80 independent seeds per design,
six policies per panel: 640 panels and 3840 allocations. All are retained.

Run from repository root:

    PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch18/run.py
    make check PYTHON=.venv/bin/python

Build from manuscript:

    latexmk -pdf -interaction=nonstopmode -halt-on-error chapter18-preview.tex

Inputs: protocol.md, run.py and the local portfolio/black_litterman.py module.
Outputs: complete replications.csv, eight cell tables and vector boxplots,
manifest.json with environment, command, Git HEAD and input/output hashes.
The worktree is uncommitted; file hashes identify the executed inputs more
precisely than Git HEAD alone. Figure metadata omit creation timestamps.
A deterministic rerun is checked during development. A clean independent
environment reproduction remains pending.

All moments use annual decimal excess returns. Tables convert mean error to
percentage points and oracle utility regret to basis points. Reallocation is
the sum of absolute changes from the fixed reference at a single decision.
It is not annual turnover. Coverage is marginal mean coverage, averaged across
four assets within a replication. Replication-level standard errors preserve
within-panel dependence. Paired comparisons subtract losses before inference.

The primary allocation objective uses Sigma, not Sigma plus posterior mean
uncertainty. The chapter explains both decision conventions. The oracle uses
true mean and true risk covariance on the same simplex. No realized-return,
Sharpe, CAGR, wealth or cost-adjusted backtest is generated.

BL receives true observation-noise covariance, but not true mean. Bias and prior
displacement can still invalidate its fitted hierarchy. DIAG removes noise
correlations. HARD projects inconsistent duplicate targets onto the view
column space without noise weighting, then enforces that fitted view vector.
EQUAL has no mean forecast or coverage; blank CSV fields are intentional.

The Python update is general for SPD covariance inputs. The exhaustive simplex
allocator is deliberately limited to at most 12 assets and used with four.
The C++ implementation is a scoped one-view diagonal-prior posterior-mean
kernel; it does not claim general multiview or optimizer parity.

Historical replication, independent review, data-rights review for a historical
extension and publication approval remain pending. See verification.json.
