# Chapter 20 reproducibility bundle

The Black–Scholes–Merton chapter includes two synthetic/numerical studies.
C20-HEDGE-01 has eight fixed scenarios, 60 independent batches of 512 paths
per scenario, and four nested hedge grids. The 245,760 fine paths generate
1,920 batch/grid records. C20-NUM-01 includes four PDE grids and 45 fixed
implied-volatility quotes. No historical option data or trading profits are
asserted.

From the repository root:

    PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch20/run.py
    make check PYTHON=.venv/bin/python

From manuscript:

    latexmk -pdf -interaction=nonstopmode -halt-on-error chapter20-preview.tex

Inputs and numerical/plot outputs are hashed in manifest.json, which records
the actual Python, NumPy, SciPy and Matplotlib versions, platform, Git HEAD,
execution command and uncommitted-worktree status. File hashes identify the
executed source. Plot timestamps are omitted. See verification.json for final
development checks; independent clean-environment replication remains pending.

- hedge_batches.csv: all batch/grid results, including gross and net residuals,
  dispersion, net RMSE, financed fees, turnover and the tail diagnostic.
- pde.csv and pde.tex: implicit Euler prices against the closed form.
- iv.csv and iv_summary.tex: every quote, recovery, vega and status.
- cell1 through cell8, TeX and PDF: generated tables and figures.
- protocol.md: fixed design, including the disclosed count correction.

Time is in years; prices and residuals are currency per option on one share.
Positive residual benefits the writer. Fees cover stock purchase, rebalances
and liquidation, and are financed to expiry. No option execution fee, margin
or price impact is modeled. The CSV traded_notional_pct field is 100 times
stock notional divided by initial spot; because S0=100 it numerically equals
the currency notional. It is not a percentage of option premium.

Reported standard errors use 60 independent batch summaries per scenario.
Grids share paths within a batch. Paired differences retain that covariance.
Net RMSE is averaged across batches; the tail diagnostic is the average batch
fifth percentile, not a pooled VaR. Scenarios use separate seed sets, so
between-scenario comparisons are not paired.

Python implements pricing, Greeks, IV inversion, a restricted call PDE solver
and the zero-dividend call ledger. C++ covers scalar closed-form pricing only.
The PDE solver's sufficient monotonicity restriction is explicit in the API.
Extreme-tail relative price accuracy and accurate volatility identification
from rounded quotes are not guaranteed.

The original IV count label said 135; the declared 5×3×3 grid always contained
45 quotes. The clerical correction did not change parameters or analysis.
Historical validation and independent mathematical, software, research and
editorial review remain pending.
