# Chapter 19 reproducibility bundle

Two prospective synthetic studies accompany the GBM chapter. No historical
index or ETF series is downloaded, and no market-performance claim is made.

- C19-GBM-01: eight fixed calibration/misspecification designs, 80 independent
  panels per design, 640 panel-level records.
- C19-BRIDGE-01: 80 independent batches of 1024 fine paths, shared across
  four nested grids. 81920 fine paths, 320 batch/grid records.

From the repository root:

    PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch19/run.py
    make check PYTHON=.venv/bin/python

From manuscript:

    latexmk -pdf -interaction=nonstopmode -halt-on-error chapter19-preview.tex

Inputs: protocol.md, run.py, stochastic/gbm.py. The manifest identifies input
and output hashes, actual Python/NumPy/SciPy/Matplotlib versions, OS, processor,
Git HEAD and command. The worktree is uncommitted; file hashes identify the
executed source. Plot PDF creation timestamps are omitted. Development checks
include a deterministic rerun; an independent clean-environment run is pending.

Outputs:
- replications.csv: all 640 calibration panels.
- cell1.tex through cell8.tex and matching PDFs: generated diagnostics and QQ plots.
- bridge_batches.csv: all 320 batch/grid rows.
- bridge.tex and bridge.pdf: generated endpoint/bridge comparison.
- manifest.json: artifact hashes and analytic continuous-crossing benchmark.
- verification.json: final observed checks and PDF page count.

All time is in years. Fitted drift and volatility are converted to annual
percentage units in tables. Coverage and tail counts are percentages. QQ plots
use training-fitted centering and scaling and show pointwise panel dispersion,
not confidence bands. Coverage is for plug-in Gaussian log-increment intervals;
parameter uncertainty is intentionally not integrated in this baseline.

The bridge estimator uses known constant GBM parameters, unlike the fitted
calibration study. It integrates unobserved segments conditional on endpoints.
All barrier grids use the same fine paths and are paired. Conditional bridge
probabilities are not asserted exact under jumps or stochastic volatility.

Python implements batched log paths, irregular-grid MLE and bridge crossing.
Native C++ covers the log transition and scalar bridge probability. Tests use
shared analytic fixtures rather than claiming shared random-generator streams.

Historical validation, independent mathematics/research/software/editorial
review, and publication approval remain pending.
