# Chapter 17 reproducibility bundle

C17-MULTI-01 is a synthetic measurement-model comparison. It is not a historical
factor replication, backtest, return forecast or investability result. The
protocol was written before the first execution. All eight fixed scenarios
and all five model specifications are retained.

Run from repository root:

    PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch17/run.py
    PYTHONPATH=evoquant/python .venv/bin/python -m unittest discover -s evoquant/tests -p 'test_multifactor.py' -v
    make check PYTHON=.venv/bin/python

Build the standalone chapter from manuscript:

    latexmk -pdf -interaction=nonstopmode -halt-on-error chapter17-preview.tex

Inputs are the fixed generating law, seed schedule and two local Python modules.
The manifest records input/output SHA-256 hashes, Git HEAD, the uncommitted-work
qualification, actual Python/NumPy/Matplotlib versions, OS and execution time.
PDF metadata timestamps are omitted for stable figure artifacts. Runtime
versions are recorded rather than claiming a clean independent environment.

Outputs:
- replications.csv: 2400 model rows, 480 independently seeded panels.
- cell1.tex through cell8.tex: tables generated directly from the ledger.
- cell1.pdf through cell8.pdf: vector boxplots of test reconstruction RMSE.
- manifest.json: environment and artifact identities.

Return units are monthly percentage points. Evaluation factors are observed
contemporaneously: test RMSE is reconstruction, not a forecast made before the
period. Mean RMSE compares Bhat times training factor means against the known
population test mean and excludes fitted alpha. Alpha RMS is a training-sample
diagnostic. Standard errors in tables are across independent replications, and
comparison standard errors use paired losses. There is no model selection.

The native C++ implementation covers the six-leg spread construction. General
regression uses Python's NumPy least-squares implementation. The chapter makes
no native regression parity or speedup claim. Full historical data provenance,
a clean-environment rerun and independent mathematical/research/software/editorial
review remain outstanding release work.
