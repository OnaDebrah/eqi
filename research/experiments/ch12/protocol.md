# C12-QP-01 · solver comparison

D19 generated inputs only. Before execution fix dimensions 8, 32, 128; uniform feasible start; positive diagonal curvature ranging geometrically from 1 to 10. Plant equal weights on even zero-based indices and zero elsewhere. Set rewards to curvature times planted weight minus 0.1 on inactive coordinates, giving budget multiplier zero and inactive KKT multipliers 0.1. Compare projected gradient (step 1/max curvature), scaled ADMM (rho=1), and a CVXPY quadratic program using CLARABEL. For the two reference solvers stop at simplex linearization gap <=1e-8 or 2000 iterations. Record first crossing, final objective excess, linearization gap, feasibility violation and maximum weight error. Also retain reference iteration trajectories. CLARABEL uses its own stopping rule; audit returned weights separately. Expect all final objective errors below 1e-6 and feasibility violations below 1e-7. Report exceptions. Measure scaling by problem size, iterations and analytic operation counts; no hardware speed ranking.

C12-MIP-01: at eight assets add a maximum of two holdings. Solve the diagonal problem by enumerating every support of size two with a continuous simplex QP; independently solve a CVXPY mixed-integer linear example with fixed rewards and caps via SCIPY/HiGHS and compare with exhaustive enumeration of its feasible supports. Use the unrestricted QP as the sparse QP lower bound. No model selection, financial returns or historical dataset.

## Reproduction

From the repository root, use a Python environment with the repository development requirements and the chapter solver requirements installed. The solver script regenerates results.json and trajectory.csv. The plotting script renders the chapter figure from that trajectory.

```sh
python -m pip install -r requirements-dev.txt -r research/experiments/ch12/requirements.txt
PYTHONPATH=evoquant/python python research/experiments/ch12/run.py
MPLBACKEND=Agg python research/experiments/ch12/plot.py
(cd manuscript && latexmk -pdf chapter12-preview.tex)
```

The expansion adds a separate follow-up described in [conditioning_protocol.md](conditioning_protocol.md). Run sensitivity_plot.py in this directory with Matplotlib to regenerate the analytic cap figure.
