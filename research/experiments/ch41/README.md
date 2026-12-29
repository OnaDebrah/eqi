# Chapter 41 research record

C41-FEAS-01 is a synthetic educational experiment written against a protocol saved before implementation and outcome inspection. It compares a known-parameter two-sided Hawkes signed-flow forecast with a no-trade benchmark, applying deterministic 0, 5, and 20 ms decision-to-arrival delays and displayed depth costs of 1, 5, and 20 units. It is not a historical backtest, a market impact calibration, a queue-priority simulation, or a live profitability estimate.

The C++20 generator and evaluator are in `evoquant/cpp/include/evoquant/order_flow/hawkes_simulator.hpp` and `evoquant/cpp/tests/simulate_order_flow.cpp`. The Python Hawkes utilities are in `evoquant/python/evoquant/order_flow/hawkes.py`; the standard-library analysis is `analyze.py`. Raw path-condition results, aggregate summaries, LaTeX table/figure files, and hashes are retained here. The manifest records commands, versions, seeds by protocol, and checksums.

Reproduce from the repository root:

```bash
c++ -std=c++20 -O2 -Wall -Wextra -pedantic \
  -I evoquant/cpp/include evoquant/cpp/tests/simulate_order_flow.cpp \
  -o /tmp/qie-ch41-simulator
/tmp/qie-ch41-simulator research/experiments/ch41/simulation.csv
python3 research/experiments/ch41/analyze.py
```

The independent unit is one generated 40-second path. Intervals use a Cornish--Fisher approximation to the Student critical value and Bonferroni coverage across nine fixed conditions. Findings are conditional on this discrete-time generator and omit parameter and structural uncertainty. Independent mathematical, software, research, rights, and editorial review remain pending.
