# Chapter 22: stochastic volatility and jump-diffusion models


## Evidence and provenance

The pre-existing protocol, kernels and numerical outputs were preserved.
The manuscript authoring pass checked all original manifest hashes and reran
all studies with only the output directory changed to `build/ch22-reproduction`.
The copied run script and protocol are in that build directory; its manifest
records the verification environment. The original protocol calls itself
prospective; this authoring pass does not independently establish its original
registration time. Synthetic experiments are E3 and are not historical market
replications or strategy returns. Mathematical identities have explicitly stated
assumptions. No market dataset is included or required.

The 48 return replications, 144 GARCH optimizer starts, 63 prices, three
Monte Carlo grids and six Heston calibrations are all retained. Forecast intervals
use independent replication means; path-price intervals exclude discretization
bias. Held-out calibration strikes test interpolation, not future market performance.

## Reproduction

From the repository root, using an environment with the manifest versions:

```sh
PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch22/run.py
PYTHONPATH=evoquant/python .venv/bin/python -m unittest discover -s evoquant/tests -p test_volatility.py -v
c++ -std=c++20 -O2 -Wall -Wextra -pedantic -I evoquant/cpp/include evoquant/cpp/tests/test_volatility.cpp -o /tmp/qie-ch22-volatility-test
/tmp/qie-ch22-volatility-test
```

The experiment command regenerates outputs and its manifest. Save a snapshot if
comparing another environment. The existing output manifest records Python
3.15.2, NumPy 2.5.5, SciPy 1.18.1 and Matplotlib 3.11.2. A version record is not
an independently reproduced clean-environment dependency lock.

## Development validation

- Eight Python test cases pass (timing, domains, limits, transform identities,
  price shape, quadrature, implied-volatility inversion and SABR continuity).
- C++ assertions pass with warnings enabled and assertions active.
- The 21 C++ Merton prices differ from original Python results by at most
  `8.96e-13` currency units, below the Python omitted-term tolerance.
- Fifteen of sixteen regenerated result/table/figure files match byte for byte.
  `prices.csv` differs only at floating-point rounding in three Merton prices
  and two implied volatilities; summary metrics and printed results match.
- This is same-agent development verification, not independent review.

No live trading, rights approval,
reviewer appointment or release authorization is asserted.
