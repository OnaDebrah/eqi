# Chapter 40 research record

This experiment is a synthetic educational study. It is not a market-data backtest, a live-trading estimate, or a replication of any cited paper. Read `protocol.md` before interpreting the outputs. C40-SIM-01 compares fixed symmetric and inventory-aware quotes on common generated paths under three signed-flow impact settings.

The protocol was registered before implementation and outcome inspection. The C++20 event simulator and Python analysis are in `evoquant/cpp/include/evoquant/market_making/simulator.hpp`, `evoquant/cpp/tests/simulate_market_making.cpp`, and `analyze.py`. `manifest.json` records tool versions and hashes. The main outputs are the raw `simulation.csv`, paired and summary CSVs, TeX tables, and three PDF figures.

Reproduce from the repository root using the commands printed at the end of Chapter 40. Recompile with the recorded toolchain for byte-identical pseudorandom paths; other standard-library implementations may generate different streams. Financial identities and analysis invariants should still hold. The intervals quantify Monte Carlo uncertainty conditional on this generator only. They do not address market calibration, parameter uncertainty, or structural model error.

The simulator asserts inventory bounds and a per-event cash, inventory, fee, and mark-to-market reconciliation. The Python analysis checks row counts, uniqueness, bounds, and paired comparisons. Editorial, independent mathematical, software, and research reviews remain pending; this is not a release approval.
