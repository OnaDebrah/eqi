# Experiments

One folder per chapter, plus three volume-wide market studies. Each holds the protocol, the
script and the recorded results (`results.json`, `metrics.json`, `manifest.json`).

- Run scripts from the repository root. `run.py` files use simulated data unless their protocol
  says otherwise; scripts with `market` in the name need a data set, listed in the main README.
- A script writes over its recorded results. `git diff` then shows what changed on your machine,
  and `git checkout research` brings the recorded results back.
- Figures (`.pdf`) and tables (`.tex`) are not stored here; the scripts draw them.
- Row-level market data is not stored here. The manifests keep hashes of the files the book used.
  Some manifests also list figures, tables or working notes that are not part of this repository.
- `vol1_market`, `vol2_market` and `vol3_market` were frozen before the real data was used.
  Do not edit their `protocol.md`, `analysis.py`, `strategies.py` or `run.py`: `freeze.json` holds
  their hashes, and a test checks them. To run the same rules on data you download, use
  `python research/experiments/run_volume_tests.py`.
