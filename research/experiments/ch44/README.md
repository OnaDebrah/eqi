# Chapter 44 experiment bundle

`C44-SEARCH-01` compares grid, uniform random, and adaptive local search on a known two-dimensional synthetic objective. The protocol specifies 500 repetitions and an equal 24-validation-call budget per method before execution. The experiment contains no market data, trading strategy, or performance claim.

From the repository root:

```bash
python3 research/experiments/ch44/analyze.py
```

The Python-standard-library script writes `results.json` using a fixed seed schedule. The manifest contains hashes of the protocol, code, and output plus the runtime environment. The experiment tests search behavior in this generator only; it does not rank optimizers for quantitative investing generally.
