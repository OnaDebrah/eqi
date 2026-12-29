# Chapter 43 experiment bundle

`C43-DATA-01` is a deterministic synthetic demonstration of three data-engineering failure modes: event-time joins can expose unavailable disclosures, survivor-only selection can change the target population, and later vintages can differ from first releases.

The protocol was recorded in `protocol.md` before the generator was run. No historical market, issuer, or macroeconomic data are used. The output is mechanical evidence about the controlled generator, not evidence about real-world bias magnitude or strategy profitability.

From the repository root:

```bash
python3 research/experiments/ch43/analyze.py
```

The script uses Python's standard library and seed `430043`. It writes `results.json`. The manifest records hashes and execution environment. The expected result is deterministic for this implementation.
