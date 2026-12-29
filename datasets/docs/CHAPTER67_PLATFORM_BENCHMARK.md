# Chapter 67: platform ledger and recovery benchmark

Chapter 67 uses synthetic data because its question is system behavior: event serialization, durable append overhead, checkpoint recovery, replay, and accounting invariants. Historical market prices would not improve that systems benchmark. The tested transfer stream is generated deterministically and contains no market, personal, proprietary, or client observations.

Experiment C67-PLAT-01 compares direct in-memory integer ledger updates with JSON Lines serialization and append on a local temporary filesystem. Five runs process 200,000 transfers each across 1,000 accounts. The event path snapshots every 25,000 events. At a fixed conceptual crash point of event 173,000, the 150,000-event checkpoint leaves 23,000 events to replay. All recovered ledgers equal clean replay and conserve total balances exactly.

The median event-log/direct throughput ratio is 0.0396, with a five-run range of 0.0250–0.1106. This is host- and filesystem-specific: the paths provide different persistence guarantees, and the benchmark omits a database, network, broker, concurrency, realistic message mix, and production storage. The result illustrates an overhead/recovery tradeoff; it is not production capacity or disaster-recovery evidence.

Reproduce from the repository root with `python3 research/experiments/ch67/run_platform_benchmark.py`. The preregistered manifest, replication rows, aggregate results, and figure are in `research/experiments/ch67/`.
