#!/usr/bin/env python3
"""Run registered C67-PLAT-01 synthetic ledger benchmark."""
import csv
import json
import platform
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EVENTS = 200_000
ACCOUNTS = 1_000
CHECKPOINT = 25_000
CRASH_AT = 173_000
REPS = 5
SEED = 67011


def make_events(seed):
    rng = random.Random(seed)
    out = []
    for seq in range(EVENTS):
        src = rng.randrange(ACCOUNTS)
        dst = rng.randrange(ACCOUNTS - 1)
        if dst >= src:
            dst += 1
        out.append((seq, src, dst, rng.randrange(1, 10_001)))
    return out


def apply_event(balances, event):
    _, src, dst, amount = event
    balances[src] -= amount
    balances[dst] += amount


def apply_decoded(balances, line):
    _, src, dst, amount = json.loads(line)
    balances[src] -= amount
    balances[dst] += amount


def direct(events, stop=None):
    b = [0] * ACCOUNTS
    for event in events[:stop]:
        apply_event(b, event)
    return b


def run_one(rep):
    events = make_events(SEED + rep)
    start = time.perf_counter()
    clean = direct(events)
    direct_s = time.perf_counter() - start

    b = [0] * ACCOUNTS
    snapshots = {0: (list(b), 0)}
    with tempfile.TemporaryDirectory(prefix="c67plat") as tmp:
        path = Path(tmp) / "events.jsonl"
        start = time.perf_counter()
        with path.open("wb") as f:
            for idx, event in enumerate(events, 1):
                f.write((json.dumps(event, separators=(",", ":")) + "\n").encode())
                apply_event(b, event)
                if idx % CHECKPOINT == 0:
                    snapshots[idx] = (list(b), f.tell())
            f.flush()
            import os
            os.fsync(f.fileno())
        event_s = time.perf_counter() - start
        assert b == clean and sum(b) == 0

        checkpoint_idx = max(i for i in snapshots if i <= CRASH_AT)
        recovered, offset = snapshots[checkpoint_idx]
        replayed = 0
        with path.open("rb") as f:
            f.seek(offset)
            while replayed < CRASH_AT - checkpoint_idx:
                apply_decoded(recovered, f.readline())
                replayed += 1
        expected = direct(events, CRASH_AT)
        assert recovered == expected and sum(recovered) == 0

    return {
        "replication": rep,
        "direct_seconds": direct_s,
        "event_log_seconds": event_s,
        "direct_events_per_second": EVENTS / direct_s,
        "event_log_events_per_second": EVENTS / event_s,
        "event_log_to_direct_throughput_ratio": direct_s / event_s,
        "recovery_events_replayed": replayed,
        "recovery_matches_clean_replay": True,
        "ledger_conservation_pass": True,
    }


def main():
    rows = [run_one(i) for i in range(REPS)]
    with (ROOT / "replications.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    ratios = [r["event_log_to_direct_throughput_ratio"] for r in rows]
    results = {
        "experiment_id": "C67-PLAT-01",
        "python_version": sys.version.split()[0],
        "host_platform": platform.platform(),
        "replications": REPS,
        "events_per_replication": EVENTS,
        "accounts": ACCOUNTS,
        "checkpoint_interval": CHECKPOINT,
        "crash_position": CRASH_AT,
        "per_replication": rows,
        "median_event_log_to_direct_throughput_ratio": statistics.median(ratios),
        "ratio_range": [min(ratios), max(ratios)],
        "recovery_replay_count": CRASH_AT - (CRASH_AT // CHECKPOINT) * CHECKPOINT,
        "all_exact_reconciliation_checks_passed": all(r["recovery_matches_clean_replay"] for r in rows),
        "interpretation": "Local synthetic microbenchmark; timings are host and filesystem specific, not production capacity evidence."
    }
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    # Generated zero-based comparison chart for the five registered replications.
    vals = [r["event_log_to_direct_throughput_ratio"] for r in rows]
    fig = [r"\setlength{\unitlength}{1mm}", r"\begin{picture}(122,68)",
           r"\put(24,9){\line(1,0){91}}", r"\put(24,9){\line(0,1){48}}"]
    ymax = 0.12
    for tick in range(3):
        value = tick * 0.05
        y = 9 + 48 * value / ymax
        fig.append(r"\put(24,%s){\makebox(0,0)[r]{%.2f}}" % (y, value))
    for i, value in enumerate(vals):
        x = 33 + 16 * i
        height = 48 * value / ymax
        fig.append(r"\put(%d,9){\rule{9mm}{%.3fmm}}" % (x, height))
        fig.append(r"\put(%d,3){\makebox(0,0){%d}}" % (x + 4, i + 1))
    fig.extend([r"\put(8,35){\makebox(0,0){\rotatebox{90}{Ratio}}}",
                r"\put(68,1){\makebox(0,0){Replication}}", r"\end{picture}"])
    (ROOT / "figure.tex").write_text("\n".join(fig) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
