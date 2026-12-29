#!/usr/bin/env python3
"""Registered synthetic search-controller comparison for Chapter 65."""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
R = 300
BUDGET = 24
TARGET = (0.72, 0.28, 0.30, 0.35)


def utility(x: tuple[float, ...]) -> float:
    x0, x1, x2, x3 = x
    return 1.0 - 2.0 * (x0 - TARGET[0]) ** 2 - (x1 - TARGET[1]) ** 2 \
        - 1.5 * (x2 - TARGET[2]) ** 2 - 0.5 * (x3 - TARGET[3]) ** 2 \
        - 0.15 * x0 * x1


def violation(x: tuple[float, ...]) -> float:
    return max(0.0, x[2] - 0.55) + max(0.0, x[1] - 0.65)


def score(x: tuple[float, ...], rng: random.Random) -> float:
    return utility(x) + rng.gauss(0.0, 0.04)


def clip(x: list[float]) -> tuple[float, ...]:
    return tuple(min(1.0, max(0.0, v)) for v in x)


def select(records: list[tuple[tuple[float, ...], float]]) -> tuple[tuple[float, ...], float]:
    feasible = [r for r in records if violation(r[0]) == 0.0]
    if feasible:
        return max(feasible, key=lambda r: r[1])
    return min(records, key=lambda r: (violation(r[0]), -r[1]))


def proposals(method: str, rng: random.Random) -> list[tuple[float, ...]]:
    out: list[tuple[float, ...]] = []
    if method == "random":
        return [tuple(rng.random() for _ in range(4)) for _ in range(BUDGET)]
    if method == "greedy_mutation":
        out.extend(tuple(rng.random() for _ in range(4)) for _ in range(4))
        # Development scores are supplied by main; this branch is advanced there.
        return out
    if method == "tool_planner":
        out.extend(tuple(rng.random() for _ in range(4)) for _ in range(4))
        center = [0.5, 0.4, 0.4, 0.5]
        for dim, low, high in ((0, 0.3, 0.7), (1, 0.2, 0.6)):
            for value in (low, high):
                probe = list(center)
                probe[dim] = value
                out.append(tuple(probe))
        return out
    raise ValueError(method)


def run_method(method: str, seed: int) -> dict[str, float | int]:
    rng = random.Random(seed)
    records: list[tuple[tuple[float, ...], float]] = []
    if method == "random":
        candidates = [tuple(rng.random() for _ in range(4)) for _ in range(BUDGET)]
        records = [(x, score(x, rng)) for x in candidates]
    elif method == "greedy_mutation":
        for _ in range(4):
            x = tuple(rng.random() for _ in range(4))
            records.append((x, score(x, rng)))
        for _ in range(BUDGET - 4):
            parent, _ = select(records)
            proposal = list(parent)
            dim = rng.randrange(4)
            proposal[dim] += rng.gauss(0.0, 0.16)
            x = clip(proposal)
            records.append((x, score(x, rng)))
    else:
        candidates = proposals(method, rng)
        records = [(x, score(x, rng)) for x in candidates]
        # Planner uses a structured tool result and its immutable candidate log
        # to choose the best feasible incumbent, then refines coordinates.
        for step in range(BUDGET - len(records)):
            parent, _ = select(records)
            proposal = list(parent)
            dim = step % 4
            sigma = 0.12 if step < 8 else 0.06
            proposal[dim] += rng.gauss(0.0, sigma)
            x = clip(proposal)
            records.append((x, score(x, rng)))
    chosen_x, chosen_score = select(records)
    return {
        "development_score": chosen_score,
        "holdout_utility": utility(chosen_x),
        "feasible_proposal_rate": sum(violation(x) == 0.0 for x, _ in records) / BUDGET,
        "selected_feasible": int(violation(chosen_x) == 0.0),
    }


def interval(xs: list[float]) -> tuple[float, float]:
    ordered = sorted(xs)
    return ordered[int(0.025 * (len(xs) - 1))], ordered[int(0.975 * (len(xs) - 1))]


def summarize(xs: list[float]) -> dict[str, float]:
    lo, hi = interval(xs)
    return {"mean": mean(xs), "sd_across_replications": stdev(xs), "interval_2_5": lo, "interval_97_5": hi}


def main() -> None:
    rows: list[dict[str, float | int | str]] = []
    methods = ("random", "greedy_mutation", "tool_planner")
    for rep in range(R):
        for j, method in enumerate(methods):
            result = run_method(method, 650100 + rep * 37 + j * 100003)
            rows.append({"replication": rep + 1, "method": method, **result})
    summaries: dict[str, dict[str, dict[str, float]]] = {}
    for method in methods:
        subset = [row for row in rows if row["method"] == method]
        summaries[method] = {
            metric: summarize([float(row[metric]) for row in subset])
            for metric in ("development_score", "holdout_utility", "feasible_proposal_rate", "selected_feasible")
        }
    pairs = {}
    for left, right in (("tool_planner", "random"), ("tool_planner", "greedy_mutation")):
        diffs = []
        for rep in range(1, R + 1):
            a = next(row for row in rows if row["replication"] == rep and row["method"] == left)
            b = next(row for row in rows if row["replication"] == rep and row["method"] == right)
            diffs.append(float(a["holdout_utility"]) - float(b["holdout_utility"]))
        pairs[f"{left}_minus_{right}_holdout_utility"] = summarize(diffs)

    result = {
        "experiment_id": "C65-AGENT-01",
        "evidence_grade": "E3 synthetic methods illustration; not market evidence",
        "replications": R,
        "budget_per_method": BUDGET,
        "utility_at_nominal_target": utility(TARGET),
        "uniform_domain_mean_utility_analytic": 1.0 - 2.0 * (1.0 / 3.0 - TARGET[0] + TARGET[0] ** 2)
        - (1.0 / 3.0 - TARGET[1] + TARGET[1] ** 2)
        - 1.5 * (1.0 / 3.0 - TARGET[2] + TARGET[2] ** 2)
        - 0.5 * (1.0 / 3.0 - TARGET[3] + TARGET[3] ** 2) - 0.15 * 0.25,
        "methods": summaries,
        "paired_differences": pairs,
    }
    (ROOT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    with (ROOT / "replications.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Plain-LaTeX chart generated from locked-holdout utility summaries.
    names = ["random", "greedy_mutation", "tool_planner"]
    labels = ["Random", "Greedy", "Planner"]
    means = [summaries[n]["holdout_utility"]["mean"] for n in names]
    lows = [summaries[n]["holdout_utility"]["interval_2_5"] for n in names]
    highs = [summaries[n]["holdout_utility"]["interval_97_5"] for n in names]
    baseline, scale = 0.40, 44.0 / 0.65
    xs = [28, 62, 96]
    fig = [r"\setlength{\unitlength}{1mm}", r"\begin{picture}(125,72)",
           r"\put(21,8){\line(1,0){91}}", r"\put(21,8){\line(0,1){54}}",
           r"\put(21,8){\makebox(0,0)[r]{0.4}}", r"\put(21,21.5){\makebox(0,0)[r]{0.6}}",
           r"\put(21,35){\makebox(0,0)[r]{0.8}}", r"\put(21,48.5){\makebox(0,0)[r]{1.0}}"]
    for j, x in enumerate(xs):
        y = (means[j] - baseline) * scale
        lo = 8 + (lows[j] - baseline) * scale
        hi = 8 + (highs[j] - baseline) * scale
        fig += [f"\\put({x},8){{\\rule{{12mm}}{{{y:.2f}mm}}}}",
                f"\\put({x+6},{lo:.2f}){{\\line(0,1){{{hi-lo:.2f}}}}}",
                f"\\put({x+3},{lo:.2f}){{\\line(1,0){{6}}}}",
                f"\\put({x+3},{hi:.2f}){{\\line(1,0){{6}}}}",
                f"\\put({x+6},2){{\\makebox(0,0){{{labels[j]}}}}}"]
    fig += [r"\put(1,42){\makebox(0,0)[l]{Selected utility}}", r"\end{picture}"]
    (ROOT / "figure.tex").write_text("\n".join(fig) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
