#!/usr/bin/env python3
"""Equal-budget synthetic search comparison for Chapter 44."""
from __future__ import annotations

import json
import math
import platform
import random
import statistics
import sys
from pathlib import Path

N_REP = 500
BUDGET = 24
BASE_SEED = 440000
OUT = Path(__file__).parent


def quality(x: float, y: float) -> float:
    return 1.0 - (x - 0.73) ** 2 - 1.5 * (y - 0.27) ** 2


def grid_points() -> list[tuple[float, float]]:
    return [((i + 0.5) / 6, (j + 0.5) / 4)
            for i in range(6) for j in range(4)]


def uniform_points(rng: random.Random, n: int) -> list[tuple[float, float]]:
    return [(rng.random(), rng.random()) for _ in range(n)]


def evaluate(points: list[tuple[float, float]], rng: random.Random):
    # Validation noise is independent across trials, intentionally creating a
    # winner's-curse component when selecting the maximum observed score.
    return [(p, quality(*p) + rng.gauss(0.0, 0.08)) for p in points]


def choose(method: str, seed: int):
    rng = random.Random(seed)
    if method == "grid":
        points = grid_points()
    elif method == "random":
        points = uniform_points(rng, BUDGET)
    elif method == "adaptive":
        points = uniform_points(rng, 8)
        observed = evaluate(points, rng)
        center = max(observed, key=lambda z: z[1])[0]
        for j in range(BUDGET - len(points)):
            scale = 0.40 * (0.85 ** j)
            points.append((min(1.0, max(0.0, rng.gauss(center[0], scale))),
                           min(1.0, max(0.0, rng.gauss(center[1], scale)))))
        # To preserve the same 24 independent validation evaluations, the first
        # eight are scored once above and all later points are then scored.
        scores = observed + evaluate(points[8:], rng)
        return points, scores
    else:
        raise ValueError(method)
    return points, evaluate(points, rng)


def interval(xs: list[float]) -> dict:
    mean = statistics.mean(xs)
    se = statistics.stdev(xs) / math.sqrt(len(xs))
    return {"mean": mean, "se": se,
            "ci95_low": mean - 1.96 * se,
            "ci95_high": mean + 1.96 * se}


def run() -> dict:
    results = {m: {k: [] for k in ("true_regret", "validation_best",
                                   "holdout_score", "validation_minus_holdout")}
               for m in ("grid", "random", "adaptive")}
    calls = 0
    for rep in range(N_REP):
        for offset, method in enumerate(results):
            seed = BASE_SEED + rep * 10 + offset
            points, scores = choose(method, seed)
            assert len(points) == BUDGET == len(scores)
            winner, validation = max(scores, key=lambda z: z[1])
            # Disjoint random stream and a single terminal holdout score.
            hold_rng = random.Random(seed + 1_000_000_000)
            holdout = quality(*winner) + hold_rng.gauss(0.0, 0.02)
            best_q = quality(*winner)
            results[method]["true_regret"].append(1.0 - best_q)
            results[method]["validation_best"].append(validation)
            results[method]["holdout_score"].append(holdout)
            results[method]["validation_minus_holdout"].append(validation - holdout)
            calls += len(points)
    summary = {
        method: {metric: interval(vals) for metric, vals in metrics.items()}
        for method, metrics in results.items()
    }
    return {
        "experiment": "C44-SEARCH-01",
        "repetitions": N_REP,
        "budget_per_method_per_repetition": BUDGET,
        "total_validation_calls": calls,
        "master_seed": BASE_SEED,
        "objective": "1 - (x-.73)^2 - 1.5*(y-.27)^2",
        "validation_noise_sd": 0.08,
        "holdout_noise_sd": 0.02,
        "methods": summary,
        "runtime": {"python": platform.python_version(),
                    "platform": platform.platform()},
        "scope": "synthetic optimization workflow; no market data or strategy returns",
    }


if __name__ == "__main__":
    result = run()
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
