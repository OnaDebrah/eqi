#!/usr/bin/env python3
"""Synthetic walk-forward window comparison. Standard library only."""
import json
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 481047
REPS = 500
N = 1500
EVAL_START = 500
WINDOWS = (126, 252, 504)
VAL = 126
COST = 0.0002


def mean(xs):
    return sum(xs) / len(xs)


def sample_sd(xs):
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def percentile(xs, p):
    ys = sorted(xs)
    pos = (len(ys) - 1) * p
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ys[lo]
    return ys[lo] + (pos - lo) * (ys[hi] - ys[lo])


def interval(xs):
    return [percentile(xs, 0.025), percentile(xs, 0.975)]


def one_replication(rng):
    change = rng.randint(600, 900)
    x, y = [], []
    for t in range(N):
        xt = rng.gauss(0.0, 1.0)
        beta = 0.004 if t < change else -0.002
        yt = beta * xt + rng.gauss(0.0, 0.02)
        x.append(xt)
        y.append(yt)

    px2 = [0.0]
    pxy = [0.0]
    for xt, yt in zip(x, y):
        px2.append(px2[-1] + xt * xt)
        pxy.append(pxy[-1] + xt * yt)

    def slope(t, window=None):
        start = 0 if window is None else max(0, t - window)
        den = px2[t] - px2[start]
        return (pxy[t] - pxy[start]) / den if den > 1e-14 else 0.0

    # Candidate one-step errors are generated causally at each time.
    candidate_errors = {}
    candidate_betas = {}
    for w in WINDOWS:
        betas = [slope(t, w) for t in range(N)]
        errs = [(y[t] - betas[t] * x[t]) ** 2 for t in range(N)]
        sums = [0.0]
        for e in errs:
            sums.append(sums[-1] + e)
        candidate_betas[w] = betas
        candidate_errors[w] = sums

    methods = ("fixed", "expanding", "rolling252", "nested")
    pred = {m: [0.0] * N for m in methods}
    selected = []
    for t in range(EVAL_START, N):
        pred["fixed"][t] = slope(EVAL_START)
        pred["expanding"][t] = slope(t)
        pred["rolling252"][t] = candidate_betas[252][t]
        va = max(0, t - VAL)
        vb = t
        scores = {
            w: (candidate_errors[w][vb] - candidate_errors[w][va]) / (vb - va)
            for w in WINDOWS
        }
        # Tuple order makes ties deterministic in favor of the shorter window.
        best = min(WINDOWS, key=lambda w: (scores[w], w))
        selected.append(best)
        pred["nested"][t] = candidate_betas[best][t]

    outputs = {}
    for method in methods:
        squared, utilities = [], []
        previous_position = 0.0
        for t in range(EVAL_START, N):
            forecast = pred[method][t] * x[t]
            squared.append((y[t] - forecast) ** 2)
            position = forecast
            utilities.append(position * y[t] - COST * abs(position - previous_position))
            previous_position = position
        post_start = max(EVAL_START, change)
        post_sq = [(y[t] - pred[method][t] * x[t]) ** 2 for t in range(post_start, N)]
        post_util = []
        previous_position = 0.0
        for t in range(EVAL_START, N):
            position = pred[method][t] * x[t]
            net = position * y[t] - COST * abs(position - previous_position)
            if t >= post_start:
                post_util.append(net)
            previous_position = position
        outputs[method] = {
            "full_mse": mean(squared),
            "post_mse": mean(post_sq),
            "post_net_utility": mean(post_util),
        }
    return change, outputs, selected


def main():
    rng = random.Random(SEED)
    records = []
    selection_counts = {str(w): 0 for w in WINDOWS}
    for _ in range(REPS):
        change, result, selected = one_replication(rng)
        for w in selected:
            selection_counts[str(w)] += 1
        records.append({"change_point": change, "methods": result})

    methods = records[0]["methods"].keys()
    summary = {}
    for method in methods:
        summary[method] = {}
        for metric in ("full_mse", "post_mse", "post_net_utility"):
            vals = [r["methods"][method][metric] for r in records]
            summary[method][metric] = {
                "mean": mean(vals), "median": percentile(vals, 0.5),
                "sample_sd": sample_sd(vals),
                "percentile_95_interval": interval(vals),
            }
    differences = {}
    for method in ("expanding", "rolling252", "nested"):
        diffs = [r["methods"][method]["post_mse"] - r["methods"]["fixed"]["post_mse"]
                 for r in records]
        differences[f"{method}_minus_fixed_post_mse"] = {
            "mean": mean(diffs), "sample_sd": sample_sd(diffs),
            "percentile_95_interval": interval(diffs)
        }
    rolling_sd = summary["rolling252"]["post_mse"]["sample_sd"]
    nested_sd = summary["nested"]["post_mse"]["sample_sd"]
    variability_comparison = {
        "nested_post_mse_sd": nested_sd,
        "rolling252_post_mse_sd": rolling_sd,
        "nested_to_rolling_sd_ratio": nested_sd / rolling_sd,
    }
    total_selected = sum(selection_counts.values())
    out = {
        "experiment_id": "C48-WF-01", "seed": SEED, "replications": REPS,
        "observations": N, "change_point_range_inclusive": [600, 900],
        "nested_window_selection_counts": selection_counts,
        "nested_window_selection_fractions": {
            w: count / total_selected for w, count in selection_counts.items()
        },
        "summary": summary, "paired_differences": differences,
        "variability_comparison": variability_comparison,
        "replication_change_point_mean": mean([r["change_point"] for r in records]),
        "interpretation_scope": "Synthetic Monte Carlo only; not a market backtest.",
    }
    (HERE / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
