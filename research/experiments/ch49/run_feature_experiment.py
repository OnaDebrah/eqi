#!/usr/bin/env python3
"""Synthetic feature representation comparison. Python standard library only."""
import json
import math
import random
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 490049
REPS = 300
N = 1600
PHI = 0.98
D = 0.4
THRESHOLD = 1e-4
MAX_LAGS = 250
TRAIN_START, TRAIN_END = 250, 1000  # end exclusive
TEST_START, TEST_END = 1000, 1499  # target is at t+1


def mean(xs):
    return sum(xs) / len(xs)


def sd(xs):
    m = mean(xs)
    return math.sqrt(sum((x-m)**2 for x in xs) / (len(xs)-1))


def percentile(xs, p):
    ys = sorted(xs)
    q = (len(ys)-1)*p
    lo, hi = math.floor(q), math.ceil(q)
    return ys[lo] if lo == hi else ys[lo] + (q-lo)*(ys[hi]-ys[lo])


def interval(xs):
    return [percentile(xs, .025), percentile(xs, .975)]


def weights():
    out = [1.0]
    for k in range(1, MAX_LAGS+1):
        value = -out[-1]*(D-k+1.0)/k
        if abs(value) < THRESHOLD:
            break
        out.append(value)
    return out


W = weights()


def correlation(xs, ys):
    mx, my = mean(xs), mean(ys)
    vx = sum((x-mx)**2 for x in xs)
    vy = sum((y-my)**2 for y in ys)
    if vx <= 0 or vy <= 0:
        return 0.0
    return sum((x-mx)*(y-my) for x, y in zip(xs, ys))/math.sqrt(vx*vy)


def fit_predict(train_x, train_y, test_x):
    mx, my = mean(train_x), mean(train_y)
    sx = sd(train_x)
    if sx <= 1e-14:
        return [my] * len(test_x)
    zx = [(x-mx)/sx for x in train_x]
    ztest = [(x-mx)/sx for x in test_x]
    slope = sum((x)*(y-my) for x, y in zip(zx, train_y)) / sum(x*x for x in zx)
    return [my + slope*x for x in ztest]


def one_rep(rng):
    z, level, target = [], [0.0], [None]*N
    state = 0.0
    innovation_sd = math.sqrt(1-PHI*PHI)
    for t in range(N):
        state = PHI*state + rng.gauss(0.0, innovation_sd)
        z.append(state)
        if t < N-1:
            increment = state + rng.gauss(0.0, .5)
            level.append(level[-1] + increment)
            target[t+1] = .01*state + rng.gauss(0.0, .02)
        elif len(level) < N:
            level.append(level[-1] + state + rng.gauss(0.0, .5))

    first_diff = [0.0] + [level[t]-level[t-1] for t in range(1, N)]
    frac = [None]*N
    for t in range(len(W)-1, N):
        frac[t] = sum(W[k]*level[t-k] for k in range(len(W)))

    features = {"raw_level": level, "first_difference": first_diff,
                "fractional_d_0_4": frac}
    train_idx = list(range(TRAIN_START, TRAIN_END))
    test_idx = list(range(TEST_START, TEST_END))
    train_y = [target[t+1] for t in train_idx]
    test_y = [target[t+1] for t in test_idx]
    base = mean(train_y)
    result = {}
    for name, values in features.items():
        tx = [values[t] for t in train_idx]
        vx = [values[t] for t in test_idx]
        prediction = fit_predict(tx, train_y, vx)
        mse = mean([(a-b)**2 for a, b in zip(test_y, prediction)])
        base_mse = mean([(a-base)**2 for a in test_y])
        result[name] = {"test_mse": mse, "test_correlation": correlation(test_y, prediction),
                        "baseline_mse_ratio": mse/base_mse}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--experiment-id", default="C49-FEATURE-01")
    parser.add_argument("--output", default="results.json")
    args = parser.parse_args()
    rng = random.Random(args.seed)
    records = [one_rep(rng) for _ in range(REPS)]
    metrics = ("test_mse", "test_correlation", "baseline_mse_ratio")
    summary = {}
    for name in records[0]:
        summary[name] = {}
        for metric in metrics:
            vals = [r[name][metric] for r in records]
            summary[name][metric] = {"mean": mean(vals), "median": percentile(vals, .5),
                                     "sample_sd": sd(vals), "percentile_95_interval": interval(vals)}
    differences = {}
    for name in ("first_difference", "fractional_d_0_4"):
        diff = [r[name]["test_mse"]-r["raw_level"]["test_mse"] for r in records]
        differences[name+"_minus_raw_mse"] = {
            "mean": mean(diff), "sample_sd": sd(diff),
            "percentile_95_interval": interval(diff)}
    frac_first = [r["fractional_d_0_4"]["test_mse"]-
                  r["first_difference"]["test_mse"] for r in records]
    differences["fractional_minus_first_difference_mse"] = {
        "mean": mean(frac_first), "sample_sd": sd(frac_first),
        "percentile_95_interval": interval(frac_first)}
    result = {
        "experiment_id": args.experiment_id, "seed": args.seed, "replications": REPS,
        "n": N, "phi": PHI, "fractional_order": D,
        "fractional_filter_length": len(W), "train_feature_times": [TRAIN_START, TRAIN_END-1],
        "test_feature_times": [TEST_START, TEST_END-1],
        "test_target_times": [TEST_START+1, TEST_END],
        "summary": summary, "paired_mse_differences": differences,
        "scope": "Synthetic Monte Carlo only; no market data or investable-return claim."
    }
    (HERE/args.output).write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
