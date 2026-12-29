#!/usr/bin/env python3
"""Run registered synthetic SCM demonstration for Chapter 64."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import math
import random
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
R = 500
N = 1000
ATE = 1.5


def diff_mean(x: list[int], y: list[float]) -> float:
    treated = [v for a, v in zip(x, y) if a == 1]
    control = [v for a, v in zip(x, y) if a == 0]
    return mean(treated) - mean(control)


def adjusted_ols(x: list[int], u: list[int], y: list[float]) -> float:
    # For binary X and U this is the common within-U difference, weighted
    # by each stratum's share of residual treatment variance.
    differences: list[tuple[float, float]] = []
    for level in (0, 1):
        idx = [j for j, value in enumerate(u) if value == level]
        xt = [x[j] for j in idx]
        yt = [y[j] for j in idx]
        p = mean(xt)
        if 0.0 < p < 1.0:
            treated = [v for a, v in zip(xt, yt) if a == 1]
            control = [v for a, v in zip(xt, yt) if a == 0]
            differences.append((p * (1.0 - p) * len(idx), mean(treated) - mean(control)))
    return sum(w * d for w, d in differences) / sum(w for w, _ in differences)


def summarize(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "mean": mean(values),
        "sd_across_replications": stdev(values),
        "interval_2_5": ordered[int(0.025 * (len(values) - 1))],
        "interval_97_5": ordered[int(0.975 * (len(values) - 1))],
        "absolute_bias_from_ate": abs(mean(values) - ATE),
    }


def main() -> None:
    rng = random.Random(6401)
    rows: list[dict[str, float | int]] = []
    for rep in range(R):
        u = [int(rng.random() < 0.5) for _ in range(N)]
        p = [1.0 / (1.0 + math.exp(-(-0.5 + 1.5 * value))) for value in u]
        x_obs = [int(rng.random() < prop) for prop in p]
        y_obs = [1.5 * x + 2.0 * value + rng.gauss(0.0, 1.0) for x, value in zip(x_obs, u)]
        u_r = [int(rng.random() < 0.5) for _ in range(N)]
        x_r = [int(rng.random() < 0.5) for _ in range(N)]
        y_r = [1.5 * x + 2.0 * value + rng.gauss(0.0, 1.0) for x, value in zip(x_r, u_r)]
        rows.append({
            "replication": rep + 1,
            "observational_unadjusted": diff_mean(x_obs, y_obs),
            "observational_adjusted_for_U": adjusted_ols(x_obs, u, y_obs),
            "randomized_unadjusted": diff_mean(x_r, y_r),
        })

    names = ["observational_unadjusted", "observational_adjusted_for_U", "randomized_unadjusted"]
    summaries = {name: summarize([float(row[name]) for row in rows]) for name in names}
    result = {
        "experiment_id": "C64-SCM-01",
        "evidence_grade": "E3 synthetic methods illustration; not market evidence",
        "replications": R,
        "n_per_arm_per_replication": N,
        "true_ate": ATE,
        "seed": 6401,
        "estimators": summaries,
    }
    (ROOT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    with (ROOT / "replications.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Plain-LaTeX vector bar chart with percentile whiskers and known ATE.
    means = [summaries[n]["mean"] for n in names]
    lows = [summaries[n]["interval_2_5"] for n in names]
    highs = [summaries[n]["interval_97_5"] for n in names]
    baseline, scale = 1.2, 44.0 / 1.35
    xs = [28, 62, 96]
    fig = [r"\setlength{\unitlength}{1mm}", r"\begin{picture}(125,72)",
           r"\put(21,8){\line(1,0){91}}", r"\put(21,8){\line(0,1){52}}",
           r"\put(21,18){\line(1,0){91}}", r"\put(21,8){\makebox(0,0)[r]{1.2}}",
           r"\put(21,18){\makebox(0,0)[r]{1.5}}", r"\put(21,51){\makebox(0,0)[r]{2.5}}"]
    for j, x in enumerate(xs):
        y = (means[j] - baseline) * scale
        lo = 8 + (lows[j] - baseline) * scale
        hi = 8 + (highs[j] - baseline) * scale
        fig += [f"\\put({x},8){{\\rule{{12mm}}{{{y:.2f}mm}}}}",
                f"\\put({x+6},{lo:.2f}){{\\line(0,1){{{hi-lo:.2f}}}}}",
                f"\\put({x+3},{lo:.2f}){{\\line(1,0){{6}}}}",
                f"\\put({x+3},{hi:.2f}){{\\line(1,0){{6}}}}"]
    fig += [r"\multiput(23,18)(5,0){18}{\line(1,0){2}}",
            r"\put(85,20.5){\makebox(0,0){\footnotesize true ATE = 1.5}}",
            r"\put(34,2){\makebox(0,0){Unadjusted}}",
            r"\put(68,2){\makebox(0,0){Adjusted}}",
            r"\put(102,2){\makebox(0,0){Randomized}}",
            r"\put(1,42){\makebox(0,0)[l]{Estimate}}", r"\end{picture}"]
    (ROOT / "figure.tex").write_text("\n".join(fig) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
