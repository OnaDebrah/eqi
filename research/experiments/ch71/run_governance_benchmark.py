#!/usr/bin/env python3
"""Run registered C71-GOV-01 synthetic monitoring and release-gate study."""
import csv
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPS, T, SHIFT_AT = 300, 600, 300
SEED, SHIFT, K, H = 71041, 0.75, 0.25, 6.0


def one_path(rng):
    return [rng.gauss(0.0 if t < SHIFT_AT else SHIFT, 1.0) for t in range(T)]


def evaluate(path):
    point_alarm = None
    cusum_alarm = None
    c = 0.0
    for t, z in enumerate(path):
        if point_alarm is None and z > 3.0:
            point_alarm = t
        c = max(0.0, c + z - K)
        if cusum_alarm is None and c >= H:
            cusum_alarm = t
    out = {}
    for name, alarm in (("pointwise_3sigma", point_alarm), ("positive_cusum", cusum_alarm)):
        out[name + "_pre_shift_false_alarm"] = alarm is not None and alarm < SHIFT_AT
        detected = alarm is not None and alarm >= SHIFT_AT
        out[name + "_detected"] = detected
        out[name + "_delay"] = alarm - SHIFT_AT if detected else None
    return out


def bootstrap_ci(vals, rng, draws=4000):
    means = []
    n = len(vals)
    for _ in range(draws):
        means.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return [means[int(.025 * draws)], means[min(draws - 1, int(.975 * draws))]]


def main():
    master = random.Random(SEED)
    rows = []
    for rep in range(REPS):
        path_rng = random.Random(master.getrandbits(64))
        rows.append({"replication": rep, **evaluate(one_path(path_rng))})
    with (ROOT / "replications.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    boot = random.Random(SEED + 9)
    summary = {}
    for method in ("pointwise_3sigma", "positive_cusum"):
        fpr = [float(r[method + "_pre_shift_false_alarm"]) for r in rows]
        detect = [float(r[method + "_detected"]) for r in rows]
        delays = [r[method + "_delay"] for r in rows if r[method + "_delay"] is not None]
        summary[method] = {
            "pre_shift_episode_false_alarm_rate": {"mean": sum(fpr) / REPS, "ci95": bootstrap_ci(fpr, boot)},
            "post_shift_detection_rate": {"mean": sum(detect) / REPS, "ci95": bootstrap_ci(detect, boot)},
            "mean_detection_delay_when_detected": {
                "mean": sum(delays) / len(delays) if delays else None,
                "detected_runs": len(delays), "right_censored_runs": REPS - len(delays),
                "ci95": bootstrap_ci(delays, boot) if delays else None,
            },
        }

    approved_hashes = {"sha256:approved-model-v1", "sha256:approved-model-v2"}
    fixtures = [("sha256:approved-model-v2", True), ("sha256:unreviewed-model-v3", False)]
    gate = {"approved_artifact_accepted": fixtures[0][0] in approved_hashes,
            "unregistered_artifact_rejected": fixtures[1][0] not in approved_hashes}
    result = {
        "experiment_id": "C71-GOV-01", "replications": REPS,
        "periods_per_replication": T, "pre_shift_periods": SHIFT_AT,
        "shift_mean": SHIFT, "cusum_k": K, "cusum_h": H,
        "methods": summary, "release_gate": gate,
        "all_release_gate_invariants_pass": all(gate.values()),
        "interpretation": "Synthetic governance-control illustration only; not evidence of financial performance, fairness, regulatory compliance, or production detector calibration.",
    }
    (ROOT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    table = []
    for i, method in enumerate(("pointwise_3sigma", "positive_cusum")):
        s = summary[method]
        f, d = s["pre_shift_episode_false_alarm_rate"]["mean"], s["post_shift_detection_rate"]["mean"]
        delay = s["mean_detection_delay_when_detected"]["mean"]
        row = f"{method.replace('_', ' ').title()} & {f:.3f} & {d:.3f} & {delay:.1f}"
        table.append(row + (" " + chr(92) * 2 if i == 0 else ""))
    (ROOT / "results_table.tex").write_text("\n".join(table) + "\n")

    # Compact vector bars for episode false alarms and post-shift detection.
    methods = ("pointwise_3sigma", "positive_cusum")
    bars = [r"\setlength{\unitlength}{1mm}", r"\begin{picture}(120,56)"]
    for metric, label, y0 in (("pre_shift_episode_false_alarm_rate", "False alarm", 45),
                              ("post_shift_detection_rate", "Detected", 20)):
        bars.append(r"\put(0,%d){\makebox(0,0)[l]{%s}}" % (y0 + 2, label))
        for i, method in enumerate(methods):
            value = summary[method][metric]["mean"]
            yy = y0 - i * 9
            bars.extend([r"\put(23,%d){\makebox(0,0)[l]{%s}}" % (yy + 2, ("3-sigma" if i == 0 else "CUSUM")),
                         r"\put(51,%d){\rule{%.2fmm}{4mm}}" % (yy, 40 * value),
                         r"\put(94,%d){\makebox(0,0)[l]{%.2f}}" % (yy + 2, value)])
    bars.append(r"\end{picture}")
    (ROOT / "figure.tex").write_text("\n".join(bars) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
