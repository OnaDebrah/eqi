#!/usr/bin/env python3
"""Reproducible C66-FED-01 synthetic federated-learning experiment."""
import csv
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
R = 300
CLIENTS = 12
N = 100
ROUNDS = 12
LR = 0.08
SEED = 66011


def ols(rows):
    mx = sum(x for x, _ in rows) / len(rows)
    my = sum(y for _, y in rows) / len(rows)
    den = sum((x - mx) ** 2 for x, _ in rows)
    slope = sum((x - mx) * (y - my) for x, y in rows) / den
    return my - slope * mx, slope


def mse(rows, params):
    a, b = params
    return sum((y - a - b * x) ** 2 for x, y in rows) / len(rows)


def percentile(v, p):
    s = sorted(v)
    pos = (len(s) - 1) * p
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def boot_ci(values, seed, draws=2000):
    rng = random.Random(seed)
    n = len(values)
    means = [sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws)]
    return percentile(means, .025), percentile(means, .975)


def run():
    rng = random.Random(SEED)
    rows_out = []
    for rep in range(R):
        clients = []
        for _ in range(CLIENTS):
            alpha = rng.gauss(0, .5)
            beta = rng.gauss(1, .30)
            xs = [rng.gauss(0, 1) for _ in range(N)]
            ys = [alpha + beta * x + rng.gauss(0, .5) for x in xs]
            split = int(.8 * N)
            clients.append((list(zip(xs[:split], ys[:split])),
                            list(zip(xs[split:], ys[split:]))))
        train = [row for tr, _ in clients for row in tr]
        pooled = ols(train)
        # Equal-size clients: each client's full-batch gradient step is averaged.
        a, b = 0.0, 0.0
        for _ in range(ROUNDS):
            local = []
            for tr, _ in clients:
                ga = sum(2 * (a + b*x - y) for x, y in tr) / len(tr)
                gb = sum(2 * (a + b*x - y) * x for x, y in tr) / len(tr)
                local.append((a - LR*ga, b - LR*gb))
            a = sum(p[0] for p in local) / CLIENTS
            b = sum(p[1] for p in local) / CLIENTS
        fed = (a, b)
        local_errors = []
        for tr, te in clients:
            local_errors.append(mse(te, ols(tr)))
        test = [row for _, te in clients for row in te]
        rows_out.append({
            "replication": rep,
            "pooled_mse": mse(test, pooled),
            "fedavg_mse": mse(test, fed),
            "local_mse": sum(local_errors) / CLIENTS,
        })

    with (ROOT / "replications.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows_out[0].keys())
        w.writeheader(); w.writerows(rows_out)

    names = ["pooled_mse", "fedavg_mse", "local_mse"]
    means = {k: sum(row[k] for row in rows_out)/R for k in names}
    paired = {}
    for lhs, rhs, key in [("fedavg_mse", "pooled_mse", "fedavg_minus_pooled"),
                          ("fedavg_mse", "local_mse", "fedavg_minus_local"),
                          ("pooled_mse", "local_mse", "pooled_minus_local")]:
        diffs = [row[lhs]-row[rhs] for row in rows_out]
        lo, hi = boot_ci(diffs, SEED + len(paired) + 1)
        paired[key] = {"mean": sum(diffs)/R, "ci95": [lo, hi]}

    fed_payload = CLIENTS * ROUNDS * 2 * 2
    raw_payload = CLIENTS * int(.8*N) * 2
    results = {
        "experiment_id": "C66-FED-01", "replications": R, "seed": SEED,
        "mean_heldout_mse": means, "paired_differences": paired,
        "payload_scalars_per_replication": {"fedavg_model_parameters_both_directions": fed_payload,
                                             "raw_training_rows_and_labels": raw_payload},
        "interpretation": "Synthetic method demonstration only; scalar payload accounting is not bytes, latency, or a privacy guarantee."
    }
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    # Simple LaTeX picture figure: zero-based axis, replication means shown.
    fig = [r"\setlength{\unitlength}{1mm}", r"\begin{picture}(125,72)",
           r"\put(24,8){\line(1,0){90}}", r"\put(24,8){\line(0,1){54}}"]
    vals = [means[k] for k in names]
    ymin, ymax = 0.0, max(vals)*1.12
    def y(v): return 8 + 54*(v-ymin)/(ymax-ymin)
    for tick in range(4):
        val = ymin+(ymax-ymin)*tick/3
        fig.append(r"\put(24,%s){\makebox(0,0)[r]{%.3f}}" % (8+18*tick, val))
    labels = ["Pooled", "FedAvg", "Local"]
    for i, (k, label) in enumerate(zip(names, labels)):
        x = 36 + i*30
        yy = y(means[k])
        fig += [r"\put(%d,8){\rule{10mm}{%.3fmm}}" % (x-5, yy-8),
                r"\put(%d,%.3f){\makebox(0,0){%s}}" % (x, yy+3, label)]
    fig += [r"\put(8,35){\makebox(0,0){\rotatebox{90}{MSE}}}", r"\end{picture}"]
    (ROOT / "figure.tex").write_text("\n".join(fig) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    run()
