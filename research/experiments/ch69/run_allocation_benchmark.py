#!/usr/bin/env python3
"""Run registered C69-ALLOC-01 synthetic strategy-allocation comparison."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REPS, T, TRAIN = 12, 120, 60
SEED, COST, GAMMA = 69031, 0.0002, 4.0
METHODS = ("equal_weight", "inverse_volatility", "risk_parity", "adaptive_ewma")


def project_capped_simplex(v, cap=0.60):
    """Proportional water-filling onto a long-only simplex with upper bounds."""
    if np.min(v) >= 0 and np.max(v) <= cap and np.isclose(np.sum(v), 1.0, atol=1e-12):
        return v.copy()
    w = np.maximum(v, 0).astype(float)
    w /= w.sum()
    for _ in range(len(w)):
        high = w > cap
        if not np.any(high):
            break
        w[high] = cap
        free = ~high
        if np.any(free):
            w[free] *= (1 - w[high].sum()) / w[free].sum()
    return w / w.sum()


def make_panel(rng):
    # Deterministic two-regime factor structure, with distinct sleeve alphas.
    loadings = np.array([
        [[.80, .70, -.50, -.30], [.10, -.20, .60, .50]],
        [[.80, -.50, .70, -.30], [.10, .60, -.20, .50]],
    ])
    base = np.array([.0055, .0045, .0040, .0035])
    r = np.empty((T, 4))
    factors = rng.normal(size=(T, 2))
    eps = rng.normal(size=(T, 4))
    for t in range(T):
        regime = 0 if (t // 80) % 2 == 0 else 1
        mu = base.copy()
        # Sleeve 0's expected return decays after the training era.
        if t >= TRAIN:
            mu[0] *= max(.08, 1 - (t - TRAIN) / 110)
        # Alternating relative opportunities make a static ranking stale.
        mu[1] += .0015 if regime == 1 else 0
        mu[2] += .0012 if regime == 0 else 0
        mu[3] += .0008 if regime == 1 else 0
        r[t] = mu + .035 * (factors[t] @ loadings[regime]) + .035 * eps[t]
    return r


def rp_weights(cov, iterations=20):
    mat = np.asarray(cov)
    n = mat.shape[0]
    w = np.full(n, 1 / n)
    target = 1 / n
    for _ in range(iterations):
        marginal = mat @ w
        rc = np.maximum(w * marginal, 1e-12)
        variance = max(float(w @ marginal), 1e-12)
        w = np.maximum(w * np.sqrt(target * variance / rc), 1e-8)
        w /= w.sum()
    return project_capped_simplex(w, cap=.60)


def weights_for(method, history):
    n = history.shape[1]
    if method == "equal_weight":
        return np.full(n, 1 / n)
    if method == "inverse_volatility":
        vol = np.std(history, axis=0, ddof=1)
        w = 1 / np.maximum(vol, 1e-4)
        return w / w.sum()
    if method == "risk_parity":
        centered = history - history.sum(axis=0) / history.shape[0]
        sample_cov = (centered.T @ centered) / (history.shape[0] - 1)
        cov = sample_cov * .85 + np.diag(np.diag(sample_cov)) * .15
        return rp_weights(cov)
    # Exponentially weighted past mean, normalized and capped; only history is used.
    decay = .94
    weights = decay ** np.arange(history.shape[0] - 1, -1, -1)
    mean = (history * weights[:, None]).sum(axis=0) / weights.sum()
    z = np.clip(mean / .02, -20, 20)
    p = np.exp(z - z.max())
    return project_capped_simplex(p / p.sum(), cap=.60)


def run_one(panel, method):
    ws = np.empty((T - TRAIN, 4))
    net = np.empty(T - TRAIN)
    turnover = np.empty(T - TRAIN)
    prev = np.full(4, .25)
    for j, t in enumerate(range(TRAIN, T)):
        w = weights_for(method, panel[max(0, t - (24 if method == "adaptive_ewma" else 60)):t])
        trn = .5 * np.abs(w - prev).sum()
        net[j] = w @ panel[t] - COST * trn
        ws[j], turnover[j] = w, trn
        prev = w
    wealth = np.cumprod(1 + net)
    peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
    ann_mean = net.mean() * 12
    ann_vol = net.std(ddof=1) * np.sqrt(12)
    return {"annualized_net_return": ann_mean,
            "annualized_volatility": ann_vol,
            "sharpe": ann_mean / ann_vol if ann_vol else 0.0,
            "max_drawdown": float(np.min(wealth / peak - 1)),
            "annualized_turnover": float(turnover.mean() * 12),
            "terminal_wealth": float(wealth[-1]),
            "certainty_equivalent": float((net.mean() - .5 * GAMMA * net.var(ddof=1)) * 12),
            "long_only_sum_to_one": bool(np.all(ws >= -1e-12) and
                                           np.allclose(ws.sum(axis=1), 1, atol=1e-10)),
            "max_weight": float(ws.max())}


def bootstrap_ci(x, rng, draws=2000):
    x = np.asarray(x)
    means = np.mean(x[rng.integers(0, len(x), size=(draws, len(x)))], axis=1)
    return [float(np.quantile(means, .025)), float(np.quantile(means, .975))]


def main():
    master = np.random.default_rng(SEED)
    rows = []
    for rep in range(REPS):
        panel = make_panel(np.random.default_rng(master.integers(0, 2**32 - 1)))
        for method in METHODS:
            rows.append({"replication": rep, "method": method, **run_one(panel, method)})
    with (ROOT / "replications.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)

    grouped = {m: [r for r in rows if r["method"] == m] for m in METHODS}
    boot = np.random.default_rng(SEED + 99)
    summary = {}
    for method, rs in grouped.items():
        summary[method] = {}
        for metric in ("certainty_equivalent", "annualized_net_return", "annualized_volatility",
                       "sharpe", "max_drawdown", "annualized_turnover", "terminal_wealth"):
            vals = [r[metric] for r in rs]
            summary[method][metric] = {"mean": float(np.mean(vals)), "ci95": bootstrap_ci(vals, boot)}
        summary[method]["feasible_rate"] = float(np.mean([r["long_only_sum_to_one"] for r in rs]))
        summary[method]["mean_max_weight"] = float(np.mean([r["max_weight"] for r in rs]))

    paired = {}
    for method in METHODS[1:]:
        x = np.array([r["certainty_equivalent"] for r in grouped[method]])
        y = np.array([r["certainty_equivalent"] for r in grouped["equal_weight"]])
        d = x - y
        paired[method + "_minus_equal_weight"] = {"mean": float(d.mean()), "ci95": bootstrap_ci(d, boot)}
    result = {"experiment_id": "C69-ALLOC-01", "replications": REPS,
              "evaluation_months_per_replication": T - TRAIN, "transaction_cost_per_one_way_turnover": COST,
              "risk_aversion": GAMMA, "methods": summary, "paired_ce_differences": paired,
              "all_feasible": all(x["long_only_sum_to_one"] for x in rows),
              "interpretation": "Synthetic allocation simulation only; not market data or evidence of investable performance."}
    (ROOT / "results.json").write_text(json.dumps(result, indent=2) + "\n")

    table = []
    for m in METHODS:
        s = summary[m]; lo, hi = s["certainty_equivalent"]["ci95"]
        table.append(f"{m.replace('_', ' ').title()} & {s['certainty_equivalent']['mean']:.3f} & [{lo:.3f}, {hi:.3f}] & "
                     f"{s['annualized_volatility']['mean']:.3f} & {s['annualized_turnover']['mean']:.2f}" + " " + chr(92)*2)
    (ROOT / "results_table.tex").write_text("\n".join(table) + "\n")

    # Small vector chart: mean CE bars and bootstrap intervals.
    vals = [summary[m]["certainty_equivalent"]["mean"] for m in METHODS]
    cis = [summary[m]["certainty_equivalent"]["ci95"] for m in METHODS]
    low, high = min(c[0] for c in cis), max(c[1] for c in cis)
    pad = max(.01, (high - low) * .12); low -= pad; high += pad
    yy = lambda v: 10 + 48 * (v - low) / (high - low)
    fig = [r"\setlength{\unitlength}{1mm}", r"\begin{picture}(145,70)",
           r"\put(24,10){\line(1,0){111}}", r"\put(24,10){\line(0,1){48}}"]
    labels = ["Equal", "Inv-vol", "Risk parity", "Adaptive"]
    for i, ((lo, hi), val, lab) in enumerate(zip(cis, vals, labels)):
        x = 38 + i * 25; yv = yy(val)
        fig.extend([r"\put(%d,10){\rule{11mm}{%.3fmm}}" % (x - 5, yv - 10),
                    r"\put(%d,%.3f){\line(0,1){%.3f}}" % (x, yy(lo), yy(hi) - yy(lo)),
                    r"\put(%d,%.3f){\line(1,0){6}}" % (x - 3, yy(lo)),
                    r"\put(%d,%.3f){\line(1,0){6}}" % (x - 3, yy(hi)),
                    r"\put(%d,3){\makebox(0,0){%s}}" % (x, lab)])
    fig += [r"\put(2,43){\makebox(0,0)[l]{Annualized CE}}", r"\end{picture}"]
    (ROOT / "figure.tex").write_text("\n".join(fig) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
