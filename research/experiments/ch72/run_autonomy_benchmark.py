#!/usr/bin/env python3
"""Run registered C72-AUTONOMY-01 synthetic portfolio comparison."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REPS, T, TRAIN = 100, 180, 60
SEED, COST, GAMMA, CAP, TURN_CAP = 72019, 0.0005, 4.0, 0.60, 0.25
BASE = ("static_equal", "constrained_mean_variance", "ewma_adaptive")
METHODS = BASE + ("bounded_autonomous",)


def project_capped_simplex(v, cap=CAP):
    """Proportional rescaling onto a long-only simplex with an upper bound."""
    w = np.maximum(np.asarray(v, dtype=float), 0.0)
    if w.sum() <= 1e-15:
        return np.full(len(w), 1 / len(w))
    w /= w.sum()
    for _ in range(len(w)):
        high = w > cap
        if not np.any(high):
            break
        w[high] = cap
        free = ~high
        if np.any(free):
            remainder = 1 - w[high].sum()
            free_sum = w[free].sum()
            if free_sum <= 1e-15:
                w[free] = remainder / int(free.sum())
            else:
                w[free] *= remainder / free_sum
    return w / w.sum()


def apply_turnover_limit(target, previous):
    to = 0.5 * np.abs(target - previous).sum()
    if to > TURN_CAP:
        target = previous + (TURN_CAP / to) * (target - previous)
    return target


def make_panel(rng):
    loadings = np.array([
        [[.8, .65, -.55, -.35], [.15, -.25, .6, .5]],
        [[.8, -.55, .65, -.35], [.15, .6, -.25, .5]],
    ])
    base = np.array([.0055, .0048, .0043, .0038])
    factors = rng.normal(size=(T, 2))
    eps = rng.normal(size=(T, 4))
    out = np.empty((T, 4))
    for t in range(T):
        regime = (t // 60) % 2
        mu = base.copy()
        if t >= TRAIN:
            mu[0] *= max(.10, 1.0 - (t - TRAIN) / 85)
        mu[1] += .0013 if regime else 0
        mu[2] += .0011 if not regime else 0
        mu[3] += .0007 if regime else 0
        out[t] = mu + .030 * (factors[t] @ loadings[regime]) + .027 * eps[t]
    return out


def requested_weights(method, history):
    n = history.shape[1]
    equal = np.full(n, 1 / n)
    if method == "static_equal":
        return equal
    if method == "constrained_mean_variance":
        x = history[-60:]
        mu = x.mean(axis=0)
        centered = x - mu
        cov = centered.T @ centered / max(1, x.shape[0] - 1)
        cov = .60 * cov + .40 * np.diag(np.diag(cov))
        w = equal.copy()
        # Fixed projected-gradient budget; the parameterization is frozen.
        lipschitz = max(float(np.linalg.eigvalsh(cov).max()) * 4.0, 1e-4)
        step = 0.45 / lipschitz
        for _ in range(30):
            w = project_capped_simplex(w + step * (mu - GAMMA * (cov @ w)))
        return w
    x = history[-24:]
    decay = .94
    ew = decay ** np.arange(x.shape[0] - 1, -1, -1)
    mean = (x * ew[:, None]).sum(axis=0) / ew.sum()
    z = np.clip(mean / .02, -20, 20)
    p = np.exp(z - z.max())
    return project_capped_simplex(p / p.sum())


def run_one(panel):
    # Shadow playbooks run on the same point-in-time stream to supply the
    # autonomous selector's lagged evidence. All shadow and live weights obey
    # the same concentration and turnover rules.
    prev_shadow = {m: np.full(4, .25) for m in BASE}
    shadow = {m: [] for m in BASE}
    base_weights = {m: [] for m in BASE}
    for t in range(T):
        hist = panel[:t]
        for method in BASE:
            target = requested_weights(method, hist) if t else np.full(4, .25)
            w = apply_turnover_limit(target, prev_shadow[method])
            turn = .5 * np.abs(w - prev_shadow[method]).sum()
            shadow[method].append(float(w @ panel[t] - COST * turn))
            base_weights[method].append(w)
            prev_shadow[method] = w

    actual_prev = {m: np.full(4, .25) for m in METHODS}
    previous_selected = None
    rows = {m: [] for m in METHODS}
    feasible = {m: True for m in METHODS}
    max_to_seen = {m: 0.0 for m in METHODS}
    for t in range(TRAIN, T):
        selected = BASE[-1]
        if t >= TRAIN + 1:
            # Scores contain observations only through t-1, and include each
            # candidate's own costs. Equal starts break ties deterministically.
            lo = max(0, t - 24)
            scores = {}
            for candidate in BASE:
                hist = np.asarray(shadow[candidate][lo:t])
                scores[candidate] = float(hist.mean() - .5 * GAMMA * hist.var(ddof=1))
            selected = max(BASE, key=lambda m: scores[m])
        for method in BASE:
            target = base_weights[method][t]
            w = apply_turnover_limit(target, actual_prev[method])
            turn = .5 * np.abs(w - actual_prev[method]).sum()
            net = float(w @ panel[t] - COST * turn)
            rows[method].append((net, w, turn))
            actual_prev[method] = w
            feasible[method] &= bool(np.all(w >= -1e-10) and np.all(w <= CAP + 1e-10) and
                                     abs(w.sum() - 1) < 1e-10 and turn <= TURN_CAP + 1e-10)
            max_to_seen[method] = max(max_to_seen[method], float(turn))

        # The autonomous policy switches among fixed playbooks. Switching is
        # charged as actual turnover; the selector cannot edit their code,
        # limits, objective or candidate set.
        target = base_weights[selected][t]
        w = apply_turnover_limit(target, actual_prev["bounded_autonomous"])
        turn = .5 * np.abs(w - actual_prev["bounded_autonomous"]).sum()
        net = float(w @ panel[t] - COST * turn)
        rows["bounded_autonomous"].append((net, w, turn))
        previous_selected = selected
        actual_prev["bounded_autonomous"] = w
        feasible["bounded_autonomous"] &= bool(np.all(w >= -1e-10) and np.all(w <= CAP + 1e-10) and
                                                abs(w.sum() - 1) < 1e-10 and turn <= TURN_CAP + 1e-10)
        max_to_seen["bounded_autonomous"] = max(max_to_seen["bounded_autonomous"], float(turn))

    out = {}
    for method, recs in rows.items():
        net = np.array([x[0] for x in recs])
        wmat = np.array([x[1] for x in recs])
        turns = np.array([x[2] for x in recs])
        wealth = np.cumprod(1 + net)
        peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
        mean = net.mean() * 12
        vol = net.std(ddof=1) * np.sqrt(12)
        out[method] = {
            "annualized_net_return": float(mean), "annualized_volatility": float(vol),
            "sharpe": float(mean / vol if vol else 0),
            "max_drawdown": float(np.min(wealth / peak - 1)),
            "annualized_one_way_turnover": float(turns.mean() * 12),
            "terminal_wealth": float(wealth[-1]),
            "certainty_equivalent": float((net.mean() - .5 * GAMMA * net.var(ddof=1)) * 12),
            "long_only_fully_invested_capped": bool(feasible[method]),
            "max_weight": float(wmat.max()),
            "max_monthly_turnover": float(max_to_seen[method]),
        }
    return out


def bootstrap_ci(values, rng, draws=4000):
    x = np.asarray(values)
    samples = x[rng.integers(0, len(x), size=(draws, len(x)))].mean(axis=1)
    return [float(np.quantile(samples, .025)), float(np.quantile(samples, .975))]


def main():
    master = np.random.default_rng(SEED)
    rows = []
    for rep in range(REPS):
        panel = make_panel(np.random.default_rng(master.integers(0, 2**32 - 1)))
        results = run_one(panel)
        for method, metrics in results.items():
            rows.append({"replication": rep, "method": method, **metrics})
    with (ROOT / "replications.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)

    grouped = {m: [r for r in rows if r["method"] == m] for m in METHODS}
    rng = np.random.default_rng(SEED + 99)
    summary = {}
    metrics = ("certainty_equivalent", "annualized_net_return", "annualized_volatility",
               "sharpe", "max_drawdown", "annualized_one_way_turnover", "terminal_wealth")
    for method, rs in grouped.items():
        summary[method] = {}
        for metric in metrics:
            x = [r[metric] for r in rs]
            summary[method][metric] = {"mean": float(np.mean(x)), "ci95": bootstrap_ci(x, rng)}
        summary[method]["feasible_rate"] = float(np.mean([r["long_only_fully_invested_capped"] for r in rs]))
        summary[method]["mean_max_weight"] = float(np.mean([r["max_weight"] for r in rs]))
        summary[method]["mean_max_monthly_turnover"] = float(np.mean([r["max_monthly_turnover"] for r in rs]))

    paired = {}
    for method in METHODS[1:]:
        x = np.array([r["certainty_equivalent"] for r in grouped[method]])
        y = np.array([r["certainty_equivalent"] for r in grouped["static_equal"]])
        d = x - y
        paired[method + "_minus_static_equal"] = {"mean": float(d.mean()), "ci95": bootstrap_ci(d, rng)}
    x = np.array([r["certainty_equivalent"] for r in grouped["bounded_autonomous"]])
    y = np.array([r["certainty_equivalent"] for r in grouped["ewma_adaptive"]])
    paired["bounded_autonomous_minus_ewma_adaptive"] = {
        "mean": float((x-y).mean()), "ci95": bootstrap_ci(x-y, rng)}
    result = {
        "experiment_id": "C72-AUTONOMY-01", "replications": REPS,
        "evaluation_months_per_replication": T - TRAIN,
        "transaction_cost_per_one_way_weight_turnover": COST,
        "risk_aversion": GAMMA, "maximum_weight": CAP,
        "maximum_monthly_one_way_turnover": TURN_CAP,
        "methods": summary, "paired_ce_differences": paired,
        "all_feasible": all(r["long_only_fully_invested_capped"] for r in rows),
        "interpretation": "Synthetic allocation simulation only; not market data, live performance, or evidence that general AI autonomy adds value."
    }
    (ROOT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    table = []
    for i, method in enumerate(METHODS):
        s = summary[method]
        lo, hi = s["certainty_equivalent"]["ci95"]
        row = f"{method.replace('_', ' ').title()} & {s['certainty_equivalent']['mean']:.3f} & [{lo:.3f}, {hi:.3f}] & {s['annualized_volatility']['mean']:.3f} & {s['annualized_one_way_turnover']['mean']:.2f}"
        table.append(row + (" " + chr(92)*2 if i < len(METHODS)-1 else ""))
    (ROOT / "results_table.tex").write_text("\n".join(table) + "\n")

    vals = [summary[m]["certainty_equivalent"]["mean"] for m in METHODS]
    cis = [summary[m]["certainty_equivalent"]["ci95"] for m in METHODS]
    low, high = min(c[0] for c in cis), max(c[1] for c in cis)
    span = max(high - low, .01)
    yy = lambda v: 10 + 48 * (v - low) / span
    fig = [r"\setlength{\unitlength}{1mm}", r"\begin{picture}(145,70)",
           r"\put(24,10){\line(1,0){111}}", r"\put(24,10){\line(0,1){48}}"]
    for i, (method, val, (lo, hi)) in enumerate(zip(METHODS, vals, cis)):
        x = 39 + i*25
        fig.extend([r"\put(%d,10){\rule{11mm}{%.3fmm}}" % (x-5, yy(val)-10),
                    r"\put(%d,%.3f){\line(0,1){%.3f}}" % (x, yy(lo), yy(hi)-yy(lo)),
                    r"\put(%d,%.3f){\line(1,0){6}}" % (x-3, yy(lo)),
                    r"\put(%d,%.3f){\line(1,0){6}}" % (x-3, yy(hi)),
                    r"\put(%d,3){\makebox(0,0){%s}}" % (x, ("Static" if i == 0 else "MV" if i == 1 else "EWMA" if i == 2 else "Autonomous"))])
    fig.extend([r"\put(1,44){\makebox(0,0)[l]{Annualized CE}}", r"\end{picture}"])
    (ROOT / "figure.tex").write_text("\n".join(fig) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
