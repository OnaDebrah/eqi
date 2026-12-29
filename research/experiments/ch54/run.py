"""Preregistered synthetic ensemble and meta-label comparison for Chapter 54."""
from __future__ import annotations

import json
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", "/tmp/qie-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
SEED = 540054
REPS = 40
N_TRAIN, N_VAL, N_TEST = 450, 225, 225
COST = 0.10
RIDGE_GRID = (0.01, 0.1, 1.0, 10.0)
THRESHOLD_GRID = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75)


def make_replication(rng):
    n = N_TRAIN + N_VAL + N_TEST
    state = np.zeros(n, dtype=int)
    state[0] = rng.integers(0, 2)
    for t in range(1, n):
        state[t] = state[t-1] if rng.random() < 0.96 else 1-state[t-1]
    x = rng.normal(size=(n, 3))
    scores = np.column_stack([
        x[:, 0] + rng.normal(0, 0.80, n),
        x[:, 0] + rng.normal(0, 0.90, n),
        x[:, 1] + rng.normal(0, 0.65, n),
    ])
    regime_sign = 2*state - 1
    y = (0.30*x[:, 0] + 0.55*regime_sign*x[:, 1] + 0.12*x[:, 2]
         + rng.normal(0, 0.80, n))
    proxy = regime_sign + rng.normal(0, 1.0, n)
    meta_x = np.column_stack([
        np.abs(scores[:, 0]),
        np.abs(scores[:, 0] - scores[:, 1]),
        scores[:, 2] * np.sign(scores[:, 0]),
        proxy,
        x[:, 2],
    ])
    return scores, meta_x, y


def ridge_fit(x, y, lam):
    design = np.column_stack([np.ones(len(x)), x])
    penalty = np.eye(design.shape[1]) * lam
    penalty[0, 0] = 0.0
    return np.linalg.solve(design.T @ design + penalty, design.T @ y)


def ridge_predict(x, beta):
    return np.column_stack([np.ones(len(x)), x]) @ beta


def logistic_fit(x, y, lam=0.05, iterations=1200):
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    z = (x - mean) / scale
    design = np.column_stack([np.ones(len(z)), z])
    beta = np.zeros(design.shape[1])
    reg = np.eye(len(beta))*lam
    reg[0, 0] = 0.0
    lipschitz = 0.25*np.linalg.norm(design, 2)**2/len(y) + lam
    step = 1.0/lipschitz
    for _ in range(iterations):
        p = 1.0/(1.0+np.exp(-np.clip(design@beta, -30, 30)))
        grad = design.T@(p-y)/len(y) + reg@beta
        new = beta-step*grad
        if np.linalg.norm(new-beta) < 1e-8:
            beta = new
            break
        beta = new
    return beta, mean, scale


def logistic_predict(x, model):
    beta, mean, scale = model
    z = (x-mean)/scale
    design = np.column_stack([np.ones(len(z)), z])
    return 1.0/(1.0+np.exp(-np.clip(design@beta, -30, 30)))


def net_payoff(y, side, active):
    return np.where(active, side*y-COST, 0.0)


def run_rep(rep, seed):
    rng = np.random.default_rng(seed+rep)
    scores, meta_x, y = make_replication(rng)
    tr = slice(0, N_TRAIN)
    va = slice(N_TRAIN, N_TRAIN+N_VAL)
    te = slice(N_TRAIN+N_VAL, N_TRAIN+N_VAL+N_TEST)
    primary_side = np.sign(scores[:, 0]); primary_side[primary_side == 0] = 1
    primary_test = net_payoff(y[te], primary_side[te], np.ones(N_TEST, dtype=bool))
    equal_side = np.sign(scores.mean(axis=1)); equal_side[equal_side == 0] = 1
    equal_test = net_payoff(y[te], equal_side[te], np.ones(N_TEST, dtype=bool))

    best_stack = None
    for lam in RIDGE_GRID:
        beta = ridge_fit(scores[tr], y[tr], lam)
        pred = ridge_predict(scores[va], beta)
        side = np.sign(pred); side[side == 0] = 1
        payoff = net_payoff(y[va], side, np.ones(N_VAL, dtype=bool)).mean()
        candidate = (payoff, -lam, beta)
        if best_stack is None or candidate[:2] > best_stack[:2]:
            best_stack = candidate
    stack_pred = ridge_predict(scores[te], best_stack[2])
    stack_side = np.sign(stack_pred); stack_side[stack_side == 0] = 1
    stack_test = net_payoff(y[te], stack_side, np.ones(N_TEST, dtype=bool))

    meta_target = (primary_side*y > COST).astype(float)
    meta_model = logistic_fit(meta_x[tr], meta_target[tr])
    pval = logistic_predict(meta_x[va], meta_model)
    best_meta = None
    for threshold in THRESHOLD_GRID:
        active = pval >= threshold
        coverage = float(active.mean())
        if coverage < 0.10:
            continue
        payoff = net_payoff(y[va], primary_side[va], active).mean()
        candidate = (payoff, threshold, coverage)
        if best_meta is None or candidate[0] > best_meta[0] or (candidate[0] == best_meta[0] and threshold > best_meta[1]):
            best_meta = candidate
    if best_meta is None:
        best_meta = (0.0, 1.01, 0.0)
    ptest = logistic_predict(meta_x[te], meta_model)
    active = ptest >= best_meta[1]
    meta_test = net_payoff(y[te], primary_side[te], active)
    return {
        "replication": rep,
        "primary_net_mean": float(primary_test.mean()),
        "equal_ensemble_net_mean": float(equal_test.mean()),
        "stack_net_mean": float(stack_test.mean()),
        "meta_label_net_mean": float(meta_test.mean()),
        "primary_coverage": 1.0,
        "equal_ensemble_coverage": 1.0,
        "stack_coverage": 1.0,
        "meta_label_coverage": float(active.mean()),
        "validation_selected_ridge_penalty": float(-best_stack[1]),
        "validation_selected_meta_threshold": float(best_meta[1]),
    }


def mean_ci(x):
    x = np.asarray(x, dtype=float)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    half = 2.022691*x.size**-0.5*sd
    return {"mean": mean, "sd_across_replications": sd, "paired_t95_ci": [mean-half, mean+half]}


def main():
    records = [run_rep(i, SEED) for i in range(REPS)]
    keys = ["primary_net_mean", "equal_ensemble_net_mean", "stack_net_mean", "meta_label_net_mean"]
    matrix = np.array([[r[k] for k in keys] for r in records])
    differences = {
        "equal_ensemble_minus_primary": mean_ci(matrix[:,1]-matrix[:,0]),
        "stack_minus_primary": mean_ci(matrix[:,2]-matrix[:,0]),
        "meta_label_minus_primary": mean_ci(matrix[:,3]-matrix[:,0]),
    }
    results = {
        "experiment_id": "C54-ENSEMBLE-01", "status": "executed", "seed": SEED,
        "replications": REPS, "observations_per_replication": N_TRAIN+N_VAL+N_TEST,
        "synthetic_only": True,
        "method_net_mean": {k: mean_ci(matrix[:,j]) for j,k in enumerate(keys)},
        "paired_differences": differences,
        "mean_test_coverage": {k: float(np.mean([r[k.replace("_net_mean", "_coverage")] for r in records])) for k in keys},
        "replications_detail": records,
        "limitations": "Synthetic state-dependent signal simulation only. Payoffs are dimensionless outcome units minus a fixed synthetic cost, not currency, asset returns, or evidence of live or backtested investment performance."
    }
    (OUT/"results.json").write_text(json.dumps(results, indent=2)+"\n")

    # Pedagogical variance reduction: standardized base-model error variance is 1,
    # with common pairwise correlation rho; equal-weight mean variance is rho+(1-rho)/M.
    rhos = np.linspace(0, 1, 101)
    fig, ax = plt.subplots(figsize=(6.3,4.0), constrained_layout=True)
    for m in (1, 3, 10):
        ax.plot(rhos, rhos+(1-rhos)/m, label=f"M={m}")
    ax.set(xlabel="Pairwise error correlation, $\\rho$", ylabel="Variance of equal-weight error", title="Diversity limits ensemble variance reduction", xlim=(0,1), ylim=(0,1.03))
    ax.legend(frameon=False, title="Base models")
    fig.savefig(OUT/"diversity_variance.pdf", bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.1,4.3), constrained_layout=True)
    ax.boxplot([matrix[:,j] for j in range(4)], tick_labels=["Primary", "Equal\nensemble", "Ridge\nstack", "Meta-label"], showmeans=True)
    ax.axhline(0, color="0.4", lw=1, ls="--")
    ax.set(ylabel="Mean test net payoff per opportunity (synthetic units)", title="Paired synthetic replications: test payoff by method")
    fig.savefig(OUT/"method_payoff.pdf", bbox_inches="tight"); plt.close(fig)
    print(json.dumps({"method_net_mean": results["method_net_mean"], "paired_differences": differences, "mean_test_coverage": results["mean_test_coverage"]}, indent=2))


if __name__ == "__main__":
    main()
