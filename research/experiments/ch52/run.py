"""Preregistered synthetic SVM and kernel comparison for Chapter 52."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SEED = 520056
EXPERIMENT_ID = "C52-KERNEL-05"
REPS = 5
DIMS = (6, 32)
REGIMES = ("stationary", "shifted")
N_TRAIN, N_VAL, N_TEST = 180, 90, 120
C_GRID = (0.1, 1.0, 10.0)
RFF_COUNT, EPOCHS, BATCH = 128, 60, N_TRAIN


def kernel_matrix(a: np.ndarray, b: np.ndarray, kind: str, gamma: float = 1.0) -> np.ndarray:
    if kind == "linear":
        return a @ b.T
    if kind == "rbf":
        d2 = np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T, 0.0)
        return np.exp(-gamma * d2)
    raise ValueError(kind)


def rff_map(x: np.ndarray, gamma: float, rng: np.random.Generator):
    weights = rng.normal(0.0, math.sqrt(2.0 * gamma), size=(x.shape[1], RFF_COUNT))
    phases = rng.uniform(0.0, 2.0 * math.pi, size=RFF_COUNT)
    z = math.sqrt(2.0 / RFF_COUNT) * np.cos(x @ weights + phases)
    return z, (weights, phases)


def transform_rff(x: np.ndarray, mapping):
    weights, phases = mapping
    return math.sqrt(2.0 / RFF_COUNT) * np.cos(x @ weights + phases)


def fit_primal_svm(z: np.ndarray, y: np.ndarray, c: float, rng: np.random.Generator):
    """Seeded mini-batch Pegasos on normalized hinge loss with L2 penalty."""
    n, d = z.shape
    lam = 1.0 / (c * n)
    w = np.zeros(d)
    bias = 0.0
    updates = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for start in range(0, n, BATCH):
            idx = order[start:start + BATCH]
            updates += 1
            eta = 1.0 / (lam * updates)
            active = y[idx] * (z[idx] @ w + bias) < 1.0
            w *= 1.0 - eta * lam
            if np.any(active):
                w += eta * (z[idx[active]].T @ y[idx[active]]) / len(idx)
                bias += eta * float(y[idx[active]].sum()) / len(idx)
            norm = np.linalg.norm(w)
            radius = 1.0 / math.sqrt(lam)
            if norm > radius:
                w *= radius / norm
    support_count = int(np.sum(y * (z @ w + bias) <= 1.0 + 1e-8))
    return w, bias, support_count, updates


def balanced_accuracy(y, score):
    pred = np.where(score >= 0.0, 1, -1)
    tpr = np.mean(pred[y == 1] == 1)
    tnr = np.mean(pred[y == -1] == -1)
    return float(0.5 * (tpr + tnr))


def labels(x, rng, shifted=False, noise=None, flip_uniform=None):
    interaction_sign = x[:, 0] * x[:, 1]
    linear_term = (-0.45 if shifted else 0.45) * x[:, 2]
    if noise is None:
        noise = rng.normal(0.0, 0.25, size=len(x))
    if flip_uniform is None:
        flip_uniform = rng.random(len(x))
    latent = interaction_sign + linear_term + noise
    y = np.where(latent >= 0.0, 1, -1)
    flip = flip_uniform < 0.08
    y[flip] *= -1
    return y


def scale_from_train(x_train, *others):
    mean = x_train.mean(0)
    scale = x_train.std(0)
    scale[scale < 1e-10] = 1.0
    return [(x - mean) / scale for x in (x_train, *others)]


def choose_model(x_train, y_train, x_val, y_val, kind, p, map_seed):
    gammas = (1.0,) if kind == "linear" else (1.0 / p, 4.0 / p)
    best = None
    candidates = []
    for c in C_GRID:
        for gamma in gammas:
            if kind == "linear":
                z_train, z_val, mapping = x_train, x_val, None
            else:
                map_rng = np.random.default_rng(map_seed + int(gamma * p * 1000))
                z_train, mapping = rff_map(x_train, gamma, map_rng)
                z_val = transform_rff(x_val, mapping)
            model_rng = np.random.default_rng(map_seed + int(c * 101) + int(gamma * p * 1000) + (10000 if kind == "rbf" else 0))
            w, bias, support_count, updates = fit_primal_svm(z_train, y_train, c, model_rng)
            val_score = balanced_accuracy(y_val, z_val @ w + bias)
            model = (w, bias, support_count, updates, mapping)
            record = {"C": c, "gamma": gamma, "validation_balanced_accuracy": val_score,
                      "margin_support_count": support_count, "optimizer_updates": updates}
            candidates.append(record)
            # Grid order makes ties prefer smaller C and then smaller gamma.
            if best is None or val_score > best[0] + 1e-12:
                best = (val_score, c, gamma, model)
    return best, candidates


def ci95(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    se = float(values.std(ddof=1) / math.sqrt(len(values)))
    half = 2.776 * se  # two-sided 95% t critical value, df=4
    return {"mean": mean, "sd": float(values.std(ddof=1)), "ci95_t": [mean - half, mean + half]}


def run():
    rng = np.random.default_rng(SEED)
    rows = []
    rep_details = []
    for p in DIMS:
        for rep in range(REPS):
                xtr_raw = rng.normal(size=(N_TRAIN, p))
                xva_raw = rng.normal(size=(N_VAL, p))
                xte_raw = rng.normal(size=(N_TEST, p))
                ytr = labels(xtr_raw, rng, shifted=False)
                val_noise = rng.normal(0.0, 0.25, size=N_VAL)
                test_noise = rng.normal(0.0, 0.25, size=N_TEST)
                val_flips = rng.random(N_VAL)
                test_flips = rng.random(N_TEST)
                xtr, xva, xte = scale_from_train(xtr_raw, xva_raw, xte_raw)
                for regime in REGIMES:
                    shifted = regime == "shifted"
                    yva = labels(xva_raw, rng, shifted=shifted, noise=val_noise, flip_uniform=val_flips)
                    yte = labels(xte_raw, rng, shifted=shifted, noise=test_noise, flip_uniform=test_flips)
                    selected = {}
                    rep_row = {"p": p, "regime": regime, "replication": rep}
                    for kind in ("linear", "rbf"):
                        model_seed = SEED + p * 10000 + rep * 100
                        best, candidates = choose_model(xtr, ytr, xva, yva, kind, p, model_seed)
                        val_score, c, gamma, model = best
                        w, bias, support_count, updates, mapping = model
                        z_test = xte if kind == "linear" else transform_rff(xte, mapping)
                        test_score = balanced_accuracy(yte, z_test @ w + bias)
                        selected[kind] = test_score
                        rep_row[kind] = {"C": c, "gamma": gamma, "validation_balanced_accuracy": val_score,
                                         "test_balanced_accuracy": test_score,
                                         "margin_support_count": support_count, "optimizer_updates": updates,
                                         "candidates": candidates}
                    rep_row["rbf_minus_linear_test_ba"] = selected["rbf"] - selected["linear"]
                    rep_details.append(rep_row)
                    rows.append({"p": p, "regime": regime, "replication": rep,
                                 "linear": selected["linear"], "rbf": selected["rbf"],
                                 "difference": selected["rbf"] - selected["linear"]})

    summary = {}
    for p in DIMS:
        for regime in REGIMES:
            key = f"p{p}_{regime}"
            sub = [r for r in rows if r["p"] == p and r["regime"] == regime]
            summary[key] = {
                "linear_test_balanced_accuracy": ci95([r["linear"] for r in sub]),
                "rbf_test_balanced_accuracy": ci95([r["rbf"] for r in sub]),
                "paired_rbf_minus_linear": ci95([r["difference"] for r in sub]),
            }
    shift_summary = {}
    for p in DIMS:
        for kind in ("linear", "rbf"):
            stat = [r[kind] for r in rows if r["p"] == p and r["regime"] == "stationary"]
            shft = [r[kind] for r in rows if r["p"] == p and r["regime"] == "shifted"]
            shift_summary[f"p{p}_{kind}_shifted_minus_stationary"] = ci95(np.array(shft) - np.array(stat))

    results = {
        "experiment_id": EXPERIMENT_ID, "seed": SEED, "replications": REPS,
        "n_train": N_TRAIN, "n_validation": N_VAL, "n_test": N_TEST,
        "dimensions": list(DIMS), "regimes": list(REGIMES),
        "summary": summary, "paired_shift_effects": shift_summary,
        "per_replication": rep_details,
        "scope": "Synthetic classification only; no market data, portfolio, or return claim."
    }
    (OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    write_results_table(summary)
    plot_results(summary)
    plot_margin_geometry()
    return results


def write_results_table(summary):
    def cell(stats):
        lo, hi = stats["ci95_t"]
        return f"{stats['mean']:.3f} [{lo:.3f}, {hi:.3f}]"
    lines = [
        r"\begin{table}[htbp]", r"\centering", r"\small",
        r"\caption{Test balanced accuracy and paired RFF-RBF minus linear SVM difference (95\% $t$ intervals, five paired replications). Synthetic data only.}",
        r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{llccc}", r"\toprule", r"Dimension & Regime & Linear SVM & RFF-RBF SVM & Paired difference\\", r"\midrule"
    ]
    for p in DIMS:
        for regime in REGIMES:
            item = summary[f"p{p}_{regime}"]
            lines.append(f"$p={p}$ & {regime} & {cell(item['linear_test_balanced_accuracy'])} & {cell(item['rbf_test_balanced_accuracy'])} & {cell(item['paired_rbf_minus_linear'])}" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"}", r"\label{tab:c52-kernel-results}", r"\end{table}"]
    (OUT / "results_table.tex").write_text("\n".join(lines) + "\n")


def plot_results(summary):
    labels_x = ["p=6\nstationary", "p=6\nshifted", "p=32\nstationary", "p=32\nshifted"]
    keys = ["p6_stationary", "p6_shifted", "p32_stationary", "p32_shifted"]
    linear = [summary[k]["linear_test_balanced_accuracy"]["mean"] for k in keys]
    rbf = [summary[k]["rbf_test_balanced_accuracy"]["mean"] for k in keys]
    lerr = [1.96 * summary[k]["linear_test_balanced_accuracy"]["sd"] / math.sqrt(REPS) for k in keys]
    rerr = [1.96 * summary[k]["rbf_test_balanced_accuracy"]["sd"] / math.sqrt(REPS) for k in keys]
    x = np.arange(len(keys)); width = 0.34
    fig, ax = plt.subplots(figsize=(8.4, 4.7), constrained_layout=True)
    ax.bar(x - width/2, linear, width, yerr=lerr, capsize=3, label="Linear kernel", color="#4C78A8")
    ax.bar(x + width/2, rbf, width, yerr=rerr, capsize=3, label="RBF kernel", color="#F58518")
    ax.axhline(0.5, color="#555555", linewidth=1, linestyle="--", label="Chance reference")
    ax.set_xticks(x, labels_x)
    ax.set_ylim(0.35, 1.0)
    ax.set_ylabel("Test balanced accuracy")
    ax.set_title("Validation-selected SVMs on synthetic regimes")
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.29))
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(OUT / "kernel_comparison.pdf")
    plt.close(fig)


def plot_margin_geometry():
    rng = np.random.default_rng(520053)
    n = 52
    x = rng.uniform(-1.5, 1.5, size=(n, 2))
    y = np.where(x[:, 0] * x[:, 1] >= 0.0, 1, -1)
    keep = (np.abs(x[:, 0] * x[:, 1]) > 0.15)
    x, y = x[keep], y[keep]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), constrained_layout=True)
    ax = axes[0]
    for cls, color, marker, name in [(1, "#4C78A8", "o", "Class +1"), (-1, "#E45756", "s", "Class -1")]:
        pts = x[y == cls]
        ax.scatter(pts[:, 0], pts[:, 1], c=color, marker=marker, s=24, label=name, edgecolor="white", linewidth=0.3)
    ax.set_title("A linear boundary cannot separate XOR")
    ax.set_xlabel("Feature $x_1$"); ax.set_ylabel("Feature $x_2$")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(alpha=0.2)
    ax = axes[1]
    u = x[:, 0] * x[:, 1]
    jitter = rng.normal(0, 0.025, len(u))
    for cls, color, marker, name in [(1, "#4C78A8", "o", "Class +1"), (-1, "#E45756", "s", "Class -1")]:
        mask = y == cls
        ax.scatter(u[mask], jitter[mask], c=color, marker=marker, s=24, label=name, edgecolor="white", linewidth=0.3)
    ax.axvline(0.0, color="#222222", linewidth=1.5)
    ax.axvspan(-0.15, 0.15, color="#999999", alpha=0.18)
    ax.set_title("Mapped feature separates the classes")
    ax.set_xlabel(r"Mapped feature $\phi(x)=x_1x_2$")
    ax.set_yticks([]); ax.set_ylabel("Illustrative jitter")
    ax.grid(axis="x", alpha=0.2)
    fig.savefig(OUT / "kernel_geometry.pdf")
    plt.close(fig)


if __name__ == "__main__":
    result = run()
    print(json.dumps({"experiment_id": result["experiment_id"], "summary": result["summary"],
                      "paired_shift_effects": result["paired_shift_effects"]}, indent=2))
