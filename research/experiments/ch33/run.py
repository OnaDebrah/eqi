"""Execute the prespecified Chapter 33 hierarchical-risk-parity studies.

Run from the repository root:

    PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
      .venv/bin/python research/experiments/ch33/run.py
"""
from pathlib import Path
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone

import numpy as np
import scipy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram

from evoquant.strategies.hrp import (cluster_labels, corr_distance, hrp_weights,
                                     inverse_vol_weights, leaf_order, linkage,
                                     rand_index)
from evoquant.strategies.risk_parity import erc_weights, max_sharpe, min_variance
from evoquant.strategies.momentum import summary
from evoquant.provenance import git

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
RED, PURPLE, GREY = "#D55E00", "#CC79A7", "#555555"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight",
                     "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, GREEN,
                                                          RED, PURPLE, GREY])})

N, BLOCKS, T = 60, 5, 180
EST, EVAL = 60, 60
SEED = 330000
metrics = {}


def table(name, headers, rows, fmt):
    text = "\\begin{tabular}{" + fmt + "}\\toprule\n"
    text += " & ".join(headers) + " \\\\\n\\midrule\n"
    text += "\n".join(" & ".join(map(str, row)) + " \\\\" for row in rows)
    text += "\n\\bottomrule\\end{tabular}\n"
    (OUT / (name + ".tex")).write_text(text)


def plot_save(fig, name):
    fig.savefig(OUT / (name + ".pdf"),
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def simulate(seed=SEED):
    rng = np.random.default_rng(seed)
    per = N // BLOCKS
    labels = np.repeat(np.arange(BLOCKS), per)
    fvol = np.array([0.030, 0.040, 0.025, 0.035, 0.045])
    corr = np.full((BLOCKS, BLOCKS), 0.1)
    np.fill_diagonal(corr, 1.0)
    chol = np.linalg.cholesky(corr)
    load = rng.uniform(0.7, 1.3, (N, BLOCKS))
    # Each asset loads mainly on its own block factor.
    for i in range(N):
        load[i, labels[i]] = rng.uniform(0.8, 1.3)
        for b in range(BLOCKS):
            if b != labels[i]:
                load[i, b] *= 0.15
    idio = rng.uniform(0.03, 0.06, N)
    factors = rng.standard_normal((T, BLOCKS)) @ chol.T * fvol
    returns = factors @ load.T + rng.standard_normal((T, N)) * idio
    cov_true = load @ (chol * fvol[:, None]) @ (chol * fvol[:, None]).T @ load.T \
        + np.diag(idio ** 2)
    return returns, labels, cov_true


def stats(r):
    r = np.asarray(r)
    sd = float(np.std(r, ddof=1))
    eq = np.cumprod(1 + r)
    return {"sharpe": float(np.mean(r) / sd * np.sqrt(12)),
            "vol": sd * np.sqrt(12),
            "maxdd": float(np.min(eq / np.maximum.accumulate(eq) - 1))}


R, labels_true, cov_true = simulate()
sample = R[:EST]
cov_hat = np.cov(sample, rowvar=False, ddof=1)
corr_hat = cov_hat / np.sqrt(np.outer(np.diag(cov_hat), np.diag(cov_hat)))

# --------------------------------------------------------------------------- #
# C33-CLUSTER-01: recovery of the block structure
# --------------------------------------------------------------------------- #
def recover(method, k=BLOCKS):
    merges = linkage(corr_distance(corr_hat), method)
    return cluster_labels(merges, N, k), merges


cluster_rows = []
for method in ("single", "average", "complete"):
    lab, _ = recover(method)
    cluster_rows.append([method.capitalize(), f"{rand_index(labels_true, lab):.3f}",
                         f"{len(np.unique(lab))}"])
table("cluster", ["Linkage", "Rand index", "Clusters"], cluster_rows, "lrr")
metrics["rand_average"] = float(cluster_rows[1][1])

# --------------------------------------------------------------------------- #
# C33-HRP-01: comparison in high dimensions
# --------------------------------------------------------------------------- #
weights = {
    "HRP (average)": hrp_weights(cov_hat, "average"),
    "Equal weight": np.full(N, 1.0 / N),
    "Inverse volatility": inverse_vol_weights(cov_hat),
    "Minimum variance": min_variance(cov_hat),
    "ERC": erc_weights(cov_hat),
    "Maximum Sharpe": max_sharpe(cov_hat, sample.mean(axis=0)),
}
hrp_rows = []
for label, w in weights.items():
    r = w @ R[EST:EST + EVAL].T
    st = stats(r)
    hrp_rows.append([label, f"{st['sharpe']:.2f}", f"{100 * st['vol']:.2f}",
                     f"{st['maxdd']:.2f}", f"{1.0 / np.sum(w ** 2):.1f}",
                     f"{100 * np.max(w):.1f}"])
table("hrp", ["Portfolio", "Sharpe", "Vol (\\%)", "Max DD", "Effective N",
              "Largest (\\%)"], hrp_rows, "lrrrrr")
metrics.update({"hrp_sharpe": float(hrp_rows[0][1]),
                "ew_sharpe": float(hrp_rows[1][1]),
                "hrp_eff_n": float(hrp_rows[0][4]),
                "mv_largest": float(hrp_rows[3][5])})

# --------------------------------------------------------------------------- #
# C33-LINK-01: linkage sensitivity
# --------------------------------------------------------------------------- #
link_rows = []
for method in ("single", "average", "complete"):
    w = hrp_weights(cov_hat, method)
    st = stats(w @ R[EST:EST + EVAL].T)
    lab, _ = recover(method)
    link_rows.append([method.capitalize(), f"{st['sharpe']:.2f}",
                      f"{np.linalg.norm(w):.3f}", f"{100 * np.max(w):.1f}",
                      f"{rand_index(labels_true, lab):.3f}"])
table("linkage", ["Linkage", "Sharpe", "$\\|w\\|_2$", "Largest (\\%)",
                  "Rand index"], link_rows, "lrrrr")
metrics["link_single_sharpe"] = float(link_rows[0][1])

# --------------------------------------------------------------------------- #
# C33-STAB-01: bootstrap stability
# --------------------------------------------------------------------------- #
rng = np.random.default_rng(331000)
boot_idx = [rng.integers(0, EST, EST) for _ in range(12)]
w_full = {"HRP": hrp_weights(cov_hat, "average"),
          "Minimum variance": min_variance(cov_hat)}
stab_rows = []
for label, base in w_full.items():
    distances, largest = [], []
    for idx in boot_idx:
        cb = np.cov(sample[idx], rowvar=False, ddof=1)
        wb = hrp_weights(cb, "average") if label == "HRP" else min_variance(cb)
        distances.append(float(np.sum(np.abs(wb - base))))
        largest.append(float(np.max(wb)))
    stab_rows.append([label, f"{np.mean(distances):.3f}",
                      f"{np.std(distances, ddof=1):.3f}",
                      f"{100 * np.mean(largest):.1f}"])
table("stability", ["Portfolio", "Mean L1 change", "SD of L1", "Mean largest (\\%)"],
      stab_rows, "lrrr")
metrics["hrp_stability_l1"] = float(stab_rows[0][1])
metrics["mv_stability_l1"] = float(stab_rows[1][1])

# --------------------------------------------------------------------------- #
# C33-DENDRO-01: quasi-diagonalisation
# --------------------------------------------------------------------------- #
merges = linkage(corr_distance(corr_hat), "average")
order = leaf_order(merges, N)
d = corr_distance(corr_hat)


def adjacent_distance(seq):
    return float(np.mean([d[seq[i], seq[i + 1]] for i in range(len(seq) - 1)]))


before = adjacent_distance(list(range(N)))
after = adjacent_distance(order)
table("dendro", ["Ordering", "Mean adjacent distance"],
      [["Identity", f"{before:.3f}"], ["Quasi-diagonal", f"{after:.3f}"]], "lr")
metrics.update({"adjacent_before": before, "adjacent_after": after})

# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
Z = np.zeros((len(merges), 4))
for k, (a, b, height, size) in enumerate(merges):
    Z[k] = [a, b, height, size]
fig, ax = plt.subplots(figsize=(6.0, 2.9))
dendrogram(Z, ax=ax, no_labels=True, color_threshold=0)
ax.set_ylabel("Distance")
fig.tight_layout()
plot_save(fig, "dendrogram")

fig, ax = plt.subplots(figsize=(4.2, 3.6))
im = ax.imshow(d[np.ix_(order, order)], cmap="viridis")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
ax.set_title("Quasi-diagonal correlation distance", fontsize=8)
fig.tight_layout()
plot_save(fig, "ordered")

fig, ax = plt.subplots(figsize=(5.0, 2.8))
x = np.arange(N)
ax.bar(x - 0.2, 100 * weights["HRP (average)"], width=0.4, color=BLUE, label="HRP")
ax.bar(x + 0.2, 100 * weights["Equal weight"], width=0.4, color=ORANGE, label="Equal weight")
ax.set_xlabel("Asset")
ax.set_ylabel("Weight (%)")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
plot_save(fig, "weights")

# --------------------------------------------------------------------------- #
# Manifest and metrics
# --------------------------------------------------------------------------- #
def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


outputs = sorted(p.name for p in OUT.iterdir()
                 if p.suffix in {".csv", ".tex", ".pdf"} or p.name == "metrics.json")
manifest = {
    "run_utc": datetime.now(timezone.utc).isoformat(),
    "chapter": 33,
    "experiments": ["C33-CLUSTER-01", "C33-HRP-01", "C33-LINK-01",
                    "C33-STAB-01", "C33-DENDRO-01"],
    "git_head": git("rev-parse", "HEAD"),
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "matplotlib": matplotlib.__version__,
    "platform": platform.platform(),
    "command": ("PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl "
                ".venv/bin/python research/experiments/ch33/run.py"),
    "inputs": {str(p.relative_to(ROOT)): sha(str(p.relative_to(ROOT)))
               for p in [ROOT / "research/experiments/ch33/run.py",
                         ROOT / "research/experiments/ch33/protocol.md",
                         ROOT / "evoquant/python/evoquant/strategies/hrp.py"]},
    "outputs": {name: sha(str((OUT / name).relative_to(ROOT))) for name in outputs
                if name != "metrics.json"},
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True)
                                 + "\n")
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({"metrics": metrics, "outputs": len(outputs)}, indent=2))
