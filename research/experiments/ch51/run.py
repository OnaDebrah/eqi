"""Execute the prespecified Chapter 51 studies.

Run from the repository root:

    PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
      .venv/bin/python research/experiments/ch51/run.py

All data are synthetic and generated here; nothing is historical. The panel is a
cross-section of 150 assets on each of 100 dates with a known nonlinear
data-generating process, split chronologically into train/validation/test.
"""
from pathlib import Path
import hashlib
import json
import platform
import subprocess
import time
from datetime import datetime, timezone

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evoquant.ml.trees import (GradientBoosting, RandomForest, RegressionTree,
                               decile_spread, partial_dependence,
                               permutation_importance, spearman_ic)
from evoquant.provenance import git

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
RED, PURPLE, GREY = "#D55E00", "#CC79A7", "#555555"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight",
                     "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, GREEN,
                                                          RED, PURPLE, GREY])})

SEED = 510000
DATES, ASSETS = 100, 150
N_FEATURES = 10
TRAIN_DATES, VAL_DATES = 60, 20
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


# --------------------------------------------------------------------------- #
# The panel and its data-generating process
# --------------------------------------------------------------------------- #
def make_panel(seed=SEED):
    """Panel of (date, asset, features, target) with a known nonlinear DGP."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((DATES, ASSETS, N_FEATURES))
    signal = (0.9 * z[..., 0]
              + 1.2 * (z[..., 1] > 0) * z[..., 2]
              + 0.8 * np.sin(2.0 * z[..., 3])
              + 0.7 * z[..., 4] * z[..., 5])
    noise = rng.standard_normal((DATES, ASSETS)) * 2.0
    target = signal + noise
    dates = np.repeat(np.arange(DATES), ASSETS)
    return {"z": z, "y": target, "dates": dates}


def flatten(panel, feature_slice=None):
    z = panel["z"] if feature_slice is None else panel["z"][..., feature_slice]
    X = z.reshape(-1, z.shape[-1])
    return X, panel["y"].reshape(-1), panel["dates"]


def split_index(dates, train_dates=TRAIN_DATES, val_dates=VAL_DATES):
    train = dates < train_dates
    val = (dates >= train_dates) & (dates < train_dates + val_dates)
    test = dates >= train_dates + val_dates
    return train, val, test


def ols_fit(X, y):
    A = np.column_stack([np.ones(X.shape[0]), X])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return lambda Xn: np.column_stack([np.ones(Xn.shape[0]), Xn]) @ coef


def r2(y, pred):
    return float(1.0 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


def mse(y, pred):
    return float(np.mean((y - pred) ** 2))


def cross_sectional_stats(panel, dates, pred, mask):
    """Mean IC and decile spread across the dates in ``mask``."""
    ics, spreads = [], []
    n_assets = panel["y"].shape[1]
    pred_grid = pred.reshape(panel["y"].shape)
    for d in np.unique(dates[mask]):
        rows = (dates == d)
        if rows.sum() == 0:
            continue
        y_d = panel["y"][d]
        p_d = pred_grid[d]
        ics.append(spearman_ic(y_d, p_d))
        spreads.append(decile_spread(y_d, p_d))
    return {"ic": float(np.mean(ics)), "ic_sd": float(np.std(ics, ddof=1)),
            "spread": float(np.mean(spreads)),
            "spread_t": float(np.mean(spreads) / (np.std(spreads, ddof=1)
                                                  / np.sqrt(len(spreads))))}


panel = make_panel()
X_all, y_all, dates_all = flatten(panel)
train, val, test = split_index(dates_all)
Xtr, ytr = X_all[train], y_all[train]
Xva, yva = X_all[val], y_all[val]
Xte, yte = X_all[test], y_all[test]
base_rate = float(np.var(ytr))
metrics["panel"] = {"dates": DATES, "assets": ASSETS, "features": N_FEATURES,
                    "train_rows": int(train.sum()), "val_rows": int(val.sum()),
                    "test_rows": int(test.sum()),
                    "target_sd": float(np.std(ytr)),
                    "variance_explained_ceiling": float(
                        1.0 - (2.0 ** 2) / np.var(ytr))}

# Baseline: OLS on the twelve raw features.
ols = ols_fit(Xtr, ytr)
metrics["ols"] = {"train_r2": r2(ytr, ols(Xtr)),
                  "val_r2": r2(yva, ols(Xva)),
                  "test_r2": r2(yte, ols(Xte))}
metrics["ols"].update(cross_sectional_stats(panel, dates_all, ols(X_all), test))

# --------------------------------------------------------------------------- #
# C51-TREE-01: depth and the bias-variance trade-off
# --------------------------------------------------------------------------- #
tree_rows, depth_curve = [], []
for depth in (1, 2, 3, 4, 5, 6, 8, 10):
    tree = RegressionTree(max_depth=depth, min_samples_leaf=25,
                          seed=SEED).fit(Xtr, ytr)
    tr, va, te = mse(ytr, tree.predict(Xtr)), mse(yva, tree.predict(Xva)), \
        mse(yte, tree.predict(Xte))
    depth_curve.append((depth, tr, va, te, tree.n_leaves))
    tree_rows.append([f"{depth}", f"{tree.n_leaves}", f"{tr:.3f}", f"{va:.3f}",
                      f"{te:.3f}", f"{r2(yte, tree.predict(Xte)):.3f}"])
table("tree", ["Depth", "Leaves", "Train MSE", "Val MSE", "Test MSE",
               "Test $R^2$"], tree_rows, "rrrrrr")
metrics["tree_depth"] = [{"depth": d, "leaves": n, "train": tr, "val": va,
                          "test": te} for d, tr, va, te, n in depth_curve]

fig, ax = plt.subplots(figsize=(4.4, 2.9))
depth_curve = np.array(depth_curve)
ax.plot(depth_curve[:, 0], depth_curve[:, 1], "o-", color=BLUE, ms=3,
        label="Train")
ax.plot(depth_curve[:, 0], depth_curve[:, 2], "s--", color=ORANGE, ms=3,
        label="Validation")
ax.plot(depth_curve[:, 0], depth_curve[:, 3], "^:", color=RED, ms=3,
        label="Test")
ax.set_xlabel("Maximum depth")
ax.set_ylabel("Mean squared error")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
plot_save(fig, "depth")

# --------------------------------------------------------------------------- #
# C51-FOREST-01: bagging and the number of trees
# --------------------------------------------------------------------------- #
t0 = time.perf_counter()
forest = RandomForest(n_trees=100, max_depth=6, min_samples_leaf=25,
                      seed=SEED).fit(Xtr, ytr)
metrics["forest_fit_seconds"] = round(time.perf_counter() - t0, 2)
forest_rows, forest_curve = [], []
for k in (1, 5, 10, 25, 50, 100):
    va = mse(yva, forest.predict(Xva, n_trees=k))
    te = mse(yte, forest.predict(Xte, n_trees=k))
    forest_curve.append((k, va, te))
    forest_rows.append([f"{k}", f"{va:.3f}", f"{te:.3f}"])
oob = float(np.nanmean((ytr - forest.oob_prediction) ** 2))
single = RegressionTree(max_depth=6, min_samples_leaf=25,
                        seed=SEED).fit(Xtr, ytr)
forest_pred = forest.predict(Xte)
metrics["forest"] = {"oob_mse": oob, "test_mse": mse(yte, forest_pred),
                     "test_r2": r2(yte, forest_pred),
                     "single_tree_test_mse": mse(yte, single.predict(Xte)),
                     "curve": [{"trees": k, "val": va, "test": te}
                               for k, va, te in forest_curve]}
metrics["forest"].update(cross_sectional_stats(panel, dates_all, forest.predict(X_all),
                                               test))
table("forest", ["Trees", "Val MSE", "Test MSE"], forest_rows, "rrr")
forest_rows_extra = [
    ["Single tree, depth 6", "--", f"{mse(yva, single.predict(Xva)):.3f}",
     f"{mse(yte, single.predict(Xte)):.3f}"],
    ["Random forest, OOB", "100", f"{oob:.3f}", "--"],
    ["Random forest", "100", f"{mse(yva, forest.predict(Xva)):.3f}",
     f"{mse(yte, forest_pred):.3f}"],
]
table("forest_models", ["Model", "Trees", "Val MSE", "Test MSE"],
      forest_rows_extra, "lrrr")

# --------------------------------------------------------------------------- #
# C51-BOOST-01: shrinkage, the number of trees and early stopping
# --------------------------------------------------------------------------- #
boost_rows, boost_curves = [], {}
for rate in (0.05, 0.15):
    gb = GradientBoosting(n_trees=150, learning_rate=rate, max_depth=3,
                          min_samples_leaf=25, seed=SEED).fit(Xtr, ytr)
    val_curve = [mse(yva, gb.predict(Xva, n_trees=k)) for k in range(1, 151)]
    best_k = int(np.argmin(val_curve)) + 1
    test_mse = mse(yte, gb.predict(Xte, n_trees=best_k))
    boost_curves[rate] = val_curve
    boost_rows.append([f"{rate:.2f}", f"{best_k}", f"{val_curve[best_k - 1]:.3f}",
                       f"{test_mse:.3f}",
                       f"{r2(yte, gb.predict(Xte, n_trees=best_k)):.3f}"])
    metrics[f"boost_{rate}"] = {"best_trees": best_k,
                                "val_mse": float(val_curve[best_k - 1]),
                                "test_mse": test_mse,
                                "train_loss_final": float(gb.train_loss_[-1])}
table("boost", ["Learning rate", "Trees at minimum", "Val MSE", "Test MSE",
                "Test $R^2$"], boost_rows, "rrrrr")
metrics["boosting_curves"] = {str(k): [float(v) for v in vals]
                              for k, vals in boost_curves.items()}

fig, ax = plt.subplots(figsize=(4.4, 2.9))
for rate, colour in ((0.05, BLUE), (0.15, ORANGE)):
    ax.plot(np.arange(1, 151), boost_curves[rate], "-", color=colour,
            label=f"$\\eta={rate}$")
ax.set_xlabel("Trees")
ax.set_ylabel("Validation MSE")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
plot_save(fig, "boosting")

# --------------------------------------------------------------------------- #
# C51-MODELS-01: the four models side by side on the same split
# --------------------------------------------------------------------------- #
gb_015 = None
for rate, curves in boost_curves.items():
    if abs(rate - 0.15) < 1e-12:
        gb_015 = curves            # the fitted model is re-used below
model_rows = []


def summarise(label, pred_all, fit_seconds):
    stats = cross_sectional_stats(panel, dates_all, pred_all, test)
    return [label, f"{r2(yva, pred_all[val]):.3f}", f"{r2(yte, pred_all[test]):.3f}",
            f"{stats['ic']:+.3f}", f"{stats['spread']:+.3f}",
            f"{stats['spread_t']:.1f}", f"{fit_seconds}"]


model_rows.append(summarise("Ordinary least squares", ols(X_all), "<1"))
model_rows.append(summarise("Single tree, depth 6", single.predict(X_all), "<1"))
model_rows.append(summarise("Random forest, 100 trees", forest.predict(X_all),
                            f"{metrics['forest_fit_seconds']:.0f}"))
# Refit the boosted model at the selected learning rate and tree count so that
# the comparison uses one object per row.
gb_cmp = GradientBoosting(n_trees=99, learning_rate=0.15, max_depth=3,
                          min_samples_leaf=25, seed=SEED).fit(Xtr, ytr)
model_rows.append(summarise("Gradient boosting, 99 trees",
                            gb_cmp.predict(X_all), "<1"))
table("models", ["Model", "Val $R^2$", "Test $R^2$", "Test IC",
                 "Decile spread", "$t$", "Fit (s)"], model_rows, "lrrrrrr")
metrics["models"] = [{"model": r[0], "val_r2": float(r[1]),
                      "test_r2": float(r[2]), "ic": float(r[3]),
                      "spread": float(r[4]), "t": float(r[5])}
                     for r in model_rows]

# --------------------------------------------------------------------------- #
# C51-PD-01: partial dependence, the shape of a fitted effect
# --------------------------------------------------------------------------- #
pd_rows, pd_curves = [], {}
for j in range(4):
    grid, curve = partial_dependence(gb_cmp, Xte, j, n_grid=25)
    pd_curves[j] = (grid, curve)
    pd_rows.append([f"$z_{{{j + 1}}}$", f"{curve.min():.2f}", f"{curve.max():.2f}",
                    f"{curve.max() - curve.min():.2f}",
                    f"{np.argmax(curve) * 100 // (curve.size - 1)}"])
table("pd", ["Feature", "Min", "Max", "Range", "Peak at"], pd_rows, "lrrrr")
metrics["partial_dependence"] = {f"z{j + 1}": {"range": float(c.max() - c.min()),
                                               "min": float(c.min()),
                                               "max": float(c.max())}
                                 for j, (g, c) in pd_curves.items()}

fig, axes = plt.subplots(2, 2, figsize=(5.4, 3.8), sharey=True)
for j, ax in enumerate(axes.ravel()):
    grid, curve = pd_curves[j]
    ax.plot(grid, curve, color=[BLUE, ORANGE, GREEN, RED][j])
    ax.set_title(f"$z_{{{j + 1}}}$", fontsize=8)
    ax.tick_params(labelsize=6)
for ax in axes[1]:
    ax.set_xlabel("feature value", fontsize=7)
for ax in axes[:, 0]:
    ax.set_ylabel("predicted return", fontsize=7)
fig.tight_layout()
plot_save(fig, "pd")

# --------------------------------------------------------------------------- #
# C51-IMPORT-01: impurity against permutation importance
# --------------------------------------------------------------------------- #
# Two pure-noise features are appended so that the ranking can be judged
# against the truth.
rng = np.random.default_rng(SEED + 1)
noise_features = rng.standard_normal((X_all.shape[0], 2))
X_ext = np.column_stack([X_all, noise_features])
X_ext_tr = X_ext[train]
forest_ext = RandomForest(n_trees=60, max_depth=6, min_samples_leaf=25,
                          seed=SEED + 2).fit(X_ext_tr, ytr)
imp = forest_ext.feature_importances()
perm = permutation_importance(forest_ext, X_ext[val], yva, repeats=3, seed=SEED)
names = [f"$z_{{{j + 1}}}$" for j in range(N_FEATURES)] + ["$n_1$", "$n_2$"]
imp_rank = np.argsort(np.argsort(-imp))
perm_rank = np.argsort(np.argsort(-perm))
imp_rows = []
for j in range(len(names)):
    imp_rows.append([names[j], f"{imp[j]:.3f}", f"{imp_rank[j] + 1}",
                     f"{perm[j]:.3f}", f"{perm_rank[j] + 1}"])
table("importance", ["Feature", "Impurity", "Rank", "Permutation (MSE)",
                     "Rank"], imp_rows, "lrrrr")
metrics["importance"] = {"impurity": imp.tolist(), "permutation": perm.tolist(),
                         "noise_impurity_mean": float(imp[-2:].mean()),
                         "noise_permutation_mean": float(perm[-2:].mean()),
                         "max_noise_impurity_rank": int(max(imp_rank[-2:]) + 1)}

fig, ax = plt.subplots(figsize=(4.6, 2.9))
pos = np.arange(len(names))
ax.bar(pos - 0.2, imp / imp.sum(), width=0.4, color=BLUE, label="Impurity")
ax.bar(pos + 0.2, perm / max(perm.sum(), 1e-12), width=0.4, color=ORANGE,
       label="Permutation")
ax.set_xticks(pos)
ax.set_xticklabels(names, fontsize=7)
ax.set_ylabel("Share of importance")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
plot_save(fig, "importance")

# --------------------------------------------------------------------------- #
# C51-FAIL-01: leakage and a change of regime
# --------------------------------------------------------------------------- #
# (a) Honest: the eight informative features only.
# (b) Leaky: a feature that is a noisy copy of the target in the first 80 dates
#     and pure noise afterwards, which is what a look-ahead join looks like.
# (c) Regime: the sign of the first feature flips after the split.
def run_case(X_case, label):
    Xt, Xv, Xs = X_case[train], X_case[val], X_case[test]
    model = RandomForest(n_trees=40, max_depth=6, min_samples_leaf=25,
                         seed=SEED + 3).fit(Xt, ytr)
    pred_all = model.predict(X_case)
    stats = cross_sectional_stats(panel, dates_all, pred_all, test)
    return {"model": label,
            "train_r2": r2(ytr, model.predict(Xt)),
            "val_r2": r2(yva, model.predict(Xv)),
            "test_r2": r2(yte, model.predict(Xs)),
            "ic": stats["ic"], "spread": stats["spread"],
            "spread_t": stats["spread_t"]}


honest = run_case(X_all, "Honest features")
leaked = y_all + rng.standard_normal(y_all.size) * 1.5
leaked[dates_all >= TRAIN_DATES + VAL_DATES] = rng.standard_normal(
    int((dates_all >= TRAIN_DATES + VAL_DATES).sum()))
leak = np.column_stack([X_all, leaked])
leaky = run_case(leak, "Leaky feature")
X_regime = X_all.copy()
flip = np.ones_like(y_all)
flip[dates_all >= TRAIN_DATES + VAL_DATES] = -1.0
X_regime[:, 0] = X_regime[:, 0] * flip
regime = run_case(X_regime, "Regime shift")
fail_rows = []
for case in (honest, leaky, regime):
    fail_rows.append([case["model"], f"{case['train_r2']:.3f}",
                      f"{case['val_r2']:.3f}", f"{case['test_r2']:.3f}",
                      f"{case['ic']:+.3f}", f"{case['spread']:+.3f}",
                      f"{case['spread_t']:.1f}"])
table("failure", ["Case", "Train $R^2$", "Val $R^2$", "Test $R^2$",
                  "Test IC", "Decile spread", "$t$"], fail_rows, "lrrrrrr")
metrics["failure"] = {c["model"]: {k: v for k, v in c.items() if k != "model"}
                      for c in (honest, leaky, regime)}

# --------------------------------------------------------------------------- #
# Manifest and metrics
# --------------------------------------------------------------------------- #
def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


outputs = sorted(p.name for p in OUT.iterdir()
                 if p.suffix in {".tex", ".pdf"} or p.name == "metrics.json")
manifest = {
    "run_utc": datetime.now(timezone.utc).isoformat(),
    "chapter": 51,
    "experiments": ["C51-TREE-01", "C51-FOREST-01", "C51-BOOST-01",
                    "C51-IMPORT-01", "C51-FAIL-01"],
    "git_head": git("rev-parse", "HEAD"),
    "python": platform.python_version(),
    "numpy": np.__version__,
    "platform": platform.platform(),
    "seed": SEED,
    "command": ("PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl "
                ".venv/bin/python research/experiments/ch51/run.py"),
    "panel": metrics["panel"],
    "inputs": {str(p.relative_to(ROOT)): sha(str(p.relative_to(ROOT)))
               for p in [ROOT / "research/experiments/ch51/run.py",
                         ROOT / "research/experiments/ch51/protocol.md",
                         ROOT / "evoquant/python/evoquant/ml/trees.py"]},
    "outputs": {name: sha(str((OUT / name).relative_to(ROOT))) for name in outputs
                if name != "metrics.json"},
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True)
                                 + "\n")
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({k: metrics[k] for k in ("ols", "tree_depth", "forest",
                                          "importance", "failure")},
                 indent=1, default=str)[:3000])
