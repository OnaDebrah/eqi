"""Execute the prespecified Chapter 37 microstructure studies.

Run from the repository root:

    PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
      .venv/bin/python research/experiments/ch37/run.py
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

from evoquant.strategies.microstructure import (amihud, kyle_lambda,
                                                queue_fill_probability,
                                                roll_spread, simulate_snapshots)
from evoquant.provenance import git

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
RED, PURPLE, GREY = "#D55E00", "#CC79A7", "#555555"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight",
                     "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, GREEN,
                                                          RED, PURPLE, GREY])})

SEED = 370000
TICK = 0.01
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


def ols(y, x):
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    n = y.size
    slope = float(np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1))
    intercept = float(y.mean() - slope * x.mean())
    resid = y - intercept - slope * x
    s2 = float(resid @ resid / (n - 2))
    se = float(np.sqrt(s2 / (np.var(x, ddof=1) * (n - 1))))
    r2 = float(np.corrcoef(y, x)[0, 1] ** 2)
    return slope, se, r2


# --------------------------------------------------------------------------- #
# C37-BOOK-01 and C37-IMB-01
# --------------------------------------------------------------------------- #
book_rows, imb_rows = [], []
for regime, sd, impact in (("Calm", 0.3, 0.2), ("Stressed", 0.6, 0.6)):
    snap = simulate_snapshots(5000, seed=SEED, impact=impact, depth_sd=sd)
    obi = snap["obi"]
    changes = snap["changes"]
    book_rows.append([regime, f"{100 * snap['spread'][0]:.2f}",
                      f"{snap['bid_depth'].mean():.0f}",
                      f"{snap['ask_depth'].mean():.0f}",
                      f"{np.std(obi, ddof=1):.3f}",
                      f"{100 * np.mean(np.abs(changes)):.3f}"])
    # changes[t] is the change from mid[t-1] to mid[t], driven by obi[t-1].
    y_next = changes[1:]
    x_prev = obi[:-1]
    slope, se, r2 = ols(y_next, x_prev)
    hit = float(np.mean(np.sign(y_next) == np.sign(x_prev)))
    imb_rows.append([regime, f"{100 * slope:.3f}", f"{slope / se:.1f}",
                     f"{r2:.3f}", f"{100 * hit:.1f}"])
table("book", ["Regime", "Spread (bp)", "Bid depth", "Ask depth",
               "SD of OBI", "Mean $|\\Delta$mid$|$ (bp)"], book_rows, "lrrrrr")
table("imbalance", ["Regime", "Slope (bp per OBI)", "t-stat", "$R^2$",
                    "Hit rate (\\%)"], imb_rows, "lrrrr")
metrics.update({"slope_calm": float(imb_rows[0][1]), "r2_calm": float(imb_rows[0][3]),
                "slope_stress": float(imb_rows[1][1]),
                "hit_calm": float(imb_rows[0][4])})

# --------------------------------------------------------------------------- #
# C37-SPREAD-01: Roll estimator
# --------------------------------------------------------------------------- #
roll_rows = []
for ticks in (1, 2, 4):
    estimates = []
    for rep in range(10):
        snap = simulate_snapshots(5000, seed=SEED + rep, spread_ticks=ticks,
                                  impact=0.3)
        rng = np.random.default_rng(SEED + rep)
        bounce = rng.choice([-1.0, 1.0], snap["mid"].size) * ticks * TICK / 2.0
        estimates.append(roll_spread(snap["mid"] + bounce))
    true = ticks * TICK
    roll_rows.append([f"{ticks}", f"{true:.3f}", f"{np.mean(estimates):.3f}",
                      f"{np.mean(estimates) - true:+.3f}",
                      f"{np.std(estimates, ddof=1):.3f}"])
table("roll", ["Spread (ticks)", "True spread", "Mean estimate", "Bias", "SD"],
      roll_rows, "rrrrr")
metrics["roll_bias_two"] = float(roll_rows[1][3])

# --------------------------------------------------------------------------- #
# C37-QUEUE-01: fill probability
# --------------------------------------------------------------------------- #
positions = (0, 250, 500, 1000, 2000, 5000)
queue_rows = []
for pos in positions:
    p = queue_fill_probability(pos, n_trades=100, mean_trade=50.0, seed=SEED)
    queue_rows.append([f"{pos}", f"{100 * p:.1f}"])
table("queue", ["Queue position", "Fill probability (\\%)"], queue_rows, "rr")
metrics["fill_front"] = float(queue_rows[0][1])
metrics["fill_2000"] = float(queue_rows[4][1])

# --------------------------------------------------------------------------- #
# C37-FRAG-01: venue choice
# --------------------------------------------------------------------------- #
venues = {"A": (1.0, 500.0), "B": (0.5, 200.0)}
def cost(venue, size):
    half, depth = venues[venue]
    return half + 0.1 * size / depth

frag_rows = []
for size in (100, 500, 2000, 5000):
    ca, cb = cost("A", size), cost("B", size)
    best = min(ca, cb)
    frag_rows.append([f"{size}", f"{ca:.2f}", f"{cb:.2f}",
                      f"{best:.2f}", "A" if ca < cb else "B"])
table("fragmentation", ["Order size", "Venue A (ticks)", "Venue B (ticks)",
                        "Best (ticks)", "Chosen"], frag_rows, "rrrrl")
metrics["frag_2000_best"] = float(frag_rows[2][3])

# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
snap = simulate_snapshots(4000, seed=SEED, impact=0.2, depth_sd=0.3)
fig, ax = plt.subplots(figsize=(4.6, 2.8))
idx = np.arange(20)
ax.bar(idx - 0.2, snap["bid_depth"][:20], width=0.4, color=BLUE, label="Bid depth")
ax.bar(idx + 0.2, snap["ask_depth"][:20], width=0.4, color=ORANGE, label="Ask depth")
ax.set_xlabel("Snapshot")
ax.set_ylabel("Depth")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
plot_save(fig, "depth")

fig, ax = plt.subplots(figsize=(4.4, 2.8))
ax.scatter(snap["obi"][:2000], 1e4 * snap["changes"][:2000], s=4, alpha=0.4,
           color=BLUE)
ax.set_xlabel("Order-book imbalance")
ax.set_ylabel("Next mid change (bp)")
fig.tight_layout()
plot_save(fig, "imbalance")

fig, ax = plt.subplots(figsize=(4.2, 2.8))
pos = np.array([float(r[0]) for r in queue_rows])
prob = np.array([float(r[1]) for r in queue_rows])
ax.plot(pos, prob, "o-", color=BLUE, ms=3)
ax.set_xlabel("Queue position")
ax.set_ylabel("Fill probability (%)")
fig.tight_layout()
plot_save(fig, "queue")

# --------------------------------------------------------------------------- #
# Manifest and metrics
# --------------------------------------------------------------------------- #
def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


outputs = sorted(p.name for p in OUT.iterdir()
                 if p.suffix in {".csv", ".tex", ".pdf"} or p.name == "metrics.json")
manifest = {
    "run_utc": datetime.now(timezone.utc).isoformat(),
    "chapter": 37,
    "experiments": ["C37-BOOK-01", "C37-IMB-01", "C37-SPREAD-01",
                    "C37-QUEUE-01", "C37-FRAG-01"],
    "git_head": git("rev-parse", "HEAD"),
    "python": platform.python_version(),
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "matplotlib": matplotlib.__version__,
    "platform": platform.platform(),
    "command": ("PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl "
                ".venv/bin/python research/experiments/ch37/run.py"),
    "inputs": {str(p.relative_to(ROOT)): sha(str(p.relative_to(ROOT)))
               for p in [ROOT / "research/experiments/ch37/run.py",
                         ROOT / "research/experiments/ch37/protocol.md",
                         ROOT / "evoquant/python/evoquant/strategies/microstructure.py"]},
    "outputs": {name: sha(str((OUT / name).relative_to(ROOT))) for name in outputs
                if name != "metrics.json"},
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True)
                                 + "\n")
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({"metrics": metrics, "outputs": len(outputs)}, indent=2))
