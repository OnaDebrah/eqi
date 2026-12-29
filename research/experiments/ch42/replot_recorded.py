"""Redraw the two timing charts from the recorded measurements in metrics.json.

Timings depend on the machine and its load, so rerunning run.py would change them.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
BLUE, RED, ORANGE, GREY = "#0072B2", "#D55E00", "#E69F00", "#555555"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight"})
metrics = json.loads((OUT / "metrics.json").read_text())
META = {"CreationDate": None, "ModDate": None}

rows = metrics["covariance"]
ns = [r["n"] for r in rows]
fig, ax = plt.subplots(figsize=(4.4, 2.9))
slopes = []
for key, style, color, label in (("strided_ms", "o-", RED, "Strided inner loop"),
                                 ("rank1_ms", "s--", BLUE, "Rank-one update")):
    ms = [r[key] for r in rows]
    ax.loglog(ns, ms, style, color=color, ms=3.5, label=label)
    slopes.append(float(np.polyfit(np.log(ns), np.log(ms), 1)[0]))
ax.set_xticks(ns, [str(n) for n in ns])
ax.xaxis.set_minor_locator(plt.NullLocator())
ax.set_xlabel("Assets $N$")
ax.set_ylabel("Median time (ms)")
ax.legend(frameon=False, fontsize=7)
ax.set_title(f"fitted slopes: {slopes[0]:.2f} and {slopes[1]:.2f}", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "scaling.pdf", metadata=META)
plt.close(fig)

rows, f_sum = metrics["threads"], metrics["amdahl"]["f_sum"]
ps = np.array([r["p"] for r in rows], dtype=float)
fig, ax = plt.subplots(figsize=(4.4, 2.9))
ax.plot(ps, ps, ":", color=GREY, label="Ideal")
ax.plot(ps, [r["sum_speedup"] for r in rows], "o-", color=BLUE, ms=3.5, label="Memory-bound")
ax.plot(ps, [r["heavy_speedup"] for r in rows], "s--", color=ORANGE, ms=3.5, label="Compute-bound")
pf = np.linspace(1, 8, 60)
ax.plot(pf, 1.0 / ((1.0 - f_sum) + f_sum / pf), "-", color=RED, lw=1.0, label=f"Amdahl, $f={f_sum:.2f}$")
ax.set_xlabel("Threads $p$")
ax.set_ylabel("Speed-up $S(p)$")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "threads.pdf", metadata=META)
