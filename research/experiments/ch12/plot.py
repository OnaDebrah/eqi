"""Render the n=128 certificate histories from the saved experiment."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
with (root/"trajectory.csv").open() as stream:
    rows = [r for r in csv.DictReader(stream) if r["dimension"] == "128"]
fig, ax = plt.subplots(figsize=(5.4, 2.8), layout="constrained")
for method, label, color in [("projected", "Projected gradient", "#285780"),
                             ("admm", "ADMM", "#a14b26")]:
    series = [r for r in rows if r["method"] == method]
    ax.semilogy([int(r["iteration"]) for r in series], [float(r["gap"]) for r in series],
                label=label, color=color, linewidth=1.8)
ax.axhline(1e-8, color=".35", linestyle=":", linewidth=1, label="Stopping threshold")
ax.set(xlabel="Completed updates", ylabel="Simplex gap (objective units)")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(root/"convergence.pdf", metadata={"CreationDate": None, "ModDate": None})
