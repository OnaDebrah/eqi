"""Redraw the context-length chart from the recorded results.

Training seconds depend on the machine, so rerunning run2.py would change them.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight"})
rows = json.loads((OUT / "results_context.json").read_text())["rows"]
ar5 = json.loads((OUT / "results.json").read_text())["metrics"]["ar5_mse"]["mean"]
lengths = [r["context"] for r in rows]
fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9))
axes[0].plot(lengths, [r["attention_mse"]["mean"] for r in rows], "o-", color="#69558d", label="Attention")
axes[0].axhline(ar5, ls="--", color="#9ca3af", label="AR(5)")
axes[0].set_ylabel("Test MSE")
axes[0].legend(frameon=False, fontsize=7)
axes[1].plot(lengths, [r["seconds"]["mean"] for r in rows], "s-", color="#6b9b8a")
axes[1].set_ylabel("Training seconds per fit")
for ax in axes:
    ax.set_xscale("log")
    ax.set_xticks(lengths, [str(v) for v in lengths])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("Context length $L$")
fig.tight_layout()
fig.savefig(OUT / "context.pdf", metadata={"CreationDate": None})
