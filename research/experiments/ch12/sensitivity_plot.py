"""Analytic cap path for the chapter's three-sleeve diagonal quadratic."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

cap_change = np.linspace(0, .15, 301)
binding_change = np.minimum(cap_change, 3/28)
weights = np.array([.55+binding_change, .35-2*binding_change/3, .1-binding_change/3])
multiplier = np.maximum(0, .25-7*cap_change/3)
assert np.allclose(weights.sum(axis=0), 1)
assert np.all(weights[0] <= .55+cap_change+1e-14)
fig, axes = plt.subplots(2, 1, sharex=True, figsize=(5.1, 4.0), layout="constrained")
for w, style, name in zip(weights, ["-", "--", "-."], ["First", "Second", "Third"]):
    axes[0].plot(100*cap_change, 100*w, style, label=name)
axes[0].set_ylabel("Allocation (%)")
axes[0].legend(frameon=False, ncol=3, fontsize=8)
axes[1].plot(100*cap_change, multiplier, color="#823a26")
axes[1].set(xlabel="Increase in first cap (percentage points)", ylabel="Cap multiplier")
for ax in axes:
    ax.axvline(100*3/28, color=".45", linestyle=":", linewidth=1)
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(Path(__file__).with_name("cap-sensitivity.pdf"),
            metadata={"CreationDate": None, "ModDate": None})
