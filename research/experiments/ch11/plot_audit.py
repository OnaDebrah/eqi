"""Plot the cumulative paired loss ledger, indexed by target fixing."""
import csv
from datetime import date
from itertools import accumulate
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter, MonthLocator

root = Path(__file__).resolve().parent
with (root/"forecasts.csv").open() as stream:
    rows = list(csv.DictReader(stream))
dates = [date.fromisoformat(r["target"]) for r in rows]
fig, axes = plt.subplots(2, 1, figsize=(5.2, 4.8), sharex=True, layout="constrained")
for ax, models in zip(axes, [(("arima", "ARIMA"), ("var", "VAR")), (("state", "Local level"),)]):
    for (model, label), style in zip(models, ["-", "--"]):
        differences = (float(r[model+"_error"])**2 - float(r["zero_error"])**2 for r in rows)
        ax.plot(dates, [v/1000 for v in accumulate(differences)], style, lw=1.4, label=label)
    ax.axhline(0, color=".4", linewidth=.6)
    ax.legend(frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylabel("Cumulative gap\n(thousands)")
axes[-1].xaxis.set_major_locator(MonthLocator(bymonth=[1,3,5,7,9,11]))
axes[-1].xaxis.set_major_formatter(DateFormatter("%b"))
axes[-1].set_xlabel("2023 target fixing")
fig.savefig(root/"cumulative-loss.pdf", metadata={"CreationDate": None, "ModDate": None})
