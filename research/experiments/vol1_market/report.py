"""Book tables and figures for the Volume I market tests.

    PYTHONPATH=evoquant/python .venv/bin/python research/experiments/vol1_market/report.py <snapshot>

Tables come from results.json. Figures are redrawn from the hashed snapshot.
"""
import hashlib, json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter, FixedLocator
import numpy as np
from analysis import load, tests

HERE = Path(__file__).resolve().parent
BLUE, ORANGE = "#0072B2", "#E69F00"
NAMES = {"C25-MKT-01": "Trend, long or bills", "C26-MKT-01": "Industry momentum", "C27-MKT-01": "Short-term reversal",
         "C29-MKT-01": "Value", "C29-MKT-02": "Profitability", "C29-MKT-03": "Low variance",
         "C29-MKT-04": "Mix, US", "C29-MKT-05": "Mix, Developed ex US"}
BENCH = {"C25-MKT-01": "Equal weight", "C29-MKT-03": "US market"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight"})
pct = lambda x: f"{x * 100:.1f}".replace("-", "$-$")
num = lambda x: f"{x:.2f}".replace("-", "$-$")
month = lambda d: f"{d // 100}--{d % 100:02d}"


def table(ids, name, results):
    out = [r"\begin{tabular}{llrrrr}\toprule",
           r"Portfolio & Window & Before costs & After costs & Sharpe & Drawdown \\\midrule"]
    for k in ids:
        for part in ("before", "main"):
            x = results[k][part]; w = f"{x['from'] // 100}--{x['to'] // 100}"
            n = x["net10"]
            out.append(f"{NAMES[k]} & {w} & {pct(x['net0']['mean'])} & {pct(n['mean'])} & {num(n['sharpe'])} & {pct(n['max_drawdown'])} \\\\")
            if k in BENCH:
                b = x["benchmark"]
                out.append(f"\\quad {BENCH[k]} & {w} & & {pct(b['mean'])} & {num(b['sharpe'])} & {pct(b['max_drawdown'])} \\\\")
        if k != ids[-1]:
            out.append(r"\addlinespace")
    (HERE / f"{name}.tex").write_text("\n".join(out + [r"\bottomrule\end{tabular}", ""]))


def panel(ax, k, t, legend=True):
    g, tr, bg, bt = t["run"](t["warm"]); d = t["dates"][t["warm"]:]
    x = d // 100 + (d % 100) / 12
    wealth = lambda r: np.concatenate([[1], np.cumprod(1 + r)])
    x = np.concatenate([[x[0] - 1 / 12], x])
    net = wealth(g - 1e-3 * tr)
    lines = [(net, BLUE, "-", "After costs" if bg is None else NAMES[k])]
    lines.append((wealth(g), ORANGE, "--", "Before costs") if bg is None else (wealth(bg - 1e-3 * bt), ORANGE, "--", BENCH[k]))
    for y, c, s, label in lines:
        ax.plot(x, y, color=c, ls=s, lw=1.2, label=label)
    start = t["start"] // 100
    ax.axvline(start, color="0.35", lw=.8, ls=":")
    ax.set_yscale("log"); lo, hi = (f(z[0].min() if f is min else z[0].max() for z in lines) for f in (min, max))
    ticks = [v for e in range(-3, 6) for v in ((1, 2, 5) if hi / lo < 60 else (1,)) for v in [v * 10.0 ** e] if lo * .7 <= v <= hi * 1.4]
    ax.yaxis.set_major_locator(FixedLocator(ticks)); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,g}".replace("$", r"\$")))
    ax.yaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_locator(FixedLocator([]))
    ax.grid(axis="y", lw=.4, color="0.88")
    if legend:
        ax.legend(frameon=False, fontsize=8, loc="upper left")


def save(fig, name):
    fig.savefig(HERE / "figures" / f"{name}.pdf", metadata={"CreationDate": None}); plt.close(fig)


def main(snapshot):
    record = json.loads((HERE / "results.json").read_text()); results = record["results"]
    for n, h in record["data"]["sha256"].items():
        if hashlib.sha256((Path(snapshot) / n).read_bytes()).hexdigest() != h:
            raise SystemExit(f"{n} is not the file used for results.json")
    T = tests(load(snapshot))
    for ids, name in ((["C25-MKT-01"], "trend"), (["C26-MKT-01"], "momentum"), (["C27-MKT-01"], "reversal"),
                      ([f"C29-MKT-0{i}" for i in range(1, 6)], "factors")):
        table(ids, name, results)
        if len(ids) == 1:
            fig, ax = plt.subplots(figsize=(5.2, 2.7)); panel(ax, ids[0], T[ids[0]]); save(fig, name)
    fig, axes = plt.subplots(3, 2, figsize=(6.4, 6.6)); axes = axes.ravel()
    for ax, k in zip(axes, [f"C29-MKT-0{i}" for i in range(1, 6)]):
        panel(ax, k, T[k], legend=k in ("C29-MKT-01", "C29-MKT-03")); ax.set_title(NAMES[k], fontsize=9, loc="left")
    axes[-1].axis("off"); fig.tight_layout(); save(fig, "factors")


if __name__ == "__main__":
    main(sys.argv[1])
