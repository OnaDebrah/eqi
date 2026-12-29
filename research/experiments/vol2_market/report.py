"""Book tables and figures for the Volume II market tests.

    PYTHONPATH=evoquant/python .venv/bin/python research/experiments/vol2_market/report.py <snapshot>

Tables come from results.json. Figures are redrawn from the hashed snapshot, and each
redrawn path must reproduce the recorded full-history statistics.
"""
import hashlib, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np
from strategies import COST, START, V1, account, blank, build, inputs, window

HERE = Path(__file__).resolve().parent
BLUE, ORANGE = "#0072B2", "#E69F00"
NAMES = {"C31": ("Equal risk contribution", "Equal weight"), "C32": ("Robust mean--variance", "Without robust terms"),
         "C33": ("Hierarchical risk parity", "Equal weight"), "C35": ("Regime timing", "US market"),
         "C36": ("No-trade band", "Full rebalancing"), "C48": ("Re-chosen lookback", "Fixed 12 months"),
         "C50": ("Ridge long--short", None), "C51": ("Boosted trees long--short", None), "C54": ("Ensemble long--short", None)}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight"})
pct = lambda x: f"{x * 100:.1f}".replace("-", "$-$")
num = lambda x: f"{x:.2f}".replace("-", "$-$")


def table(test, row):
    name, bench = NAMES[test[:3]]
    out = [r"\begin{tabular}{llrrrrr}\toprule",
           r"Portfolio & Window & Before costs & After costs & Sharpe & Drawdown & Traded \\\midrule"]
    for part in ("before", "main"):
        x = row[part]; w = f"{x['from'] // 100}--{x['to'] // 100}"
        for label, key, traded in ((name, "net", "traded_per_year"), (r"\quad " + str(bench), "benchmark", "benchmark_traded_per_year")):
            if key + "10" in x:
                a, b = x[key + "0"], x[key + "10"]
                out.append(f"{label} & {w} & {pct(a['mean'])} & {pct(b['mean'])} & {num(b['sharpe'])} & {pct(b['max_drawdown'])} & {x[traded]:.1f} \\\\")
    (HERE / "tables").mkdir(exist_ok=True)
    (HERE / "tables" / f"{test[:3].lower()}.tex").write_text("\n".join(out + [r"\bottomrule\end{tabular}", ""]))


def figure(job):
    test, z, recorded = job
    d, R, bill, W, bench = build(test, z); warm = int(np.flatnonzero(np.isfinite(W).all(0))[0]) + 1
    x, tr = window(W, account(W, R, bill), warm, d.size); name, bname = NAMES[test[:3]]; net = x - COST * tr
    if bench is None:
        other, olabel, label, key = x, "Before costs", "After costs", "net0"
    else:
        bench = blank(bench, warm - 1); bx, bt = window(bench, account(bench, R, bill), warm, d.size)
        other, olabel, label, key = bx - COST * bt, bname, name.replace("--", "–"), "benchmark10"
    for path, k in ((net, "net10"), (other, key)):
        s = V1.stats(path)
        if any(abs(s[a] - recorded[k][a]) > 1e-9 for a in ("mean", "sharpe", "max_drawdown")):
            raise SystemExit(f"{test}: the redrawn path does not match results.json")
    t = d[warm:] // 100 + (d[warm:] % 100) / 12; t = np.concatenate([[t[0] - 1 / 12], t])
    lines = [(np.concatenate([[1], np.cumprod(1 + p)]), *style) for p, *style in ((net, BLUE, "-", label), (other, ORANGE, "--", olabel))]
    fig, ax = plt.subplots(figsize=(5.2, 2.5))
    for y, c, ls, lab in lines:
        ax.plot(t, y, color=c, ls=ls, lw=1.2, label=lab)
    s = START[test]; ax.axvline(s // 100 + (s % 100 - 1) / 12, color="0.35", lw=.8, ls=":")
    lo, hi = min(l[0].min() for l in lines), max(l[0].max() for l in lines); ax.set_yscale("log")
    steps = (1, 2, 5) if hi / lo < 60 else (1,)
    ax.yaxis.set_major_locator(FixedLocator([v for e in range(-3, 6) for v in (m * 10.0 ** e for m in steps) if lo * .7 <= v <= hi * 1.4]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: rf"\${v:,g}")); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_locator(FixedLocator([])); ax.grid(axis="y", lw=.4, color="0.88"); ax.legend(frameon=False, fontsize=8, loc="upper left")
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / f"{test[:3].lower()}.pdf", metadata={"CreationDate": None}); plt.close(fig)
    return test


def main(snapshot):
    record = json.loads((HERE / "results.json").read_text()); rows = record["results"]
    for n, h in record["data"]["sha256"].items():
        if hashlib.sha256((Path(snapshot) / n).read_bytes()).hexdigest() != h:
            raise SystemExit(f"{n} is not the file used for results.json")
    for test, row in rows.items():
        table(test, row)
    z = inputs(V1.load(Path(snapshot))); order = ("C33", "C32", "C54", "C51")   # slowest first
    jobs = [(t, z, rows[t]["all"]) for t in sorted(rows, key=lambda t: order.index(t[:3]) if t[:3] in order else 9)]
    with ProcessPoolExecutor(4) as pool:
        for test in pool.map(figure, jobs):
            print(test, "matches results.json", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
