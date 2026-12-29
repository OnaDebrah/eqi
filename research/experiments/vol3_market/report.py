"""Book tables and figures for the Volume III market tests.

    PYTHONPATH=evoquant/python .venv/bin/python research/experiments/vol3_market/report.py paths <snapshot>
    PYTHONPATH=evoquant/python .venv/bin/python research/experiments/vol3_market/report.py draw

`paths` refits every model (over half an hour), requires each path to reproduce the statistics in
results.json, and keeps the monthly returns in the ignored datasets/private/. `draw` is quick.
"""
import hashlib, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; CACHE = HERE.parents[2] / "datasets/private/vol3_market_paths.npz"
BLUE, ORANGE = "#0072B2", "#E69F00"
NAMES = {"C55": ("Network long--short", None), "C56": ("LSTM long--short", None), "C57": ("Attention long--short", None),
         "C58": ("With neighbors", "Ridge alone"), "C59": ("Q-learning", "US market"), "C60": ("Neural policy", "Equal weight"),
         "C63": ("Formula search", None), "C69": ("Adaptive shares", "Equal shares"), "C72": ("Selector", "Equal shares")}
pct = lambda x: f"{x * 100:.1f}".replace("-", "$-$")
num = lambda x: f"{x:.2f}".replace("-", "$-$")


def path(job):
    import strategies as S
    test, z, forecast, recorded = job; d, R, bill, W, bench = S.build(test, z, forecast); warm = int(np.flatnonzero(np.isfinite(W).all(0))[0]) + 1
    x, tr = S.V2.window(W, S.V2.account(W, R, bill), warm, d.size); net = x - S.COST * tr; other, key = x, "net0"
    if bench is not None:
        bench = S.V2.blank(bench, warm - 1); bx, bt = S.V2.window(bench, S.V2.account(bench, R, bill), warm, d.size); other, key = bx - S.COST * bt, "benchmark10"
    for series, k in ((net, "net10"), (other, key)):
        s = S.V1.stats(series)
        if any(abs(s[a] - recorded[k][a]) > 1e-9 for a in ("mean", "sharpe", "max_drawdown")): raise SystemExit(f"{test}: path does not match results.json")
    return test, d[warm:], net, other


def paths(snapshot, record):
    import strategies as S
    for n, h in record["data"]["sha256"].items():
        if hashlib.sha256((Path(snapshot) / n).read_bytes()).hexdigest() != h: raise SystemExit(f"{n} is not the file used for results.json")
    z = S.V2.inputs(S.V1.load(Path(snapshot))); rows = record["results"]; out = {}
    with ProcessPoolExecutor(7) as pool:
        parts = {n: [pool.submit(S.segment, s) for s in reversed(S.segments(*S.net_inputs(n, z), z["d"], S.NETS[n]))] for n in S.NETS}
        jobs = [pool.submit(path, (n, z, None, rows[n]["all"])) for n in rows if n not in S.NETS]
        done = [path((n, z, S.join(z["R"].shape, S.FIRST, [f.result() for f in reversed(p)]), rows[n]["all"])) for n, p in parts.items()] + [j.result() for j in jobs]
    for test, d, net, other in done:
        out |= {test + "_d": d, test + "_net": net, test + "_other": other}; print(test, "matches results.json")
    np.savez(CACHE, **out)


def table(test, row):
    name, bench = NAMES[test[:3]]
    out = [r"\begin{tabular}{llrrrrr}\toprule", r"Portfolio & Window & Before costs & After costs & Sharpe & Drawdown & Traded \\\midrule"]
    for part in ("before", "main"):
        x = row[part]; w = f"{x['from'] // 100}--{x['to'] // 100}"
        for label, key, traded in ((name, "net", "traded_per_year"), (r"\quad " + str(bench), "benchmark", "benchmark_traded_per_year")):
            if key + "10" in x:
                a, b = x[key + "0"], x[key + "10"]
                out.append(f"{label} & {w} & {pct(a['mean'])} & {pct(b['mean'])} & {num(b['sharpe'])} & {pct(b['max_drawdown'])} & {x[traded]:.1f} \\\\")
    (HERE / "tables").mkdir(exist_ok=True); (HERE / "tables" / f"{test[:3].lower()}.tex").write_text("\n".join(out + [r"\bottomrule\end{tabular}", ""]))


def figure(test, start, d, net, other):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight"})
    name, bench = NAMES[test[:3]]; labels = (name, bench) if bench else ("After costs", "Before costs")
    t = d // 100 + (d % 100) / 12; t = np.concatenate([[t[0] - 1 / 12], t]); wealth = [np.concatenate([[1], np.cumprod(1 + p)]) for p in (net, other)]
    fig, ax = plt.subplots(figsize=(5.2, 2.5))
    for y, c, ls, lab in zip(wealth, (BLUE, ORANGE), ("-", "--"), labels): ax.plot(t, y, color=c, ls=ls, lw=1.2, label=lab)
    ax.axvline(start // 100 + (start % 100 - 1) / 12, color="0.35", lw=.8, ls=":"); lo, hi = min(w.min() for w in wealth), max(w.max() for w in wealth)
    ax.set_yscale("log"); steps = (1, 2, 5) if hi / lo < 60 else (1,)
    ax.yaxis.set_major_locator(FixedLocator([v for e in range(-3, 6) for v in (m * 10.0 ** e for m in steps) if lo * .7 <= v <= hi * 1.4]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: rf"\${v:,g}")); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_locator(FixedLocator([])); ax.grid(axis="y", lw=.4, color="0.88"); ax.legend(frameon=False, fontsize=8, loc="upper left")
    (HERE / "figures").mkdir(exist_ok=True); fig.savefig(HERE / "figures" / f"{test[:3].lower()}.pdf", metadata={"CreationDate": None}); plt.close(fig)


if __name__ == "__main__":
    record = json.loads((HERE / "results.json").read_text())
    if sys.argv[1] == "paths": paths(sys.argv[2], record)
    else:
        for test, row in record["results"].items(): table(test, row)
        if CACHE.exists():
            c = np.load(CACHE)
            for test, row in record["results"].items(): figure(test, row["main"]["from"], c[test + "_d"], c[test + "_net"], c[test + "_other"])
