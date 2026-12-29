"""Draw ten book charts from recorded results. Nothing is recalculated.

    python scripts/recorded_charts.py

Estimates are drawn as points with their recorded intervals on a labelled axis, so the axis
need not start at zero. Bars are used only where they start at zero. Each file is written as
research/experiments/chNN/recorded_<name>.tex; the experiment scripts and their own figure
files are left alone.
"""
import csv, json, math
from pathlib import Path

EXP = Path(__file__).resolve().parents[1] / "research/experiments"
BLUE, ORANGE, GREEN = "{rgb,255:red,0;green,114;blue,178}", "{rgb,255:red,200;green,90;blue,0}", "{rgb,255:red,0;green,120;blue,90}"
STYLES = [(BLUE, "*"), (ORANGE, "square*"), (GREEN, "triangle*")]
load = lambda p: json.loads((EXP / p).read_text())


def chart(path, options, body):
    base = "width=.88\\linewidth,height=5.6cm,axis lines=left,ymajorgrids,grid style={black!12},tick align=outside," \
           "scaled y ticks=false,label style={font=\\small},tick label style={font=\\small},legend style={draw=none,font=\\small}"
    (EXP / path).write_text("% Written by scripts/recorded_charts.py from recorded results.\n\\begin{tikzpicture}\n\\begin{axis}["
                            + base + "," + options + "]\n" + "\n".join(body) + "\n\\end{axis}\n\\end{tikzpicture}\n")


def series(points, style, shift=0.0, line=False, legend=None):
    """points: (x, value, low, high)"""
    colour, mark = STYLES[style]; pts = " ".join(f"({x + shift:g},{v:.6g}) +- (0,{h - v:.6g}) -= (0,{v - l:.6g})".replace("+- (0,", "+= (0,") for x, v, l, h in points)
    out = [f"\\addplot[{'thick' if line else 'only marks'},color={colour},mark={mark},mark size=2.4pt,error bars/.cd,y dir=both,y explicit,"
           f"error bar style={{line width=.8pt}}] coordinates {{{pts}}};"]
    return out + ([f"\\addlegendentry{{{legend}}}"] if legend else [])


def categories(labels, n=None):
    n = len(labels); return f"xmin=.4,xmax={n + .6:g},xtick={{{','.join(str(i + 1) for i in range(n))}}},xticklabels={{{','.join('{' + l + '}' for l in labels)}}},xticklabel style={{align=center}}"


def reference(y, n, text=None):
    return [f"\\addplot[black!65,dashed,forget plot] coordinates {{(.4,{y}) ({n + .6:g},{y})}}" + (f" node[pos=.62,above,font=\\footnotesize]{{{text}}}" if text else "") + ";"]


def intervals(path, labels, rows, ylabel, yrange, extra=()):
    chart(path, f"{categories(labels)},ylabel={{{ylabel}}},{yrange}", [*extra, *series([(i + 1, *r) for i, r in enumerate(rows)], 0)])


def main():
    e = load("ch64/results.json")["estimators"]; pick = lambda d: (d["mean"], d["interval_2_5"], d["interval_97_5"])
    intervals("ch64/recorded_estimates.tex", ["Unadjusted", "Adjusted", "Randomized"],
              [pick(e[k]) for k in ("observational_unadjusted", "observational_adjusted_for_U", "randomized_unadjusted")], "Estimated effect", "ymin=1.2,ymax=2.5", reference(1.5, 3, "true ATE = 1.5"))
    m = load("ch65/results.json")["methods"]
    intervals("ch65/recorded_utility.tex", ["Random", "Greedy", "Planner"], [pick(m[k]["holdout_utility"]) for k in ("random", "greedy_mutation", "tool_planner")], "Selected utility", "ymin=.4,ymax=1.05")
    m = load("ch68/results.json")["methods"]
    intervals("ch68/recorded_scores.tex", ["Grid", "Random", "Evolutionary", "GP-EI"], [(m[k]["locked_score"]["mean"], *m[k]["locked_score"]["ci95"]) for k in ("grid", "random", "evolutionary", "gp_ei")], "Locked score", "ymin=.9,ymax=1.12")
    for ch, keys, labels, rng in (("ch69", ("equal_weight", "inverse_volatility", "risk_parity", "adaptive_ewma"), ["Equal\\\\weight", "Inverse\\\\volatility", "Risk\\\\parity", "Adaptive\\\\EWMA"], "ymin=0,ymax=8"),
                                  ("ch72", ("static_equal", "constrained_mean_variance", "ewma_adaptive", "bounded_autonomous"), ["Static\\\\equal", "Mean--\\\\variance", "Adaptive\\\\EWMA", "Bounded\\\\selector"], "ymin=3.4,ymax=5")):
        m = load(f"{ch}/results.json")["methods"]; assert len(m) == 4, list(m); keys = [k if k in m else list(m)[i] for i, k in enumerate(keys)]
        ce = [m[k]["certainty_equivalent"] for k in keys]; print(ch, keys)
        intervals(f"{ch}/recorded_ce.tex", labels, [(100 * c["mean"], 100 * c["ci95"][0], 100 * c["ci95"][1]) for c in ce], "Annualized CE (\\%)", rng)
    r = load("ch52/results.json"); s, n = r["summary"], r["replications"]; body = reference(.5, 4)
    for j, (k, name) in enumerate((("linear", "Linear kernel"), ("rbf", "RBF kernel"))):
        rows = [s[c][f"{k}_test_balanced_accuracy"] for c in ("p6_stationary", "p6_shifted", "p32_stationary", "p32_shifted")]
        body += series([(i + 1, d["mean"], d["mean"] - 1.96 * d["sd"] / math.sqrt(n), d["mean"] + 1.96 * d["sd"] / math.sqrt(n)) for i, d in enumerate(rows)], j, (-.1, .1)[j], legend=name)
    chart("ch52/recorded_kernels.tex", categories(["$p=6$\\\\stationary", "$p=6$\\\\shifted", "$p=32$\\\\stationary", "$p=32$\\\\shifted"]) + ",ylabel={Test balanced accuracy},ymin=.3,ymax=.8,legend pos=north east,legend columns=2", body)
    h = load("ch52/market/market_metrics.json")["holdout"]; v = [h[k]["balanced_accuracy"] for k in ("Linear SVM", "RFF-RBF SVM")]
    chart("ch52/recorded_holdout.tex", categories(["Linear SVM", "RFF-RBF SVM"]) + ",ylabel={Balanced accuracy},ymin=.4,ymax=.6,ytick={.4,.45,.5,.55,.6},height=4.6cm",
          reference(.5, 2, "balanced reference") + series([(i + 1, x, x, x) for i, x in enumerate(v)], 0))
    rows = [{k: float(x) for k, x in q.items()} for q in csv.DictReader((EXP / "ch41/summary.csv").open())]; body = ["\\addplot[black!65,dashed,forget plot] coordinates {(-1,0) (21,0)};"]
    for j, depth in enumerate((1, 5, 20)):
        body += series([(q["latency_ms"], q["mean_net_pnl"], q["ci_low"], q["ci_high"]) for q in rows if q["depth"] == depth], j, line=True, legend=f"Depth {depth}")
    x = "xmin=-1,xmax=21,xtick={0,5,10,15,20},xlabel={Latency (ms)}"
    chart("ch41/recorded_pnl.tex", x + ",ylabel={Net P\\&L},ymin=-.05,ymax=.9,legend pos=north east", body)
    ratio = {d: [round(q["mean_forecast_mse"] / q["mean_zero_forecast_mse"], 10) for q in rows if q["depth"] == d] for d in (1, 5, 20)}; assert ratio[1] == ratio[5] == ratio[20]
    chart("ch41/recorded_forecast_error.tex", x + ",ylabel={MSE ratio},ymin=.9,ymax=1.02,ytick={.9,.92,.94,.96,.98,1},yticklabel style={/pgf/number format/.cd,fixed,fixed zerofill,precision=2},height=4.8cm",
          ["\\addplot[black!65,dashed,forget plot] coordinates {(-1,1) (21,1)};"] + series([(t, y, y, y) for t, y in zip((0, 5, 20), ratio[1])], 0, line=True))
    f = load("ch70/fault_metrics.json"); names = list(f); body = ["\\addplot[black,forget plot,sharp plot,no marks] coordinates {(.4,0) (6.6,0)};"]
    for key, colour, name in (("gap_off", "black!45", "No controls"), ("gap_on", BLUE, "All controls")):
        body += [f"\\addplot[ybar,bar width=9pt,bar shift={'-5' if key == 'gap_off' else '5'}pt,draw=none,fill={colour},area legend] coordinates {{" + " ".join(f"({i + 1},{f[k][key]:.4g})" for i, k in enumerate(names)) + "};", f"\\addlegendentry{{{name}}}"]
    chart("ch70/recorded_fault.tex", categories([k.replace(" ", "\\\\") for k in names]) + ",ylabel={Loss against a clean day (US\\$)},ymin=-120,ymax=300,ytick={-100,0,100,200,300},legend pos=north west", body)


if __name__ == "__main__":
    main()
