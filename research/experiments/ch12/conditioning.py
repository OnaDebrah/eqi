"""Fixed-dimension follow-up to the chapter's planted-optimum experiment."""
import csv
import json
from pathlib import Path

import numpy as np
from evoquant.optimization import simplex_quadratic

ROOT = Path(__file__).resolve().parent


def run():
    n = 128
    optimum = np.zeros(n)
    optimum[::2] = 2/n
    original = json.loads((ROOT / "results.json").read_text())["continuous"]
    rows = []
    for ratio in (1, 10, 100, 1000):
        curvature = np.geomspace(1, ratio, n)
        reward = curvature*optimum - .1*(optimum == 0)
        for method in ("projected", "admm"):
            w, history = simplex_quadratic(curvature, reward, method)
            steps = len(history) - 1
            error = w-optimum
            excess = .5 * curvature @ (error**2) + .1*w[1::2].sum()
            gradient = curvature*w-reward
            gap = gradient @ w - gradient.min()
            assert abs(w.sum()-1) < 1e-12 and w.min() >= 0
            assert -1e-13 <= excess <= gap+1e-12
            assert abs(gap-history[-1]) < 1e-12
            if ratio == 10:
                baseline = next(x for x in original if x["n"] == n and x["method"] == method)
                assert baseline["iterations"] == steps
            rows.append(dict(ratio=ratio, method=method, updates=steps,
                             certified=bool(gap <= 1e-8), gap=gap, excess=excess,
                             weight_error=np.max(np.abs(error))))
    with (ROOT / "conditioning.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    lines = [r"\begin{center}\small\begin{tabular}{rlrrrr}\toprule",
             r"$L/m$ & Method & Updates & Gap & Excess & Weight error\\\midrule"]
    for row in rows:
        def scientific(x):
            if x == 0:
                return "0"
            mantissa, power = f"{x:.2e}".split("e")
            return "$"+mantissa+r"\,10^{"+str(int(power))+"}$"
        lines.append(" & ".join([str(row["ratio"]),row["method"].upper() if row["method"]=="admm" else "Projected",
                                 str(row["updates"]),*(scientific(row[k]) for k in ("gap","excess","weight_error"))])+r"\\")
    lines.append(r"\bottomrule\end{tabular}\end{center}")
    (ROOT / "conditioning-table.tex").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    run()
