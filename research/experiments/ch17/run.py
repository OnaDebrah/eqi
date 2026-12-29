"""Generate C17-MULTI-01 diagnostics. Run from repository root."""
from pathlib import Path
import csv
from datetime import datetime, timezone
import hashlib
import json
import platform
import subprocess
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evoquant.factors import factor_fit
from evoquant.multifactor import attributed_returns
from evoquant.provenance import git

OUT = Path(__file__).resolve().parent
MODELS = {"CAPM":[0], "FF3":[0,1,2], "C4":[0,1,2,3],
          "FF5":[0,1,2,4,5], "SIX":[0,1,2,3,4,5]}
CELLS = [
    ("Three-factor truth", [0,1,2], 240),
    ("Momentum truth", [0,1,2,3], 240),
    ("Five-factor truth", [0,1,2,4,5], 240),
    ("Six-factor truth", list(range(6)), 240),
    ("Short training", list(range(6)), 60),
    ("Near collinearity", list(range(6)), 240),
    ("Exposure shift", list(range(6)), 240),
    ("Zero premiums", list(range(6)), 240),
]
theta = np.arange(24)*2*np.pi/24
base = np.column_stack([1+.2*np.cos(theta)] +
    [.6*np.sin((j+1)*theta)+.2*np.cos(j*theta) for j in range(1,6)])
rows = []
for cell, (name, active, train) in enumerate(CELLS):
    for rep in range(60):
        seed = 17000+100*cell+rep
        rng = np.random.default_rng(seed)
        mu = np.array([.5,.2,.3,.4,.25,.2]) if cell != 7 else np.zeros(6)
        f = mu + rng.normal(size=(train+240,6))*[4,2,2,3,2,2]
        if cell == 5:
            f[:,4] = .98*f[:,2]+.02*f[:,4]
            mu[4] = .98*mu[2]+.02*mu[4]
        b = base.copy()
        b[:, [j for j in range(6) if j not in active]] = 0
        test_b = b.copy()
        if cell == 6:
            test_b[:,3] += .5
        y = np.vstack([f[:train]@b.T, f[train:]@test_b.T])
        y += rng.normal(size=y.shape)*2
        for model, cols in MODELS.items():
            a, bhat, residual = factor_fit(f[:train,cols], y[:train])
            prediction = attributed_returns(a, bhat, f[train:,cols])
            mean_est = bhat@f[:train,cols].mean(axis=0)
            rows.append(dict(cell=cell+1, name=name, replication=rep, seed=seed,
                model=model, train_rmse=np.sqrt(np.mean(residual**2)),
                test_rmse=np.sqrt(np.mean((y[train:]-prediction)**2)),
                alpha_rms=np.sqrt(np.mean(a*a)),
                mean_rmse=np.sqrt(np.mean((mean_est-test_b@mu)**2))))
with (OUT/"replications.csv").open("w") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

def summary(vals):
    return float(np.mean(vals)), float(np.std(vals,ddof=1)/np.sqrt(len(vals)))

for cell, (name, _, _) in enumerate(CELLS, 1):
    tex = [r"\subsection{"+name+"}", r"\begin{center}\small",
            r"\begin{tabular}{lrrrr}\toprule",
            r"Model & Train RMSE & Test RMSE & Mean RMSE & Alpha RMS\\\midrule"]
    for model in MODELS:
        subset = [r for r in rows if r["cell"]==cell and r["model"]==model]
        fields = [summary([r[k] for r in subset])
                  for k in ("train_rmse","test_rmse","mean_rmse","alpha_rms")]
        tex += [model+" & "+" & ".join(f"{m:.3f} ({s:.3f})" for m,s in fields)+r"\\"]
    tex += [r"\bottomrule\end{tabular}\end{center}",
            r"\noindent Entries are means (Monte Carlo standard errors) across 60 independent simulations; units are monthly percentage points."]
    ff3 = np.array([r["test_rmse"] for r in rows if r["cell"]==cell and r["model"]=="FF3"])
    contrasts = []
    for model in ("C4","FF5","SIX"):
        v = np.array([r["test_rmse"] for r in rows if r["cell"]==cell and r["model"]==model])
        m,s = summary(v-ff3)
        contrasts.append("%s: $%.4f$ ($%.4f$)" % (model,m,s))
    tex += [r"\par Paired test-RMSE differences against FF3 (standard errors): "+
            "; ".join(contrasts)+". Negative differences favor the named model."]
    fig, ax = plt.subplots(figsize=(6,2.4))
    ax.boxplot([[r["test_rmse"] for r in rows if r["cell"]==cell and r["model"]==m]
                for m in MODELS], tick_labels=list(MODELS), showfliers=True)
    ax.set_ylabel("Test RMSE (percentage points)")
    ax.set_title(name+" | synthetic monthly observations")
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT/f"cell{cell}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    tex += [r"\begin{center}\includegraphics[width=.94\textwidth]{../research/experiments/ch17/cell"+
            str(cell)+r".pdf}\end{center}",
            r"\noindent Boxes show the interquartile range and median across replications; whiskers extend to observations within 1.5 interquartile ranges. Dots show more extreme replications."]
    (OUT/f"cell{cell}.tex").write_text("\n".join(tex)+"\n")
inputs = [OUT/"run.py", OUT/"protocol.md",
          Path("evoquant/python/evoquant/factors.py"),
          Path("evoquant/python/evoquant/multifactor.py")]
outputs = [OUT/"replications.csv"]+list(OUT.glob("cell*.pdf"))+list(OUT.glob("cell*.tex"))
manifest = dict(experiment="C17-MULTI-01",
                generated_utc=datetime.now(timezone.utc).isoformat(),
                processor=platform.processor(), python=sys.version, numpy=np.__version__,
                matplotlib=matplotlib.__version__, platform=platform.platform(),
                command="PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch17/run.py",
                git_head=git("rev-parse", "HEAD"),
                working_tree="Uncommitted development; input hashes identify executed sources",
                sha256={str(p.resolve().relative_to(OUT.parents[2])):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs+outputs})
(OUT/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
print(f"Wrote {len(rows)} fitted-model records across 480 independent replications")
