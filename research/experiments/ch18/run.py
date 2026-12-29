"""Reproduce synthetic C18-VIEWS-01; execute from repository root."""
from pathlib import Path
from datetime import datetime, timezone
import csv, hashlib, json, platform, subprocess, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evoquant.portfolio.black_litterman import posterior, simplex_utility
from evoquant.sampling import cholesky_multivariate_normal
from evoquant.provenance import git

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
NAMES=["Baseline","Precise views","Noisy views","Biased views",
       "Displaced prior","Correlated errors","Duplicate source","Risk shift"]
METHODS=["PRIOR","HARD","BL","OVER","DIAG","EQUAL"]
vol=np.array([.20,.15,.10,.25])
sigma=np.outer(vol,vol)*(.75*np.eye(4)+.25*np.ones((4,4)))
benchmark=np.array([.4,.3,.2,.1])
pi=3*sigma@benchmark
v=.05*sigma
p_base=np.array([[1.,0,0,0],[0,1,-1,0],[0,0,1,-1]])
rows=[]
for cell,name in enumerate(NAMES):
    p=np.vstack([p_base,p_base[:1]]) if cell==6 else p_base.copy()
    d=np.diag(p@v@p.T)
    corr=np.eye(len(p))
    if cell==5: corr=.2*np.eye(len(p))+.8*np.ones((len(p),len(p)))
    if cell==6: corr[0,3]=corr[3,0]=.95
    omega=np.sqrt(np.outer(d,d))*corr
    if cell==1: omega*=.1
    if cell==2: omega*=10
    true_sigma=sigma.copy()
    if cell==7:
        scale=np.diag([1.5,.8,1.2,1.4])
        true_sigma=scale@sigma@scale
    center=pi+np.array([.03,-.02,0,.01]) if cell==4 else pi
    for rep in range(80):
        seed=18000+100*cell+rep
        rng=np.random.default_rng(seed)
        truth=cholesky_multivariate_normal(rng,center,v)
        q=p@truth+cholesky_multivariate_normal(rng,np.zeros(len(p)),omega)
        if cell==3: q+=np.array([.03,-.02,.02])
        oracle=simplex_utility(truth,true_sigma)
        oracle_u=oracle@truth-1.5*oracle@true_sigma@oracle
        # Orthogonal projection handles the deliberately contradictory duplicate.
        consistent=p@np.linalg.lstsq(p,q,rcond=None)[0]
        hard=pi+v@p.T@np.linalg.pinv(p@v@p.T)@(consistent-p@pi)
        estimates={"PRIOR":(pi,v),"HARD":(hard,None),
                   "BL":posterior(pi,v,p,q,omega),
                   "OVER":posterior(pi,v,p,q,.05*omega),
                   "DIAG":posterior(pi,v,p,q,np.diag(np.diag(omega)))}
        for method in METHODS:
            if method=="EQUAL":
                weights=np.ones(4)/4
                mean_rmse=coverage=None
            else:
                mean,cov=estimates[method]
                weights=simplex_utility(mean,sigma)
                mean_rmse=float(100*np.sqrt(np.mean((mean-truth)**2)))
                coverage=(float(np.mean(np.abs(mean-truth)<=1.959963984540054*
                           np.sqrt(np.diag(cov)))) if cov is not None else None)
            utility=weights@truth-1.5*weights@true_sigma@weights
            gradient=3*sigma@weights-(estimates[method][0] if method!="EQUAL" else 0)
            gap=float(gradient@weights-gradient.min()) if method!="EQUAL" else None
            if gap is not None and gap>1e-10: raise RuntimeError("allocation KKT failure")
            regret=float(10000*(oracle_u-utility))
            if regret < -1e-8: raise RuntimeError("negative oracle regret")
            rows.append(dict(cell=cell+1,name=name,replication=rep,seed=seed,method=method,
                             mean_rmse_pp=mean_rmse,regret_bp=regret,
                             reallocation_pct=float(100*np.abs(weights-benchmark).sum()),
                             coverage=coverage,kkt_gap=gap,
                             w0=weights[0],w1=weights[1],w2=weights[2],w3=weights[3]))
with (OUT/"replications.csv").open("w") as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def summarize(values):
    return float(np.mean(values)),float(np.std(values,ddof=1)/np.sqrt(len(values)))

for cell,name in enumerate(NAMES,1):
    tex=[r"\subsection{"+name+"}",r"\begin{center}\footnotesize",
         r"\setlength{\tabcolsep}{4pt}\begin{tabular}{lrrrr}\toprule",
         r"Method & Mean error & Regret & Reallocation & Coverage\\\midrule"]
    for method in METHODS:
        selected=[r for r in rows if r["cell"]==cell and r["method"]==method]
        values=[]
        for field in ("mean_rmse_pp","regret_bp","reallocation_pct","coverage"):
            if selected[0][field] is None: values.append("---")
            else:
                m,se=summarize([r[field] for r in selected])
                values.append(f"{m:.2f} ({se:.2f})" if field!="coverage" else f"{m:.3f} ({se:.3f})")
        tex.append(method+" & "+" & ".join(values)+r"\\")
    tex += [r"\bottomrule\end{tabular}\end{center}",
            r"\noindent Means (Monte Carlo standard errors) across 80 independent replications. Mean error is annual percentage points; regret is annual utility basis points; reallocation is percent of equity traded at one decision. Coverage is the fraction of true asset means inside marginal 95\% intervals."]
    base=np.array([r["regret_bp"] for r in rows if r["cell"]==cell and r["method"]=="PRIOR"])
    comparisons=[]
    for method in ("BL","OVER","DIAG"):
        loss=np.array([r["regret_bp"] for r in rows if r["cell"]==cell and r["method"]==method])
        m,se=summarize(loss-base)
        comparisons.append("%s: $%.2f$ ($%.2f$)"%(method,m,se))
    tex += [r"\par Paired regret differences relative to PRIOR (standard errors), in basis points: "+
            "; ".join(comparisons)+". Negative differences favor the named method."]
    fig,ax=plt.subplots(figsize=(6,2.4))
    ax.boxplot([[r["regret_bp"] for r in rows if r["cell"]==cell and r["method"]==method]
                for method in METHODS],tick_labels=METHODS)
    ax.set_ylabel("Oracle regret (utility basis points)")
    ax.set_title(name+" | synthetic annual moments")
    ax.grid(axis="y",alpha=.2);fig.tight_layout()
    fig.savefig(OUT/f"cell{cell}.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)
    tex += [r"\begin{center}\includegraphics[width=.94\textwidth]{../research/experiments/ch18/cell"+
            str(cell)+r".pdf}\end{center}",
            r"\noindent Boxes show median and interquartile range; whiskers extend to observations within 1.5 interquartile ranges. Dots identify more extreme replications."]
    (OUT/f"cell{cell}.tex").write_text("\n".join(tex)+"\n")
inputs=[OUT/"run.py",OUT/"protocol.md",ROOT/"evoquant/python/evoquant/portfolio/black_litterman.py"]
outputs=[OUT/"replications.csv"]+list(OUT.glob("cell*.tex"))+list(OUT.glob("cell*.pdf"))
manifest=dict(experiment="C18-VIEWS-01",generated_utc=datetime.now(timezone.utc).isoformat(),
    python=sys.version,numpy=np.__version__,matplotlib=matplotlib.__version__,
    platform=platform.platform(),processor=platform.processor(),
    git_head=git("rev-parse", "HEAD"),
    working_tree="Uncommitted development; input hashes identify executed sources",
    command="PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch18/run.py",
    sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs+outputs})
(OUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
print(f"Wrote {len(rows)} allocations from 640 independently seeded panels")
