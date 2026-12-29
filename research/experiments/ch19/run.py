"""Generate C19-GBM-01 and C19-BRIDGE-01 from fixed synthetic protocols."""
from pathlib import Path
from datetime import datetime,timezone
import csv,hashlib,json,platform,subprocess,sys
import numpy as np
import scipy
from scipy.stats import norm,kurtosis
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evoquant.stochastic.gbm import fit_log_increments,log_path,lower_bridge_probability
from evoquant.provenance import git
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
NAMES=["One-year GBM","Ten-year training","Weekly observations","Irregular observations",
       "Independent volatility mixture","Persistent volatility","Compensated jumps","Volatility break"]
rows=[];quantiles={}
levels=np.linspace(.01,.99,99)
for cell,name in enumerate(NAMES):
    quantiles[cell]=[]
    for rep in range(80):
        seed=19000+100*cell+rep;rng=np.random.default_rng(seed)
        train=2520 if cell==1 else (52 if cell==2 else 252)
        test=52 if cell==2 else 252
        dt_train=np.full(train,1/(52 if cell==2 else 252))
        dt_test=np.full(test,1/(52 if cell==2 else 252))
        if cell==3:
            dt_train=rng.uniform(.5,1.5,train);dt_train/=dt_train.sum()
            dt_test=rng.uniform(.5,1.5,test);dt_test/=dt_test.sum()
        dt=np.r_[dt_train,dt_test];size=len(dt)
        if cell==4: sig=np.where(rng.random(size)<.2,.4,.1)
        elif cell==5:
            state=rng.random()<.2;states=[]
            for j in range(1000+size):
                state=(rng.random()>=.05) if state else (rng.random()<.0125)
                if j>=1000:states.append(state)
            sig=np.where(states,.4,.1)
        elif cell==7:sig=np.r_[np.full(train,.2),np.full(test,.4)]
        else:sig=np.full(size,.2)
        if cell==6:
            count=rng.poisson(3*dt)
            jumps=count*(-.06)+np.sqrt(count)*.08*rng.normal(size=size)
            kappa=np.expm1(-.06+.5*.08**2)
            y=(.08-.5*.1**2-3*kappa)*dt+.1*np.sqrt(dt)*rng.normal(size=size)+jumps
        else:y=(.08-.5*sig**2)*dt+sig*np.sqrt(dt)*rng.normal(size=size)
        mu,sigma,b=fit_log_increments(y[:train],dt_train)
        z=(y[train:]-b*dt_test)/(sigma*np.sqrt(dt_test))
        squared=z*z
        row=dict(cell=cell+1,name=name,replication=rep,seed=seed,
                 mu_pct=100*mu,sigma_pct=100*sigma,
                 coverage_pct=100*np.mean(np.abs(z)<=norm.ppf(.975)),
                 tail_pct=100*np.mean(z<norm.ppf(.01)),
                 excess_kurtosis=float(kurtosis(z,fisher=True,bias=True)),
                 squared_acf=float(np.corrcoef(squared[:-1],squared[1:])[0,1]))
        rows.append(row);quantiles[cell].append(np.quantile(z,levels))
with (OUT/"replications.csv").open("w") as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def summary(x):return float(np.mean(x)),float(np.std(x,ddof=1)/np.sqrt(len(x)))
labels={"mu_pct":"Fitted drift (annual percent)","sigma_pct":"Fitted volatility (annual percent)",
        "coverage_pct":r"95\% interval coverage (percent)","tail_pct":r"Lower 1\% breaches (percent)",
        "excess_kurtosis":"Test excess kurtosis","squared_acf":"Lag-one squared-increment correlation"}
for cell,name in enumerate(NAMES):
    subset=[r for r in rows if r["cell"]==cell+1]
    tex=[r"\subsection{"+name+"}",r"\begin{center}\small",
         r"\begin{tabular}{lrr}\toprule","Diagnostic & Mean & MC standard error"+r"\\\midrule"]
    for field,label in labels.items():
        m,se=summary([r[field] for r in subset])
        tex.append("%s & %.3f & %.3f"%(label,m,se)+r"\\")
    tex += [r"\bottomrule\end{tabular}\end{center}",
            r"\noindent Each entry summarizes 80 independently seeded panels. Parameters are fitted only to training data; diagnostics use the subsequent held-out block. These are plug-in intervals, without parameter-uncertainty correction."]
    qs=np.array(quantiles[cell]);x=norm.ppf(levels)
    fig,ax=plt.subplots(figsize=(6,2.6))
    ax.fill_between(x,np.quantile(qs,.05,axis=0),np.quantile(qs,.95,axis=0),
                    color="#b4cde0",label="5th--95th panel quantiles")
    ax.plot(x,np.median(qs,axis=0),color="#1f526e",label="Median panel")
    ax.plot(x,x,"k--",label="Standard normal reference")
    ax.set_xlabel("Standard normal quantile")
    ax.set_ylabel("Standardized test log increment")
    ax.set_title(name+" | synthetic observations")
    ax.legend(fontsize=7);ax.grid(alpha=.2);fig.tight_layout()
    fig.savefig(OUT/f"cell{cell+1}.pdf",metadata={"CreationDate":None,"ModDate":None});plt.close(fig)
    tex += [r"\begin{center}\includegraphics[width=.94\textwidth]{../research/experiments/ch19/cell"+
            str(cell+1)+r".pdf}\end{center}",
            r"\noindent Quantile comparison uses training-fitted centering and scaling. Shading describes pointwise dispersion across simulated panels; it is not a simultaneous confidence band."]
    (OUT/f"cell{cell+1}.tex").write_text("\n".join(tex)+"\n")

bridge_rows=[];grids=[4,12,84,252]
for batch in range(80):
    seed=199000+batch;rng=np.random.default_rng(seed)
    logs=log_path(100,.08,.30,np.linspace(0,1,253),rng.normal(size=(1024,252)))
    for steps in grids:
        coarse=logs[:,::252//steps]
        endpoint=np.any(coarse<=np.log(80),axis=1)
        probabilities=lower_bridge_probability(coarse[:,:-1],coarse[:,1:],np.log(80),.30,1/steps)
        conditional=1-np.prod(1-probabilities,axis=1)
        assert np.all(conditional>=endpoint-1e-14)
        bridge_rows.append(dict(batch=batch,seed=seed,steps=steps,
            endpoint=float(endpoint.mean()),bridge=float(conditional.mean()),
            paired_difference=float((conditional-endpoint).mean())))
with (OUT/"bridge_batches.csv").open("w") as f:
    writer=csv.DictWriter(f,fieldnames=list(bridge_rows[0]));writer.writeheader();writer.writerows(bridge_rows)
a=np.log(.8);b=.08-.5*.3**2
analytic=float(norm.cdf((a-b)/.3)+np.exp(2*b*a/.3**2)*norm.cdf((a+b)/.3))
tex=[r"\begin{center}\small",r"\begin{tabular}{rrrr}\toprule",
     r"Intervals & Endpoint & Bridge & Paired increment\\\midrule"]
for steps in grids:
    subset=[r for r in bridge_rows if r["steps"]==steps]
    cells=[]
    for field in ("endpoint","bridge","paired_difference"):
        m,se=summary([r[field] for r in subset]);cells.append(f"{m:.5f} ({se:.5f})")
    tex.append(str(steps)+" & "+" & ".join(cells)+r"\\")
tex += [r"\bottomrule\end{tabular}\end{center}",
        r"\noindent Continuous analytic crossing probability: "+"%.6f"%analytic+
        r". Entries are probabilities (Monte Carlo standard errors) across 80 independent batches of 1,024 shared paths. The final column is bridge minus endpoint, paired within each batch."]
(OUT/"bridge.tex").write_text("\n".join(tex)+"\n")
fig,ax=plt.subplots(figsize=(6,2.5))
for field,label,marker in [("endpoint","Grid endpoints","o"),("bridge","Conditional bridges","s")]:
    means=[];errors=[]
    for steps in grids:
        m,se=summary([r[field] for r in bridge_rows if r["steps"]==steps]);means.append(m);errors.append(2*se)
    ax.errorbar(grids,means,yerr=errors,label=label,marker=marker,capsize=3)
ax.axhline(analytic,color="black",linestyle="--",label="Continuous analytic")
ax.set_xscale("log");ax.set_xlabel("Monitoring intervals in one year")
ax.set_ylabel("Lower-barrier crossing probability");ax.legend(fontsize=7);ax.grid(alpha=.2);fig.tight_layout()
fig.savefig(OUT/"bridge.pdf",metadata={"CreationDate":None,"ModDate":None});plt.close(fig)
inputs=[OUT/"run.py",OUT/"protocol.md",ROOT/"evoquant/python/evoquant/stochastic/gbm.py"]
outputs=[OUT/"replications.csv",OUT/"bridge_batches.csv"]+list(OUT.glob("*.tex"))+list(OUT.glob("*.pdf"))
manifest=dict(experiments=["C19-GBM-01","C19-BRIDGE-01"],
    generated_utc=datetime.now(timezone.utc).isoformat(),python=sys.version,numpy=np.__version__,
    scipy=scipy.__version__,matplotlib=matplotlib.__version__,platform=platform.platform(),
    processor=platform.processor(),git_head=git("rev-parse", "HEAD"),
    working_tree="Uncommitted development; input hashes identify executed sources",
    command="PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch19/run.py",
    analytic_barrier_probability=analytic,
    sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs+outputs})
(OUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
print("Wrote 640 calibration panels and 320 batch/grid records from 81920 shared barrier paths")
