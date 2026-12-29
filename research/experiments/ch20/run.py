"""Reproduce synthetic C20-HEDGE-01 and deterministic C20-NUM-01."""
from pathlib import Path
from datetime import datetime,timezone
import csv,hashlib,json,platform,subprocess,sys
import numpy as np
import scipy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evoquant.pricing.black_scholes import price,greeks,implied_vol,fd_call,hedge_call
from evoquant.provenance import git
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
NAMES=["Correct diffusion","One-basis-point cost","Ten-basis-point cost",
       "Volatility underestimated","Volatility overestimated","Higher physical drift",
       "Compensated jumps","Short expiry with costs"]
GRIDS=[4,12,84,252];rows=[]
for cell,name in enumerate(NAMES):
    horizon=1/12 if cell==7 else 1.
    true_vol=.3 if cell==3 else (.15 if cell in (4,6) else .2)
    drift=.15 if cell==5 else .08
    cost=.001 if cell==2 else (.0001 if cell in (1,7) else 0.)
    times=np.linspace(0,horizon,253);dt=horizon/252
    for batch in range(60):
        seed=20000+100*cell+batch;rng=np.random.default_rng(seed)
        y=(drift-.5*true_vol**2)*dt+true_vol*np.sqrt(dt)*rng.normal(size=(512,252))
        if cell==6:
            count=rng.poisson(2*dt,size=y.shape)
            jump=count*(-.08)+np.sqrt(count)*.1*rng.normal(size=y.shape)
            y+=jump-2*np.expm1(-.08+.5*.1**2)*dt
        paths=100*np.exp(np.column_stack([np.zeros(512),np.cumsum(y,axis=1)]))
        for steps in GRIDS:
            stride=252//steps
            result=hedge_call(paths[:,::stride],times[::stride],100,.2,.03,cost)
            if np.any(result["cost"]<0):raise RuntimeError("negative cost")
            np.testing.assert_allclose(result["gross"]-result["net"],result["cost"],atol=1e-12)
            rows.append(dict(cell=cell+1,name=name,batch=batch,seed=seed,steps=steps,
                gross_mean=float(result["gross"].mean()),net_mean=float(result["net"].mean()),
                net_sd=float(result["net"].std(ddof=1)),
                net_rmse=float(np.sqrt(np.mean(result["net"]**2))),
                mean_cost=float(result["cost"].mean()),
                traded_notional_pct=float(result["notional"].mean()),
                tail5=float(np.quantile(result["net"],.05))))
def write_csv(name,data):
    with (OUT/name).open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
def summary(x):return float(np.mean(x)),float(np.std(x,ddof=1)/np.sqrt(len(x)))
write_csv("hedge_batches.csv",rows)
for cell,name in enumerate(NAMES,1):
    tex=[r"\subsection{"+name+"}",r"\begin{center}\footnotesize",
         r"\setlength{\tabcolsep}{4pt}\begin{tabular}{rrrrr}\toprule",
         r"Intervals & Mean net & Net RMSE & Financed cost & Tail diagnostic\\\midrule"]
    for steps in GRIDS:
        group=[r for r in rows if r["cell"]==cell and r["steps"]==steps]
        fields=[]
        for key in ("net_mean","net_rmse","mean_cost","tail5"):
            m,se=summary([r[key] for r in group]);fields.append(f"{m:.3f} ({se:.3f})")
        tex.append(str(steps)+" & "+" & ".join(fields)+r"\\")
    tex += [r"\bottomrule\end{tabular}\end{center}",
            r"\noindent Entries are averages (Monte Carlo standard errors) of 60 independent batch summaries, each using 512 paths. Units are terminal currency per call on one share. The tail diagnostic is the average batch fifth percentile, not a pooled value-at-risk estimate."]
    coarse=np.array([r["net_rmse"] for r in rows if r["cell"]==cell and r["steps"]==4])
    fine=np.array([r["net_rmse"] for r in rows if r["cell"]==cell and r["steps"]==252])
    m,se=summary(fine-coarse)
    tex.append(r"\par Paired 252-minus-4 interval change in batch net RMSE: "+"%.4f (MC standard error %.4f)."%(m,se))
    fig,ax=plt.subplots(figsize=(6,2.4))
    for key,label,marker in [("net_rmse","Net RMSE","o"),("mean_cost","Financed costs","s")]:
        values=[];errors=[]
        for steps in GRIDS:
            m,se=summary([r[key] for r in rows if r["cell"]==cell and r["steps"]==steps])
            values.append(m);errors.append(2*se)
        ax.errorbar(GRIDS,values,yerr=errors,label=label,marker=marker,capsize=3)
    ax.set_xscale("log");ax.set_xlabel("Hedge intervals over contract life")
    ax.set_ylabel("Terminal currency per option")
    ax.set_title(name+" | synthetic short-call hedge");ax.legend(fontsize=7)
    ax.grid(alpha=.2);fig.tight_layout()
    fig.savefig(OUT/f"cell{cell}.pdf",metadata={"CreationDate":None,"ModDate":None});plt.close(fig)
    tex += [r"\begin{center}\includegraphics[width=.94\textwidth]{../research/experiments/ch20/cell"+str(cell)+r".pdf}\end{center}",
            r"\noindent Error bars show two Monte Carlo standard errors of the batch mean. Comparisons across resolutions share the same underlying paths."]
    (OUT/f"cell{cell}.tex").write_text("\n".join(tex)+"\n")

pde=[];exact=float(price(100,100,.2,1,.03))
for cells,steps in zip([64,128,256,512],[64,256,1024,4096]):
    approx=fd_call(100,100,.2,1,.03,cells=cells,steps=steps)
    pde.append(dict(cells=cells,steps=steps,s_max=400,price=approx,closed_form=exact,error=approx-exact))
write_csv("pde.csv",pde)
tex=[r"\begin{center}\small\begin{tabular}{rrrr}\toprule",
     r"Stock cells & Time steps & PDE price & Signed error\\\midrule"]
for r in pde:tex.append("%d & %d & %.8f & %.8f"%(r["cells"],r["steps"],r["price"],r["error"])+r"\\")
tex += [r"\bottomrule\end{tabular}\end{center}",
        r"\noindent Closed-form reference: "+"%.10f"%exact+r". Stock domain $[0,400]$, strike and initial spot $100$, one year, volatility $.20$, rate $.03$, no dividends."]
(OUT/"pde.tex").write_text("\n".join(tex)+"\n")

iv=[]
for spot in [60.,80.,100.,120.,160.]:
    for vol in [.1,.2,.6]:
        for maturity in [.02,.5,2.]:
            quote=float(price(spot,100,vol,maturity,.03,.01))
            floor=float(price(spot,100,0,maturity,.03,.01))
            status="rounded_floor" if quote==floor else "solved"
            try:
                result=implied_vol(spot,100,quote,maturity,.03,.01)
                estimate=result.volatility;residual=result.residual;iterations=result.iterations
            except (ValueError,RuntimeError) as error:
                status=type(error).__name__+": "+str(error);estimate=residual=None;iterations=0
            iv.append(dict(spot=spot,true_vol=vol,maturity=maturity,quote=quote,
                estimated_vol=estimate,residual=residual,iterations=iterations,
                vega=float(greeks(spot,100,vol,maturity,.03,.01)["vega"]),status=status))
write_csv("iv.csv",iv)
statuses={status:sum(r["status"]==status for r in iv) for status in sorted({r["status"] for r in iv})}
max_price_residual=max(abs(r["residual"]) for r in iv if r["residual"] is not None)
max_vol_error=max(abs(r["estimated_vol"]-r["true_vol"]) for r in iv if r["status"]=="solved")
(OUT/"iv_summary.tex").write_text(
    r"\noindent The fixed grid contains 45 quotes. "+
    str(statuses.get("solved",0))+" receive a finite solved status and "+
    str(statuses.get("rounded_floor",0))+
    r" round to the zero-volatility floor. Maximum absolute repricing residual is "+
    "%.3g"%max_price_residual+r" currency units. Among finite solved statuses, the largest volatility error is "+
    "%.6g"%max_vol_error+r". Small repricing error alone does not establish reliable recovery when vega is tiny."+"\n")
inputs=[OUT/"run.py",OUT/"protocol.md",ROOT/"evoquant/python/evoquant/pricing/black_scholes.py"]
outputs=[OUT/"hedge_batches.csv",OUT/"pde.csv",OUT/"iv.csv"]+list(OUT.glob("*.tex"))+list(OUT.glob("*.pdf"))
manifest=dict(experiments=["C20-HEDGE-01","C20-NUM-01"],
    generated_utc=datetime.now(timezone.utc).isoformat(),python=sys.version,numpy=np.__version__,
    scipy=scipy.__version__,matplotlib=matplotlib.__version__,platform=platform.platform(),
    processor=platform.processor(),git_head=git("rev-parse", "HEAD"),
    working_tree="Uncommitted development; file hashes identify executed inputs",
    command="PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch20/run.py",
    iv_status_counts=statuses,max_iv_repricing_residual=max_price_residual,max_solved_vol_error=max_vol_error,
    sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs+outputs})
(OUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
print("Wrote 1920 batch/grid rows from 245760 fine paths, four PDE grids, 45 IV diagnostics")
print(statuses)
