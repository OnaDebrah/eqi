"""Deterministic convergence and stopping studies declared in protocol.md."""
from pathlib import Path
from datetime import datetime,timezone
import csv,hashlib,json,platform,subprocess,sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from evoquant.pricing.lattice import lattice_price
from evoquant.pricing.black_scholes import price
from evoquant.provenance import git
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
def save(name,rows):
    with (OUT/name).open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def figure(fig,name):
    fig.tight_layout();fig.savefig(OUT/name,metadata={"CreationDate":None,"ModDate":None});plt.close(fig)
cases=[
 ("Out-of-the-money call",80,.2,1,.05,0,False),
 ("At-the-money call",100,.2,1,.05,0,False),
 ("In-the-money call",120,.2,1,.05,0,False),
 ("At-the-money put",100,.2,1,.05,0,True),
 ("Continuous-yield call",100,.2,1,.05,.04,False),
 ("Negative-rate call",100,.2,1,-.01,0,False),
 ("Short-expiry call",100,.2,1/12,.05,0,False),
 ("Low-volatility high-carry call",100,.05,1,.08,0,False)]
grids=[16,17,32,33,64,65,128,129,256,257,512,513];rows=[]
for cell,(name,s,v,t,r,q,put) in enumerate(cases,1):
    exact=float(price(s,100,v,t,r,q,put))
    data=[]
    for n in grids:
        c=lattice_price(s,100,v,t,r,q,n,put).price
        nxt=lattice_price(s,100,v,t,r,q,n+1,put).price
        tri=lattice_price(s,100,v,t,r,q,n,put,trinomial=True).price
        row=dict(cell=cell,name=name,spot=s,volatility=v,maturity=t,rate=r,yield_rate=q,
                 put=int(put),steps=n,reference=exact,crr=c,trinomial=tri,adjacent_average=(c+nxt)/2,
                 crr_error=c-exact,trinomial_error=tri-exact,average_error=(c+nxt)/2-exact)
        rows.append(row);data.append(row)
    tex=[r"\subsection{"+name+"}",r"\begin{center}\small\begin{tabular}{rrrr}\toprule",
         r"Steps & CRR error & Trinomial error & Adjacent-average error\\\midrule"]
    for row in data:
        if row["steps"]%2==0:
            tex.append("%d & %.6f & %.6f & %.6f"%(row["steps"],row["crr_error"],row["trinomial_error"],row["average_error"])+r"\\")
    tex += [r"\bottomrule\end{tabular}\end{center}",
            r"\noindent Signed errors are currency per option on one share. BSM reference: "+"%.8f"%exact+
            ". The complete ledger retains both even and odd grids.",
            r"\begin{center}\includegraphics[width=.94\textwidth]{../research/experiments/ch21/conv"+str(cell)+r".pdf}\end{center}",
            r"\noindent Curves display deterministic absolute errors, not confidence bands. An exact zero is plotted at $10^{-14}$ only for logarithmic display."]
    (OUT/f"conv{cell}.tex").write_text("\n".join(tex)+"\n")
    fig,ax=plt.subplots(figsize=(6,2.5))
    for key,label,marker in [("crr_error","CRR","o"),("trinomial_error","Grouped trinomial","s"),("average_error","Adjacent average","^")]:
        ax.plot(grids,[max(abs(z[key]),1e-14) for z in data],marker=marker,label=label,markersize=3)
    ax.set_xscale("log");ax.set_yscale("log");ax.set_xlabel("Full time steps N")
    ax.set_xticks([16,32,64,128,256,512],labels=["16","32","64","128","256","512"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("Absolute price error");ax.set_title(name+" | synthetic European contract")
    ax.legend(fontsize=7);ax.grid(alpha=.2);figure(fig,f"conv{cell}.pdf")
save("convergence.csv",rows)
stops=[];bounds=[];references=[]
stopcases=[("Positive-rate put",True,.05,0.),("Low-rate put",True,.01,0.),("Dividend-yield call",False,.03,.08)]
for cell,(name,put,r,q) in enumerate(stopcases,1):
    ref_crr=lattice_price(100,100,.2,1,r,q,4096,put,True).price
    ref_tri=lattice_price(100,100,.2,1,r,q,2048,put,True,True).price
    references.append(dict(cell=cell,name=name,crr_4096=ref_crr,trinomial_2048=ref_tri,difference=ref_crr-ref_tri))
    data=[]
    for n in [32,64,128,256,512,1024]:
        for tri in (False,True):
            euro=lattice_price(100,100,.2,1,r,q,n,put,trinomial=tri).price
            berm=lattice_price(100,100,.2,1,r,q,n,put,trinomial=tri,
                               exercise_steps=range(0,n+1,n//4)).price
            amer=lattice_price(100,100,.2,1,r,q,n,put,True,tri,record_boundary=n==256)
            assert amer.price+1e-10>=berm>=euro-1e-10
            row=dict(cell=cell,name=name,engine="trinomial" if tri else "crr",steps=n,
                 european=euro,bermudan=berm,american=amer.price,premium=amer.price-euro,
                 diff_crr_reference=amer.price-ref_crr,diff_tri_reference=amer.price-ref_tri)
            data.append(row);stops.append(row)
            for i,time,low,high,count in amer.boundary:
                bounds.append(dict(cell=cell,engine=row["engine"],layer=i,time=time,
                                   minimum=low,maximum=high,exercise_count=count))
    tex=[r"\subsection{"+name+"}",r"\begin{center}\footnotesize\begin{tabular}{rlrrrr}\toprule",
         r"$N$ & Engine & European & Bermudan & American & Premium\\\midrule"]
    for row in data:
        tex.append("%d & %s & %.5f & %.5f & %.5f & %.5f"%(row["steps"],"Tri" if row["engine"]=="trinomial" else "CRR",row["european"],row["bermudan"],row["american"],row["premium"])+r"\\")
    tex += [r"\bottomrule\end{tabular}\end{center}",
            r"\noindent Fine-grid American references: CRR 4096 = "+"%.8f"%ref_crr+
            ", grouped trinomial 2048 = "+"%.8f"%ref_tri+
            ". These are finite-grid comparisons, not an exact continuous-time price.",
            r"\begin{center}\includegraphics[width=.94\textwidth]{../research/experiments/ch21/stop"+str(cell)+r".pdf}\end{center}",
            r"\noindent Boundary diagnostics use $N=256$, exclude expiry and zero-payoff ties, and retain only exercise advantages above the declared reporting tolerance. Missing dates have no qualifying exercise node."]
    (OUT/f"stop{cell}.tex").write_text("\n".join(tex)+"\n")
    fig,axes=plt.subplots(1,2,figsize=(6,2.6))
    for engine,label in [("crr","CRR"),("trinomial","Grouped tri")]:
        selected=[z for z in data if z["engine"]==engine]
        axes[0].plot([z["steps"] for z in selected],[z["american"]-ref_crr for z in selected],marker="o",markersize=3,label=label)
        b=[z for z in bounds if z["cell"]==cell and z["engine"]==engine]
        axes[1].plot([z["time"] for z in b],[z["maximum"] if put else z["minimum"] for z in b],label=label,linewidth=.8)
    axes[0].set_xscale("log");axes[0].set_xlabel("Full time steps");axes[0].set_ylabel("Difference from fine CRR")
    axes[1].set_xlabel("Elapsed years");axes[1].set_ylabel("Exercise edge, stock price")
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=6)
    fig.suptitle(name+" | deterministic grid diagnostics",fontsize=10);figure(fig,f"stop{cell}.pdf")
save("stopping.csv",stops);save("boundaries.csv",bounds);save("references.csv",references)
inputs=[OUT/"run.py",OUT/"protocol.md",ROOT/"evoquant/python/evoquant/pricing/lattice.py",
        ROOT/"evoquant/python/evoquant/pricing/black_scholes.py"]
outputs=list(OUT.glob("*.csv"))+list(OUT.glob("*.tex"))+list(OUT.glob("*.pdf"))
manifest=dict(experiments=["C21-CONV-01","C21-STOP-01"],generated_utc=datetime.now(timezone.utc).isoformat(),
 python=sys.version,numpy=np.__version__,matplotlib=matplotlib.__version__,platform=platform.platform(),
 git_head=git("rev-parse", "HEAD"),
 working_tree="Uncommitted development; file hashes identify executed source",
 command="PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch21/run.py",
 convergence_rows=len(rows),stopping_rows=len(stops),boundary_rows=len(bounds),
 sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs+outputs})
(OUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
print(f"Wrote {len(rows)} convergence rows, {len(stops)} stopping rows, {len(bounds)} boundary summaries")
