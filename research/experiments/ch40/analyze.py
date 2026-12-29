"""Python analysis of the fixed C++ Chapter 40 synthetic simulator output."""
from pathlib import Path
import csv,json,hashlib,platform,sys,subprocess
from datetime import datetime,timezone
import numpy as np
import scipy
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evoquant.provenance import git
ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).resolve().parent
rows=list(csv.DictReader((OUT/'simulation.csv').open()))
for r in rows:
 for k in ['rep','alpha','fills_bid','fills_ask','max_abs_inventory','terminal_inventory','gross_pnl','net_pnl','spread_capture','fees','terminal_cost','inventory_q2_time','max_drawdown','ledger_error']:
  r[k]=float(r[k]) if k in ['alpha','gross_pnl','net_pnl','spread_capture','fees','terminal_cost','inventory_q2_time','max_drawdown','ledger_error'] else int(r[k])
assert len(rows)==1800
assert len({(r['rep'],r['alpha'],r['policy']) for r in rows})==1800
assert max(r['ledger_error'] for r in rows)<1e-10
assert all(r['max_abs_inventory']<=3 for r in rows)
def write(name,items):
 with (OUT/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
def ci(x,conf=.95):
 x=np.asarray(x);m=x.mean();half=t.ppf((1+conf)/2,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return float(m),float(m-half),float(m+half)
def table(name,heads,data,fmt):
 s='\\begin{tabular}{'+fmt+'}\\toprule\n'+' & '.join(heads)+' \\\\\\midrule\n'+'\n'.join(' & '.join(map(str,row))+' \\\\' for row in data)+'\n\\bottomrule\\end{tabular}\n';(OUT/(name+'.tex')).write_text(s)
summary=[]
for alpha in [0.,.001,.002]:
 for policy in ['fixed','inventory_aware']:
  x=[r for r in rows if r['alpha']==alpha and r['policy']==policy]
  net=[r['net_pnl'] for r in x];m,lo,hi=ci(net)
  summary.append(dict(alpha=alpha,policy=policy,mean_net_pnl=m,ci95_low=lo,ci95_high=hi,mean_net_bp=m/300*10000,mean_gross_pnl=np.mean([r['gross_pnl'] for r in x]),spread_capture=np.mean([r['spread_capture'] for r in x]),fills=np.mean([r['fills_bid']+r['fills_ask'] for r in x]),terminal_abs_inventory=np.mean([abs(r['terminal_inventory']) for r in x]),max_inventory=np.mean([r['max_abs_inventory'] for r in x]),inventory_q2_time=np.mean([r['inventory_q2_time'] for r in x]),fees=np.mean([r['fees'] for r in x]),terminal_cost=np.mean([r['terminal_cost'] for r in x]),max_drawdown=np.mean([r['max_drawdown'] for r in x])))
write('summary.csv',summary)
comparisons=[]
for alpha in [0.,.001,.002]:
 f={r['rep']:r['net_pnl'] for r in rows if r['alpha']==alpha and r['policy']=='fixed'}
 a={r['rep']:r['net_pnl'] for r in rows if r['alpha']==alpha and r['policy']=='inventory_aware'}
 d=np.array([a[i]-f[i] for i in range(300)]);m,lo,hi=ci(d,1-.05/3)
 comparisons.append(dict(alpha=alpha,comparison='inventory-aware minus fixed',mean_difference=m,mean_difference_bp=m/300*10000,adjusted_lower=lo,adjusted_upper=hi,replications=len(d)))
write('paired.csv',comparisons)
table('summary_table',['Flow impact $\\alpha$','Policy','Net PnL','95\\% interval','Fills','Mean $|q_T|$','Mean $\\int q^2dt$'],[[f"{r['alpha']:.3f}",r['policy'].replace('_',' '),f"{r['mean_net_pnl']:.3f}",f"[{r['ci95_low']:.3f},{r['ci95_high']:.3f}]",f"{r['fills']:.1f}",f"{r['terminal_abs_inventory']:.2f}",f"{r['inventory_q2_time']:.3f}"] for r in summary],'rlrrrrr')
table('paired_table',['$\\alpha$','Net PnL difference','Basis points','98.333\\% interval'],[[f"{r['alpha']:.3f}",f"{r['mean_difference']:.4f}",f"{r['mean_difference_bp']:.2f}",f"[{r['adjusted_lower']:.4f},{r['adjusted_upper']:.4f}]"] for r in comparisons],'lrrr')
fig,axs=plt.subplots(1,3,figsize=(8,3),sharey=True)
for ax,alpha in zip(axs,[0.,.001,.002]):
 data=[[r['net_pnl'] for r in rows if r['alpha']==alpha and r['policy']==p] for p in ['fixed','inventory_aware']]
 ax.boxplot(data,tick_labels=['fixed','inventory\naware'],showfliers=False);ax.set_title(f'impact α={alpha:g}');ax.grid(axis='y',alpha=.2)
axs[0].set_ylabel('Terminal net P&L');fig.tight_layout();fig.savefig(OUT/'pnl_comparison.pdf',bbox_inches='tight',metadata={'CreationDate':None,'ModDate':None});plt.close(fig)
fig,ax=plt.subplots(figsize=(6,3.2))
for policy,style in [('fixed','-'),('inventory_aware','--')]:
 q=[r for r in rows if r['policy']==policy and r['alpha']==.001];ax.plot([0,1],[np.mean([abs(r['terminal_inventory']) for r in q]),np.mean([r['inventory_q2_time'] for r in q])],style,marker='o',label=policy)
ax.set_xticks([0,1],['Mean terminal |inventory|','Mean inventory² time']);ax.set_ylabel('Inventory units / unit time');ax.legend();fig.tight_layout();fig.savefig(OUT/'inventory_summary.pdf',bbox_inches='tight',metadata={'CreationDate':None,'ModDate':None});plt.close(fig)
path=list(csv.DictReader((OUT/'example_path.csv').open()));fig,axs=plt.subplots(3,1,figsize=(7,5),sharex=True)
for policy,style in [('fixed','-'),('inventory_aware','--')]:
 p=[r for r in path if r['policy']==policy];tt=np.array([int(r['t']) for r in p]);axs[0].plot(tt,[float(r['mid']) for r in p],style,label=policy);axs[1].step(tt,[int(r['inventory']) for r in p],style,label=policy,where='post');axs[2].plot(tt,[float(r['marked_net']) for r in p],style,label=policy)
axs[0].set_ylabel('Mid price');axs[1].set_ylabel('Inventory');axs[2].set(xlabel='Event',ylabel='Marked P&L');axs[0].legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/'example_path.pdf',bbox_inches='tight',metadata={'CreationDate':None,'ModDate':None});plt.close(fig)
manifest_inputs=['research/experiments/ch40/protocol.md','evoquant/cpp/include/evoquant/market_making/simulator.hpp','evoquant/cpp/tests/simulate_market_making.cpp','research/experiments/ch40/analyze.py']
outputs=[OUT/'simulation.csv',OUT/'example_path.csv']+[p for p in OUT.iterdir() if p.suffix in ['.pdf','.csv','.tex','.json'] and p.name not in ['manifest.json']]
manifest=dict(run_utc=datetime.now(timezone.utc).isoformat(),git_head=git("rev-parse", "HEAD"),python=sys.version,numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,platform=platform.platform(),cpp_compile='c++ -std=c++20 -O2 -Wall -Wextra -pedantic -I evoquant/cpp/include evoquant/cpp/tests/simulate_market_making.cpp -o /tmp/qie-ch40-simulator',cpp_run='/tmp/qie-ch40-simulator research/experiments/ch40/simulation.csv',python_command='PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch40/analyze.py',inputs={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in manifest_inputs},outputs={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in outputs})
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('records',len(rows));print('summary',json.dumps(summary));print('paired',json.dumps(comparisons))
