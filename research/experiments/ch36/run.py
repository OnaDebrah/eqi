"""Execute the fixed Chapter 36 synthetic protocol; no data downloads."""
from pathlib import Path
import itertools,csv,json,hashlib,platform,sys,subprocess
from datetime import datetime,timezone
import numpy as np
import scipy
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evoquant.portfolio.multiperiod import grid_plan,path_value,cash_step,grid_first_batch
from evoquant.provenance import git
ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).resolve().parent
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def write(name,rows):
 with (OUT/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def tab(name,heads,rows,fmt):
 s='\\begin{tabular}{'+fmt+'}\\toprule\n'+' & '.join(heads)+' \\\\\\midrule\n'+'\n'.join(' & '.join(map(str,row))+' \\\\' for row in rows)+'\n\\bottomrule\\end{tabular}\n';(OUT/(name+'.tex')).write_text(s)
def save(fig,name):fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight',metadata={'CreationDate':None,'ModDate':None});plt.close(fig)
def stats(r,w,fees):
 if np.any(r<=-1):raise ValueError('insolvent simulated path')
 wealth=np.r_[1.,np.cumprod(1+r)];dd=1-wealth/np.maximum.accumulate(wealth);duration=0;longest=0
 for x in dd:duration=duration+1 if x>1e-14 else 0;longest=max(longest,duration)
 vol=r.std(ddof=1)*np.sqrt(252);mean=r.mean()*252
 return dict(mean=mean,cagr=wealth[-1]**(252/len(r))-1,vol=vol,sharpe=mean/vol if vol>0 else None,mdd=dd.max(),duration=longest,turnover=np.abs(np.diff(np.r_[0.,w])).mean()*252,cost=fees.mean()*252,exposure=np.abs(w).mean(),utility=np.mean(r-.00072*w*w))
# Nonanticipativity tree: branch shock arrives after the root decision.
gsmall=[-1.,0.,1.];tree=[]
for root in gsmall:
 vals=[];actions=[]
 for shock in [-.02,.02]:
  scores=[shock*root-.005*root**2-.005*abs(root)+shock*w-.005*w*w-.005*abs(w-root) for w in gsmall]
  i=int(np.argmax(scores));vals.append(scores[i]);actions.append(gsmall[i])
 tree.append(dict(root=root,down=actions[0],up=actions[1],down_value=vals[0],up_value=vals[1],expected=np.mean(vals)))
write('tree.csv',tree)
adapted=max(x['expected'] for x in tree);clair=.5*(max(x['down_value'] for x in tree)+max(x['up_value'] for x in tree))
# All feasible three-period paths and nondominance.
grid=np.linspace(-1,1,21);f=np.array([.004,.003,-.002]);paths=[]
for w in itertools.product(grid,repeat=3):
 d=np.diff((0.,)+w)
 if max(abs(d))>.4+1e-12:continue
 paths.append(dict(w0=w[0],w1=w[1],w2=w[2],gross=float(np.dot(w,f)),risk=.00072*float(np.dot(w,w)),turn=float(abs(d).sum()),impact=.0002*float(np.dot(d,d))))
a=np.array([[-r['gross'],r['risk'],r['turn']] for r in paths]);efficient=[]
for i,r in enumerate(paths):
 r['efficient']=not np.any(np.all(a<=a[i]+1e-14,axis=1)&np.any(a<a[i]-1e-14,axis=1))
 if r['efficient']:efficient.append(r)
write('pareto_paths.csv',paths);weights=[]
for c in np.linspace(0,.004,17):
 p=grid_plan(f,0,grid,cost=c);oracle=max(r['gross']-r['risk']-r['impact']-c*r['turn'] for r in paths)
 assert abs(p.objective-oracle)<1e-12
 weights.append(dict(cost=c,w0=p.path[0],w1=p.path[1],w2=p.path[2],objective=p.objective,oracle_gap=abs(p.objective-oracle)))
write('weighted_paths.csv',weights)
term=[]
for k in [0,.003]:
 p=grid_plan(f,0,grid,terminal=k);term.append(dict(terminal=k,w0=p.path[0],w1=p.path[1],w2=p.path[2],objective=p.objective))
write('terminal.csv',term)
tab('terminal_table',['Terminal penalty','First','Second','Third','Objective'],[[f"{r['terminal']:.3f}",*[f"{r[k]:.1f}" for k in ['w0','w1','w2']],f"{r['objective']:.6f}"] for r in term],'rrrrr')
# Same realized paths for every policy and cost; models see current signal only.
trials=[];illustration=[];models=[('H1',1,.85),('H5',5,.85),('H10',10,.85),('H10-persistent',10,.98),('Cash',0,0),('Fixed-half',0,0)]
maxres=0.
signals=np.zeros((60,504));all_returns=np.zeros_like(signals)
for rep in range(60):
 rng=np.random.default_rng(360000+rep)
 for i in range(1,504):signals[rep,i]=.85*signals[rep,i-1]+rng.normal(0,.001)
 all_returns[rep]=signals[rep]+rng.normal(0,.012,504)
for bp in [5,20]:
 for name,H,rho in models:
  weights=np.zeros((60,378));fees=np.zeros_like(weights);net=np.zeros_like(weights);prev=np.zeros(60)
  for i in range(126,504):
   if H:
    forecasts=signals[:,i,None]*rho**np.arange(min(H,504-i))[None,:]
    weight=grid_first_batch(forecasts,prev,grid,cost=bp/10000)
   else:weight=np.zeros(60) if name=='Cash' else np.minimum(.5,prev+.4)
   trade=weight-prev;fee=bp/10000*abs(trade)+.0002*trade*trade
   maxres=max(maxres,float(np.max(np.maximum(abs(trade)-.4,0))))
   rr=weight*all_returns[:,i]-fee;weights[:,i-126]=weight;fees[:,i-126]=fee;net[:,i-126]=rr;prev=weight
   if bp==5:illustration.append(dict(model=name,day=i-126,signal=signals[0,i],underlying=all_returns[0,i],weight=weight[0],net=rr[0],fee=fee[0]))
  for rep in range(60):trials.append(dict(rep=rep,cost_bps=bp,model=name,**stats(net[rep],weights[rep],fees[rep])))
  print('Completed',bp,name,flush=True)
trials.sort(key=lambda r:(r['rep'],r['cost_bps'],r['model']))
write('trials.csv',trials);write('illustrative_path.csv',illustration)
summary=[]
for bp in [5,20]:
 for name,_,_ in models:
  rows=[r for r in trials if r['cost_bps']==bp and r['model']==name]
  summary.append(dict(cost_bps=bp,model=name,**{k:np.mean([r[k] for r in rows]) if rows[0][k] is not None else None for k in ['mean','cagr','vol','sharpe','mdd','duration','turnover','cost','exposure','utility']}))
write('summary.csv',summary);paired=[]
for bp in [5,20]:
 base=np.array([r['mean'] for r in trials if r['cost_bps']==bp and r['model']=='H1'])
 for name in ['H5','H10']:
  diff=np.array([r['mean'] for r in trials if r['cost_bps']==bp and r['model']==name])-base
  half=t.ppf(1-.05/8,59)*diff.std(ddof=1)/np.sqrt(60)
  paired.append(dict(cost_bps=bp,comparison=name+' minus H1',mean=diff.mean(),lower=diff.mean()-half,upper=diff.mean()+half))
write('paired.csv',paired)
tab('results_table',['Cost','Policy','Mean\\%','Vol.\\%','Sharpe','MDD\\%'],[[r['cost_bps'],r['model'],f"{100*r['mean']:.2f}",f"{100*r['vol']:.2f}",'---' if r['sharpe'] is None else f"{r['sharpe']:.2f}",f"{100*r['mdd']:.2f}"] for r in summary],'rlrrrr')
tab('cost_table',['Cost','Policy','Turnover/yr','Cost\\%/yr','Exposure'],[[r['cost_bps'],r['model'],f"{r['turnover']:.2f}",f"{100*r['cost']:.2f}",f"{r['exposure']:.2f}"] for r in summary if r['model']!='Cash'],'rlrrr')
tab('paired_table',['Cost','Comparison','Mean pp','98.75\\% interval'],[[r['cost_bps'],r['comparison'],f"{100*r['mean']:.2f}",f"[{100*r['lower']:.2f}, {100*r['upper']:.2f}]"] for r in paired],'rlrr')
fig,axs=plt.subplots(2,1,figsize=(6,4.4),sharex=True)
for name,style in [('H1','-'),('H5','--'),('H10',':'),('H10-persistent','-.')]:
 rr=np.array([r['net'] for r in illustration if r['model']==name]);v=np.r_[1,np.cumprod(1+rr)];axs[0].plot(v,style,label=name);axs[1].plot(100*(v/np.maximum.accumulate(v)-1),style)
axs[0].legend(ncol=2,fontsize=8);axs[0].set_ylabel('Synthetic wealth');axs[1].set(xlabel='Evaluation day',ylabel='Drawdown (%)');save(fig,'wealth')
fig,ax=plt.subplots(figsize=(6,3));ax.scatter([r['turn'] for r in paths],[100*r['gross'] for r in paths],s=7,color='lightgray',label='Feasible paths');ax.scatter([r['turn'] for r in efficient],[100*r['gross'] for r in efficient],s=14,label='3-objective efficient');ax.set(xlabel='Total traded exposure',ylabel='Expected gross return (%)');ax.legend(fontsize=8);save(fig,'pareto')
fig,ax=plt.subplots(figsize=(6,3));
for bp,style in [(5,'-o'),(20,'--s')]:
 rows=[r for r in summary if r['cost_bps']==bp and r['model'] in ['H1','H5','H10']];ax.plot([1,5,10],[100*r['mean'] for r in rows],style,label=f'{bp} bp linear cost')
ax.set(xlabel='Planning horizon (days)',ylabel='Mean annual net return (%)');ax.legend();save(fig,'horizon')
metrics=dict(adapted_value=adapted,clairvoyant_value=clair,perfect_information_gap=clair-adapted,feasible_paths=len(paths),efficient_paths=len(efficient),max_feasibility_residual=maxres,replications=60,records=len(trials))
(OUT/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
inputs=['research/experiments/ch36/protocol.md','research/experiments/ch36/run.py','evoquant/python/evoquant/portfolio/multiperiod.py']
outputs=[p for p in OUT.iterdir() if p.suffix in ['.csv','.pdf','.tex','.json'] and p.name!='manifest.json']
manifest=dict(run_utc=datetime.now(timezone.utc).isoformat(),git_head=git("rev-parse", "HEAD"),python=sys.version,numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,platform=platform.platform(),command='PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch36/run.py',inputs={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in inputs},outputs={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in outputs})
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(metrics));print(json.dumps(summary));print(json.dumps(paired))
