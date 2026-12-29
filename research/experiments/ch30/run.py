"""Prespecified Chapter 30 studies. All observations synthetic."""
from pathlib import Path
import csv,json,hashlib,platform,sys,subprocess
from datetime import datetime,timezone
import numpy as np
import scipy
from scipy.stats import t as student_t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evoquant.strategies.carry_event import *
from evoquant.provenance import git
ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).resolve().parent
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight'})
def write(name,rows):
 with (OUT/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def table(name,heads,rows,fmt):
 text='\\begin{tabular}{'+fmt+'}\\toprule\n'+' & '.join(heads)+' \\\\\\midrule\n'
 text+='\n'.join(' & '.join(map(str,row))+' \\\\' for row in rows)+'\n\\bottomrule\\end{tabular}\n'
 (OUT/(name+'.tex')).write_text(text)
def save(fig,name):
 fig.savefig(OUT/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None});plt.close(fig)
def interval(a):
 a=np.asarray(a);mean=a.mean();d=student_t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a));return mean,mean-d,mean+d
# Identity scenarios.
identity=[]
for s in [1.1,1.05,1.]:
 spot=s/1.1-1
 identity.append(dict(instrument='FX',scenario=s,initial=1.1,terminal=s,gross=fx_excess(1.1,s,.02,.06),carry=.04,move=1.06*spot))
for s in [90.,100.,105.]:identity.append(dict(instrument='Future',scenario=s,initial=95,terminal=s,gross=10*(s-95),carry=50,move=10*(s-100)))
p=zero_price(100,.04,5)
for y in [.035,.04,.05]:
 end=zero_price(100,y,4);identity.append(dict(instrument='Bond',scenario=y,initial=p,terminal=end,gross=end/p-np.exp(.02),carry=np.exp(.06)-np.exp(.02),move=(end-zero_price(100,.035,4))/p))
write('identities.csv',identity)
table('fx_table',['Terminal FX','Carry','FX contribution','Excess payoff'],[[f'{s:.2f}',f'{.04:.4f}',f'{1.06*(s/1.1-1):.4f}',f'{fx_excess(1.1,s,.02,.06):.4f}'] for s in [1.1,1.05,1.]],'rrrr')
# Calendar selection.
time=np.arange(1200);rules=[];labels=[]
for period in [5,10,20,40]:
 for phase in range(10):
  base=(((time/period+phase/10)%1)<.5).astype(float)
  for sign in [-1,1]:rules.append(sign*base);labels.append((period,phase,sign))
rules=np.asarray(rules);search=[];selected=[]
for rep in range(300):
 rng=np.random.default_rng(300100+rep);ret=rng.normal(0,.01,1200)
 gross=rules[:,:600]*ret[:600];scores=np.sqrt(252)*gross.mean(axis=1)/gross.std(axis=1,ddof=1);best=int(np.argmax(scores))
 for j,(p,ph,sg) in enumerate(labels):search.append(dict(rep=rep,candidate=j,period=p,phase=ph,sign=sg,development_sharpe=float(scores[j]),selected=j==best))
 row=dict(rep=rep,candidate=best)
 for title,sl in [('development',slice(0,600)),('evaluation',slice(600,1200))]:
  net,turn=reset_swap_returns(ret[sl],rules[best,sl],5,liquidate=False)
  raw=rules[best,sl]*ret[sl]
  row.update({title+'_gross_sharpe':metrics(raw)['sharpe'],title+'_net_sharpe':metrics(net)['sharpe'],title+'_net_mean':metrics(net)['mean']})
 selected.append(row)
write('calendar_candidates.csv',search);write('calendar_selected.csv',selected)
season_summary=[]
for name in ['development_gross_sharpe','evaluation_gross_sharpe','development_net_sharpe','evaluation_net_sharpe']:
 mean,lo,hi=interval([r[name] for r in selected]);season_summary.append(dict(metric=name,mean=mean,lower=lo,upper=hi))
write('calendar_summary.csv',season_summary)
table('calendar_table',['Segment / statistic','Mean','95\\% MC interval'],[[r['metric'].replace('_',' '),f"{r['mean']:.3f}",f"[{r['lower']:.3f}, {r['upper']:.3f}]"] for r in season_summary],'lrr')
fig,ax=plt.subplots(figsize=(6,2.7));ax.hist([r['development_gross_sharpe'] for r in selected],bins=24,alpha=.55,label='Selected development');ax.hist([r['evaluation_gross_sharpe'] for r in selected],bins=24,alpha=.55,label='Locked evaluation');ax.set(xlabel='Annualized conventional Sharpe',ylabel='Independent null samples');ax.legend();save(fig,'selection')
# Event clustering.
events=[]
for rep in range(500):
 rng=np.random.default_rng(301000+rep);a=.001+rng.normal(0,.008,(20,1,3))+rng.normal(0,.012,(20,5,3));car=a.sum(axis=2);mean=float(car.mean());naive=car.std(ddof=1)/10;cluster=car.mean(axis=1).std(ddof=1)/np.sqrt(20)
 events.append(dict(rep=rep,mean_car=mean,naive_se=naive,cluster_se=cluster,naive_coverage=abs(mean-.003)<=student_t.ppf(.975,99)*naive,cluster_coverage=abs(mean-.003)<=student_t.ppf(.975,19)*cluster))
write('event_trials.csv',events)
event_summary=[]
for method in ['naive','cluster']:
 event_summary.append(dict(method=method,mean_car=np.mean([r['mean_car'] for r in events]),mean_se=np.mean([r[method+'_se'] for r in events]),coverage=np.mean([r[method+'_coverage'] for r in events])))
write('event_summary.csv',event_summary)
table('event_table',['Uncertainty method','Mean CAR','Mean s.e.','Coverage'],[[r['method'],f"{100*r['mean_car']:.3f}\\%",f"{100*r['mean_se']:.3f}\\%",f"{100*r['coverage']:.1f}\\%"] for r in event_summary],'lrrr')
# Portfolio integration.
trials=[];path=[];n=1512;names=['Carry','Seasonal','Event']
for rep in range(40):
 rng=np.random.default_rng(302000+rep);t=np.arange(n);sg=np.sign(np.sin(2*np.pi*(t+.5)/20));eventsign=rng.choice([-1.,1.],size=(n+19)//20)[t//20]*np.isin(t%20,[10,11,12]);signals=np.array([np.ones(n),sg,eventsign]).T
 common=rng.standard_normal(n);individual=rng.standard_normal((n,3));crisis=rng.random(n)<.003
 raw=.006*common[:,None]+.006*individual-crisis[:,None]*np.array([.08,.03,.03]);raw+=np.column_stack([np.full(n,.00035),.0003*sg,.001*eventsign])
 unit=signals*raw;scales=np.column_stack([lagged_scale(unit[:,j]) for j in range(3)]);positions=(signals*scales)[252:];underlying=raw[252:]
 for cost in [0,5,20]:
  net=[];turn=[]
  for j,name in enumerate(names):
   rr,tt=reset_swap_returns(underlying[:,j],positions[:,j],cost);net.append(rr);turn.append(tt)
   trials.append(dict(rep=rep,cost_bps=cost,model=name,**metrics(rr),annual_turnover=float(tt.mean()*252)))
  combined=np.mean(net,axis=0);combinedturn=np.mean(turn,axis=0);trials.append(dict(rep=rep,cost_bps=cost,model='Combined',**metrics(combined),annual_turnover=float(combinedturn.mean()*252)))
  if rep==0 and cost==5:
   for i in range(len(combined)):path.append(dict(day=i,Carry=net[0][i],Seasonal=net[1][i],Event=net[2][i],Combined=combined[i],crisis=bool(crisis[252+i])))
write('integration_trials.csv',trials);write('illustrative_path.csv',path)
summary=[]
for cost in [0,5,20]:
 for name in names+['Combined']:
  rows=[r for r in trials if r['cost_bps']==cost and r['model']==name];mean,lo,hi=interval([r['mean'] for r in rows])
  summary.append(dict(cost_bps=cost,model=name,mean=mean,lower=lo,upper=hi,**{k:np.mean([r[k] for r in rows]) for k in ['vol','sharpe','mdd','worst','annual_turnover']}))
write('integration_summary.csv',summary)
table('integration_table',['Cost (bp)','Sleeve','Mean (\\%)','Vol. (\\%)','Sharpe','MDD (\\%)'],[[r['cost_bps'],r['model'],f"{100*r['mean']:.2f}",f"{100*r['vol']:.2f}",f"{r['sharpe']:.2f}",f"{100*r['mdd']:.2f}"] for r in summary],'rlrrrr')
table('uncertainty_table',['Sleeve','Mean (\\%)','95\\% MC interval','Turnover/year'],[[r['model'],f"{100*r['mean']:.2f}",f"[{100*r['lower']:.2f}, {100*r['upper']:.2f}]",f"{r['annual_turnover']:.2f}"] for r in summary if r['cost_bps']==5],'lrrr')
fig,axes=plt.subplots(2,1,figsize=(6,4.2),sharex=True)
for name,style in zip(names+['Combined'],['-','--',':','-.']):
 r=np.array([x[name] for x in path]);w=np.r_[1.,np.cumprod(1+r)];axes[0].plot(w,style,label=name);axes[1].plot(100*(w/np.maximum.accumulate(w)-1),style)
axes[0].set_ylabel('Collateral wealth (initial 1)');axes[0].legend(ncol=2,fontsize=8);axes[1].set(xlabel='Synthetic evaluation session',ylabel='Drawdown (%)');save(fig,'integration')
fig,ax=plt.subplots(figsize=(6,2.7))
for name in names+['Combined']:
 rows=[r for r in summary if r['model']==name];ax.plot([r['cost_bps'] for r in rows],[100*r['mean'] for r in rows],marker='o',label=name)
ax.set(xlabel='Cost per traded exposure (basis points)',ylabel='Mean annualized return (%)');ax.legend(ncol=2,fontsize=8);save(fig,'costs')
metrics_out={'calendar':season_summary,'events':event_summary,'integration':summary,'covered_forward':covered_forward(1.1,.02,.06),'true_event_mean':.003,'true_event_mean_se':float(np.sqrt(3*.008**2/20+3*.012**2/100))}
(OUT/'metrics.json').write_text(json.dumps(metrics_out,indent=2)+'\n')
hashfile=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
inputs=[OUT/'run.py',OUT/'protocol.md',ROOT/'evoquant/python/evoquant/strategies/carry_event.py'];outputs=[p for p in OUT.iterdir() if p.suffix in ['.csv','.pdf','.tex'] or p.name=='metrics.json']
manifest=dict(run_utc=datetime.now(timezone.utc).isoformat(),git_head=git("rev-parse", "HEAD"),python=sys.version,numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,platform=platform.platform(),command='PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl .venv/bin/python research/experiments/ch30/run.py',inputs={str(p.relative_to(ROOT)):hashfile(p) for p in inputs},outputs={str(p.relative_to(ROOT)):hashfile(p) for p in outputs})
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(metrics_out,indent=2))
