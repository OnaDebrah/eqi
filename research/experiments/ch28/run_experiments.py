from pathlib import Path
import sys,json,platform
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT/'evoquant/python'))
from evoquant.strategies.pairs import *
D=Path(__file__).parent
rng=np.random.default_rng(2026); n=1600; split=400
x=4.5+np.cumsum(rng.normal(0,.012,n)); e=np.zeros(n)
for i in range(1,n): e[i]=.94*e[i-1]+rng.normal(0,.012)
y=.3+ .95*x+e
ind=4.5+np.cumsum(rng.normal(0,.012,n)); broken=y.copy(); broken[1000:]+=.0015*np.arange(n-1000)
a,b,res=fit_pair(y[:split],x[:split]); scale=res.std(ddof=2)
result={'seed':2026,'n':n,'formation':split,'alpha':a,'beta':b,'ou':ou_fit(res),'cointegration_p':float(cointegration(y[:split],x[:split])[1]),'independent_p':float(cointegration(ind[:split],x[:split])[1]),'scenarios':{}}
fig,ax=plt.subplots(figsize=(6,3)); ax.plot(np.arange(n),y-a-b*x,label='stable'); ax.plot(np.arange(n),broken-a-b*x,label='break'); ax.axvline(split,ls='--',color='gray'); ax.axvline(1000,ls=':',color='gray'); ax.set(xlabel='Session',ylabel='Log residual'); ax.legend(); fig.tight_layout(); fig.savefig(D/'figures/spread.pdf'); plt.close(fig)
fig,ax=plt.subplots(figsize=(6,3))
for name,yy in [('stable',y),('break',broken),('independent',ind)]:
    aa,bb,rr=fit_pair(yy[:split],x[:split]); pp=np.exp(np.column_stack([yy[split:],x[split:]])); zz=(yy[split:]-aa-bb*x[split:])/rr.std(ddof=2); betas=np.full(len(zz),bb)
    for cost in [0,.001,.005]:
        out=backtest(pp,zz,betas,cost=cost); eq=out['equity']; ret=np.diff(eq)/eq[:-1]; dd=1-eq/np.maximum.accumulate(eq)
        result['scenarios'][f'{name}_{cost}']={'total_return':float(eq[-1]-1),'sharpe_zero_cash':float(np.sqrt(252)*ret.mean()/ret.std(ddof=1)) if ret.std()>0 else None,'max_drawdown':float(dd.max()),'mean_turnover':float(out['turnover'].mean()),'fees_initial_nav':float(out['fees'].sum()),'entries':int(np.sum((out['positions']!=0)&(np.r_[0,out['positions'][:-1]]==0)))}
        if cost==.001: ax.plot(eq,label=name)
ax.set(xlabel='Evaluation session',ylabel='Equity (initial = 1)'); ax.legend(); fig.tight_layout(); fig.savefig(D/'figures/equity.pdf'); plt.close(fig)
# Dynamic hedge diagnostics, not a trading comparison.
k=kalman(y,x,q=1e-7,r=.002); result['kalman_innovation_rmse']=float(np.sqrt(np.mean(k[split:,2]**2)))
result['environment']={'python':platform.python_version(),'numpy':np.__version__}
(D/'results/results.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
