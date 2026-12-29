"""Synthetic exploratory experiments, no historical or investment claims."""
from pathlib import Path
import sys,json,platform
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(root/'evoquant/python'))
from evoquant.portfolio.markowitz import minimum_variance,target_return,tangency,long_only_minimum_variance
from evoquant.sampling import reproducible_multivariate_normal
out=Path(__file__).parent
rng=np.random.default_rng(2026)
mu=np.array([.06,.09,.12,.15]); sd=np.array([.12,.18,.24,.30]); cov=np.outer(sd,sd)*(.3+.7*np.eye(4))
front=np.array([[r, np.sqrt(w@cov@w)] for r in np.linspace(.035,.18,100) for w in [target_return(mu,cov,r)]])
g=minimum_variance(cov); gm=float(g@mu)
fig,ax=plt.subplots(figsize=(6,3.5)); mask=front[:,0]>=gm; ax.plot(front[mask,1],front[mask,0],label='Efficient branch'); ax.plot(front[~mask,1],front[~mask,0],'--',label='Inefficient branch'); ax.scatter(np.sqrt(g@cov@g),gm,label='GMV'); ax.set(xlabel='Annual volatility',ylabel='Annual expected return'); ax.legend(); fig.tight_layout(); fig.savefig(out/'figures/frontier.pdf'); plt.close(fig)
# Monthly independent normal returns, rolling 60 months, next-month evaluation.
r=reproducible_multivariate_normal(rng,mu/12,cov/12,360); names=['equal','gmv','long_only_gmv','tangency']; rets={k:[] for k in names}; turns={k:[] for k in names}; prev={k:np.ones(4)/4 for k in names}; fallback=0
for t in range(60,len(r)):
    x=r[t-60:t]; s=np.cov(x,rowvar=False); m=x.mean(axis=0)
    try: tw=tangency(m,s,.02/12)
    except ValueError: tw=np.ones(4)/4; fallback+=1
    # Explicit gross leverage guard for exploratory tangency strategy.
    if np.abs(tw).sum()>3: tw=np.ones(4)/4; fallback+=1
    ws=dict(zip(names,[np.ones(4)/4,minimum_variance(s),long_only_minimum_variance(s),tw]))
    for k,w in ws.items():
        turnover=float(np.abs(w-prev[k]).sum()); gross=float(w@r[t]); cost=.001*turnover; net=gross-cost
        rets[k].append(net); turns[k].append(turnover)
        # cost deducted from cash; normalize risky holdings by net wealth
        prev[k]=w*(1+r[t])/(1+net)
summary={}
for k in names:
    a=np.array(rets[k]); summary[k]={'annual_arithmetic_return':float(a.mean()*12),'annual_volatility':float(a.std(ddof=1)*np.sqrt(12)),'annual_sharpe':float((a.mean()-.02/12)/a.std(ddof=1)*np.sqrt(12)),'mean_monthly_turnover':float(np.mean(turns[k]))}
# estimation sensitivity, true covariance fixed, sample means only
weights=np.array([np.linalg.solve(cov,reproducible_multivariate_normal(rng,mu,cov/5)-.02) for _ in range(1000)])
fig,ax=plt.subplots(figsize=(6,3.5)); ax.boxplot(weights); ax.set(xlabel='Asset',ylabel='Unnormalized risky demand',title='Five-year mean estimation uncertainty'); fig.tight_layout(); fig.savefig(out/'figures/sensitivity.pdf'); plt.close(fig)
result={'seed':2026,'synthetic':True,'gmv_weights':g.tolist(),'gmv_return':gm,'gmv_volatility':float(np.sqrt(g@cov@g)),'rolling_months':300,'fallbacks':fallback,'results':summary,'demand_std':weights.std(axis=0).tolist(),'environment':{'python':platform.python_version(),'numpy':np.__version__}}
(out/'results/results.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
