import sys,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[3];sys.path.insert(0,str(root/'evoquant/python'))
from evoquant.portfolio.constrained import allocate
from evoquant.portfolio.markowitz import long_only_minimum_variance
from evoquant.portfolio.regularized import shrink_covariance
from evoquant.sampling import cholesky_multivariate_normal
rng=np.random.default_rng(1302026); n=8; out={k:[] for k in ['equal','gmv','robust']}
for rep in range(30):
    vol=np.linspace(.025,.075,n); mu=np.linspace(.004,.009,n)
    def cov(c):return np.outer(vol,vol)*(c+(1-c)*np.eye(n))
    x=np.vstack([cholesky_multivariate_normal(rng,mu,cov(.25),120),cholesky_multivariate_normal(rng,mu,cov(.65),60)])
    for k in out:
        w=np.ones(n)/n; ret=[]; turns=[]
        for t in range(60,180):
            c=0
            if (t-60)%3==0:
                h=x[t-60:t]; target=np.ones(n)/n if k=='equal' else long_only_minimum_variance(np.cov(h,rowvar=False)) if k=='gmv' else allocate(h.mean(0),shrink_covariance(h,.2),w,gamma=10,radius=.0005,cost=.001,turnover=.3)
                turn=np.abs(target-w).sum(); turns.append(turn); c=.001*turn; w=target
            gross=1+w@x[t];ret.append((1-c)*gross-1);w=w*(1+x[t])/gross
        out[k].append([np.mean(ret)*12,np.std(ret,ddof=1)*np.sqrt(12),np.mean(turns)])
summary={k:dict(zip(['return','volatility','turnover'],np.mean(a,axis=0).tolist())) for k,a in out.items()};d=np.array(out['robust'])[:,1]-np.array(out['gmv'])[:,1];summary['paired_vol_difference']={'mean':float(d.mean()),'se':float(d.std(ddof=1)/np.sqrt(len(d)))}
Path(__file__).with_name('results').joinpath('final.json').write_text(json.dumps({'summary':summary,'replications':out},indent=2));print(json.dumps(summary,indent=2))
