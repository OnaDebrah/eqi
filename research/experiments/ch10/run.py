import json
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from evoquant.stochastic.diffusion import gbm_step, ou_step, cir_step, gbm_discrete
rng=np.random.default_rng(1002026); N=20000
out={'quadratic_variation':[], 'gbm':[], 'cir':[]}
for n in [16,64,256]:
    dt=1/n; dw=rng.normal(size=(N,n))*np.sqrt(dt)
    q=(dw**2).sum(axis=1)
    out['quadratic_variation'].append([n,float(q.mean()),float(np.sqrt(np.mean((q-1)**2)))])
    exact=np.exp(.005+ .3*dw.sum(axis=1))
    row=[n]
    for mil in [False,True]:
        x=np.ones(N)
        for d in dw.T: x=gbm_discrete(x,.05,.3,dt,d,mil)
        row.extend([float(np.mean(abs(x-exact))),float(np.mean(x-exact))])
    out['gbm'].append(row)
    x=np.full(N,.04)
    for d in dw.T:
        p=np.maximum(x,0); x=x+(.04-p)*dt+.4*np.sqrt(p)*d
    out['cir'].append([n,float(x.mean()),float(np.mean(x<0))])
x=ou_step(0,2,1,.4,5,rng.normal(size=N));out['ou']=[float(x.mean()),float(x.var(ddof=1))]
x=cir_step(np.full(N,.04),1,.04,.4,1,rng);out['cir_exact']=[float(x.mean()),float(np.mean(x<0))]
z=rng.normal(size=N//2);z2=rng.normal(size=N//2)
def payoff(z): return np.exp(-.03)*np.maximum(gbm_step(100,.03,.2,1,z)-100,0)
for name,p in [('plain',(payoff(z)+payoff(z2))/2),('antithetic',(payoff(z)+payoff(-z))/2)]: out[name]=[float(p.mean()),float(p.std(ddof=1)/np.sqrt(len(p)))]
out['call_truth']=float(100*ndtr(.25)-100*np.exp(-.03)*ndtr(.05))
Path(__file__).with_name('results').joinpath('results.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
