"""Synthetic exploratory experiments; run from any directory with NumPy and matplotlib."""
from pathlib import Path
import sys, json, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(root/'evoquant/python'))
from evoquant.pricing.bachelier import price, cdf
out=Path(__file__).parent; rng=np.random.default_rng(2026)
n=200000; z=rng.standard_normal(n); s=100+20*z; payoff=np.maximum(s-100,0); oracle=price(100,100,20,1)
res={'seed':2026,'n':n,'mean':float(s.mean()),'variance':float(s.var(ddof=1)), 'cdf_at_100':float((s<=100).mean()),'call_mc':float(payoff.mean()),'call_exact':oracle,'call_se':float(payoff.std(ddof=1)/np.sqrt(n)),'negative_probability_s0_10':float((10+20*z<0).mean()),'negative_probability_exact':cdf(-.5)}
ns=[100,1000,10000]; rms=[]
for m in ns:
    x=np.maximum(20*rng.standard_normal((100,m)),0).mean(axis=1); rms.append(float(np.sqrt(np.mean((x-oracle)**2))))
res['convergence']={'n':ns,'rmse':rms,'replications':100}
g=100*np.exp(-.5*.2**2+.2*z);res['gbm_mean']=float(g.mean());res['gbm_variance']=float(g.var(ddof=1))
(out/'results/results.json').write_text(json.dumps(res,indent=2)+'\n')
fig,ax=plt.subplots(figsize=(6,3));ax.hist(s,bins=70,density=True,alpha=.5,label='Simulated ABM');x=np.linspace(20,180,300);ax.plot(x,np.exp(-.5*((x-100)/20)**2)/(20*np.sqrt(2*np.pi)),label='Analytical density');ax.set(xlabel='Terminal price',ylabel='Density');ax.legend();fig.tight_layout();fig.savefig(out/'figures/density.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(6,3));ax.loglog(ns,rms,'o-',label='Observed RMSE');ax.loglog(ns,[rms[0]*np.sqrt(ns[0]/m) for m in ns],'--',label='Reference slope -1/2');ax.set(xlabel='Paths per replication',ylabel='Pricing RMSE');ax.legend();fig.tight_layout();fig.savefig(out/'figures/convergence.pdf');plt.close(fig)
print(json.dumps(res,indent=2))
