import json,sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'evoquant/python'))
from evoquant.portfolio.markowitz import minimum_variance
from evoquant.portfolio.regularized import regularized_gmv
from evoquant.sampling import cholesky_multivariate_normal
rng=np.random.default_rng(20261203)
rows=[]
for n in (10,30,60):
    v=np.linspace(.1,.3,n); cov=np.outer(v,v)*(.3+.7*np.eye(n)); oracle=minimum_variance(cov); base=oracle@cov@oracle
    vals={k:[] for k in ('equal','shrinkage','oracle')+ (('sample',) if n<60 else ())}
    for _ in range(100):
        x=cholesky_multivariate_normal(rng,np.zeros(n),cov,60); y=cholesky_multivariate_normal(rng,np.zeros(n),cov,120)
        ws={'equal':np.ones(n)/n,'shrinkage':regularized_gmv(x,.2),'oracle':oracle}
        if n<60: ws['sample']=minimum_variance(np.cov(x,rowvar=False))
        for k,w in ws.items(): vals[k].append([w@cov@w/base,np.var(y@w,ddof=1)/base])
    for k,a in vals.items():
        a=np.array(a); rows.append(dict(n=n,method=k,population=float(a[:,0].mean()),se=float(a[:,0].std(ddof=1)/10),test=float(a[:,1].mean()),test_se=float(a[:,1].std(ddof=1)/10)))
p=Path(__file__).parent
(p/'results/expansion.json').write_text(json.dumps(rows,indent=2))
fig,ax=plt.subplots(figsize=(6,3.4))
for k in ('equal','shrinkage','oracle','sample'):
    a=[r for r in rows if r['method']==k]; ax.errorbar([r['n'] for r in a],[r['population'] for r in a],yerr=[1.96*r['se'] for r in a],marker='o',label=k)
ax.set(xlabel='Assets (60 training observations)',ylabel='Population variance / oracle');ax.legend();fig.tight_layout();fig.savefig(p/'figures/regularization.pdf')
print(json.dumps(rows,indent=2))
