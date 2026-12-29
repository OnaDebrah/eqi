import json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(root/'evoquant/python'))
from evoquant.wealth import wealth
from evoquant.sampling import reproducible_multivariate_normal
p=Path(__file__).parent; rng=np.random.default_rng(20261203)
rows={k:[] for k in ('hold','monthly','annual')}
for i in range(200):
    r=np.expm1(reproducible_multivariate_normal(rng,[.005,.002],[[.0025,.0002],[.0002,.0004]],240))
    for name,every in [('hold',0),('monthly',1),('annual',12)]:
        v,real,t=wealth(r,[.5,.5],every,.001,np.full(240,.002))
        rows[name].append([v[-1],real[-1],np.std(v[1:]/v[:-1]-1,ddof=1)*np.sqrt(12),t.sum()])
a={k:np.array(v) for k,v in rows.items()}; result={k:dict(zip(['nominal','real','vol','turnover'],v.mean(0).tolist()),median_real=float(np.median(v[:,1]))) for k,v in a.items()}
for k in ('monthly','annual'):
    d=a[k][:,1]-a['hold'][:,1]; result[k]['paired_diff']=float(d.mean()); result[k]['paired_se']=float(d.std(ddof=1)/np.sqrt(len(d)))
(p/'results/results.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
fig,ax=plt.subplots(figsize=(6,3)); ax.boxplot([a[k][:,1] for k in a],tick_labels=list(a)); ax.set_ylabel('Terminal real wealth (initial = 1)'); fig.tight_layout(); fig.savefig(p/'figures/wealth.pdf')
