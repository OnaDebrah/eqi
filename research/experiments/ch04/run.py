import json,sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(root/'evoquant/python'))
from evoquant.strategies.value import sector_score
rng=np.random.default_rng(4042026); sectors=np.repeat(np.arange(5),20)
rows=[]
for _ in range(200):
    z=rng.normal(size=100); d=rng.random(100)<.2
    x=z[:,None]+rng.normal(size=(100,2))+d[:,None]
    r=.06+.04*z-.12*d+rng.normal(0,.15,100)
    scores=[sector_score(x[:,[0]],sectors),sector_score(x[:,[1]],sectors),sector_score(x,sectors),sector_score(np.where(d[:,None],np.nan,x),sectors)]
    vals=[r.mean()]
    for score in scores:
        idx=[]
        for g in range(5):
            i=np.flatnonzero((sectors==g)&np.isfinite(score)); idx.extend(i[np.argsort(score[i],kind='stable')[-4:]])
        vals.append(r[idx].mean())
    rows.append((1+np.array(vals))*.999-1)
a=np.array(rows); names=['Equal weight','Earnings','Book','Composite','Quality screen']; result={n:{'mean':float(a[:,i].mean()),'paired_se':float((a[:,i]-a[:,0]).std(ddof=1)/np.sqrt(len(a))),'difference':float((a[:,i]-a[:,0]).mean())} for i,n in enumerate(names)}
p=Path(__file__).parent; (p/'results/results.json').write_text(json.dumps(result,indent=2)+'\n'); print(result)
fig,ax=plt.subplots(figsize=(6,3)); ax.bar(names,a.mean(axis=0)*100); ax.set_ylabel('Mean net return (%)'); ax.tick_params(axis='x',rotation=20); fig.tight_layout(); fig.savefig(p/'figures/value.pdf')
