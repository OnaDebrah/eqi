from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'evoquant/python'))
from evoquant.efficiency import variance_ratio
rng=np.random.default_rng(5502026); out={}
for model in ['gaussian','student','break','noise']:
    rows=[]
    for _ in range(500):
        x=rng.normal(size=1000)
        if model=='student': x=rng.standard_t(5,1000)*np.sqrt(3/5)
        if model=='break': x*=np.repeat([.5,1.5],500)
        if model=='noise': x+=np.diff(rng.normal(0,.5,1001))
        rows.append([variance_ratio(x,q) for q in (2,10)])
    a=np.array(rows); p=(a[:,:,2]<.05).mean(axis=0)
    out[model]={'mean_vr':a[:,:,0].mean(axis=0).tolist(),'rejection':p.tolist(),'se':np.sqrt(p*(1-p)/500).tolist()}
Path(__file__).with_name('results').joinpath('final.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
