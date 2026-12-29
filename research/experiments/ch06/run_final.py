from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'evoquant/python'))
from evoquant.strategies.behaviour_advanced import clearing_market
from evoquant.strategies.behaviour import sign_policy
rng=np.random.default_rng(6602026)
rows={str(b):[] for b in [0,.5,1.5]}
for news in rng.normal(0,.01,(300,1200)):
    for b in [0,.5,1.5]:
        _,p=clearing_market(news,b)
        net,t=sign_policy(p[200:]); rows[str(b)].append([net.mean()*1e4,t.mean()])
base=np.array(rows['0'])[:,0]; result={}
for b,values in rows.items():
    a=np.array(values); d=a[:,0]-base
    result[b]={'net_bp':float(a[:,0].mean()),'turnover':float(a[:,1].mean()),'paired_bp':float(d.mean()),'paired_se':float(d.std(ddof=1)/np.sqrt(len(d)))}
Path(__file__).with_name('results').joinpath('final.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
