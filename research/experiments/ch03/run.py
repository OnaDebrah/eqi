import sys,json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(root/'evoquant/python'))
from evoquant.strategies.trend import crossover,breakout,evaluate
base=Path(__file__).parent
rng=np.random.default_rng(3032026); results={}
for scenario in ['positive','null','regime']:
    records={}
    for rep in range(100):
        drift={'positive':.0005,'null':0,'regime':np.where(np.arange(1000)//100%2==0,.0015,-.0015)}[scenario]
        p=np.exp(np.r_[0,np.cumsum(drift+rng.normal(0,.01,1000))])
        for name,s in [('always_long',np.ones(len(p))),('sma',crossover(p,20,100)),('breakout',breakout(p,55))]:
            for cost in [0,.001]:
                w,t=evaluate(p[200:],s[200:],cost)
                records.setdefault(f'{name}_{cost}',[]).append([w[-1],np.std(w[1:]/w[:-1]-1,ddof=1)*np.sqrt(252),t])
    results[scenario]={k:{'wealth':float(np.mean(v,axis=0)[0]),'volatility':float(np.mean(v,axis=0)[1]),'turnover':float(np.mean(v,axis=0)[2]),'wealth_se':float(np.std(v,axis=0,ddof=1)[0]/10)} for k,v in records.items()}
(base/'results/results.json').write_text(json.dumps(results,indent=2))
fig,ax=plt.subplots(figsize=(6,3)); x=np.arange(3)
for i,name in enumerate(['always_long','sma','breakout']): ax.bar(x+(i-1)*.25,[results[s][name+'_0.001']['wealth'] for s in results],.25,label=name)
ax.set_xticks(x,list(results)); ax.set_ylabel('Mean terminal wealth'); ax.legend(); fig.tight_layout(); fig.savefig(base/'figures/wealth.pdf')
