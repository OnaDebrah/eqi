import sys,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[3];sys.path.insert(0,str(root/'evoquant/python'))
from evoquant.strategies.trend_advanced import breakout_stream
from evoquant.strategies.trend import evaluate
rng=np.random.default_rng(3302026); result={}
for scenario in ('martingale','regime'):
    rows={n:[] for n in (20,55,100)}
    for _ in range(100):
        drift=-.01**2/2 if scenario=='martingale' else np.where(np.arange(1000)//100%2==0,.0015,-.0015)
        p=np.exp(np.r_[0,np.cumsum(drift+rng.normal(0,.01,1000))])
        for n in rows:
            s=breakout_stream(p,n); a=s[:200].mean(); w,t=evaluate(p[200:],s[200:],.001)
            b=(1-.001*a)*np.prod(1+a*(p[202:]/p[201:-1]-1))
            rows[n].append([w[-1],b,w[-1]-b,a,t])
    result[scenario]={n:dict(zip(['wealth','benchmark','difference','formation_exposure','turnover','difference_se'],[*np.mean(v,axis=0),np.std(v,axis=0,ddof=1)[2]/10])) for n,v in rows.items()}
Path(__file__).with_name('results').joinpath('final.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(6,3)); x=np.arange(3)
for i,(k,v) in enumerate(result.items()):
    ax.errorbar(x+(i-.5)*.12,[100*z['difference'] for z in v.values()],yerr=[196*z['difference_se'] for z in v.values()],fmt='o',capsize=3,label=k)
ax.axhline(0,color='gray',linewidth=.8); ax.set_xticks(x,['20','55','100']); ax.set_xlabel('Breakout window (sessions)'); ax.set_ylabel('Paired wealth difference (pp)'); ax.legend(); fig.tight_layout(); fig.savefig(Path(__file__).with_name('figures')/'final.pdf')
