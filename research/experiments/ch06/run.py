from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'evoquant/python'))
from evoquant.strategies.behaviour import adjust_price
rng=np.random.default_rng(6062026)
rows={(s,d,c):[] for s in (.5,1.,1.5) for d in (1,-1) for c in (0.,.001)}
for _ in range(500):
    news=rng.normal(0,.01,1200)
    for s in (.5,1.,1.5):
        _,p=adjust_price(news,s); r=np.diff(p[200:])
        for d in (1,-1):
            w=d*np.sign(r[:-1]); t=np.abs(np.diff(np.r_[0.,w])); gross=w*r[1:]
            for c in (0.,.001): rows[s,d,c].append([(gross-c*t).mean(),t.mean()])
out=[]
for (s,d,c),v in rows.items():
    a=np.array(v); out.append(dict(speed=s,direction=d,cost=c,mean_bp=float(a[:,0].mean()*1e4),se_bp=float(a[:,0].std(ddof=1)/np.sqrt(500)*1e4),turnover=float(a[:,1].mean())))
root=Path(__file__).parent
(root/'results/results.json').write_text(json.dumps(out,indent=2)+'\n')
with (root/'results/table.tex').open('w') as f:
    for x in out: f.write(f"{x['speed']:.1f} & {x['direction']:+d} & {x['cost']*1e4:.0f} & {x['mean_bp']:.3f} & {x['se_bp']:.3f} & {x['turnover']:.3f} \\\\\n")
print(json.dumps(out,indent=2))
