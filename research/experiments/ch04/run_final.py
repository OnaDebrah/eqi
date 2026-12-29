from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'evoquant/python'))
from evoquant.strategies.value import sector_score
rng=np.random.default_rng(4402026)
settings=[(0,1),(.5,.5),(.7,.8),(.9,.9),(1,1)]
rows=[[] for _ in settings]; sectors=np.repeat(np.arange(5),20)
for _ in range(500):
    z=rng.normal(size=100); d=rng.random(100)<.2
    x=z[:,None]+d[:,None]+rng.normal(size=(100,2)); u=rng.random(100)
    gross=np.exp(.06+.04*z-.12*d+.15*rng.normal(size=100)-.15**2/2)
    score=sector_score(x,sectors)
    for j,(sens,spec) in enumerate(settings):
        flag=u<np.where(d,sens,1-spec)
        idx=np.concatenate([a[np.argsort(score[a],kind='stable')[-4:]] for s in range(5) for a in [np.flatnonzero((sectors==s)&~flag)]])
        rows[j].append([.999*gross[idx].mean()-1,d[idx].mean(),len(idx)] if len(idx) else [0,0,0])
a=np.array(rows); out=[]
for j,(sens,spec) in enumerate(settings):
    diff=a[j,:,0]-a[0,:,0]
    out.append(dict(sensitivity=sens,specificity=spec,mean_return=a[j,:,0].mean(),difference=diff.mean(),se=diff.std(ddof=1)/np.sqrt(len(diff)),distress=a[j,:,1].mean(),selected=a[j,:,2].mean()))
p=Path(__file__).parent/'results/final.json'; p.write_text(json.dumps(out,indent=2)+'\n'); print(p.read_text())
rng=np.random.default_rng(4402027)
m=np.log(.06); v=.25**2
values=5*np.exp(-rng.normal(m,np.sqrt(v),100000))
result=dict(n=len(values),mean=float(values.mean()),se=float(values.std(ddof=1)/np.sqrt(len(values))),median=float(np.median(values)),exact_mean=float(5*np.exp(-m+v/2)),exact_sd=float(5*np.exp(-m+v/2)*np.sqrt(np.expm1(v))))
(Path(__file__).parent/'results/valuation.json').write_text(json.dumps(result,indent=2)+'\n'); print(result)
