import sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT/'evoquant/python'))
from evoquant.efficiency import variance_ratio,ljung_box,runs,holm
rng=np.random.default_rng(5052026); results=[]
for n in (250,1000):
 for model in ('iid','ar_pos','ar_neg','garch'):
    rows=[]; pnl=[]
    for _ in range(500):
        z=rng.normal(size=n+500); x=z.copy()
        if model.startswith('ar'):
            phi=.15 if model=='ar_pos' else -.15
            for t in range(1,len(x)): x[t]=phi*x[t-1]+z[t]
        if model=='garch':
            v=1.
            for t in range(1,len(x)):
                v=.05+.1*x[t-1]**2+.85*v; x[t]=np.sqrt(v)*z[t]
        x=x[500:]; p=np.array([variance_ratio(x,q)[2] for q in (2,5,10,20)])
        rows.append([p[0]<.05,p[1]<.05,p[2]<.05,p[3]<.05,min(p)<.05,min(holm(p))<.05,ljung_box(x,10)[1]<.05,runs(x)[2]<.05])
        s=np.r_[0,np.sign(x[:-1])]; s=-s if model=='ar_neg' else s
        pnl.append(np.mean(s*x*.01-.001*np.abs(np.diff(s,prepend=0))))
    m=np.mean(rows,axis=0); results.append(dict(n=n,model=model,rejection=m.tolist(),se=np.sqrt(m*(1-m)/500).tolist(),daily_net=float(np.mean(pnl)),daily_net_se=float(np.std(pnl,ddof=1)/np.sqrt(500))))
path=Path(__file__).parent/'results/results.json'; path.write_text(json.dumps({'columns':['vr2','vr5','vr10','vr20','any','holm','lb10','runs'],'rows':results},indent=2)+'\n'); print(path.read_text())
