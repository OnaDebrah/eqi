import json
from pathlib import Path
import numpy as np
rng=np.random.default_rng(8082026)
out={'seed':8082026,'replications':100,'solver':[],'covariance':[],'pca':[]}
for k in [1e2,1e4,1e6,1e8]:
    errors={m:[] for m in ['normal','qr','svd']}; residuals={m:[] for m in errors}
    for _ in range(100):
        u=np.linalg.qr(rng.normal(size=(80,12)))[0]; v=np.linalg.qr(rng.normal(size=(12,12)))[0]
        a=(u*np.geomspace(1,1/k,12))@v.T; x=rng.normal(size=12); b=a@x
        q,r=np.linalg.qr(a)
        for m,solve in [('normal',lambda:np.linalg.solve(a.T@a,a.T@b)),('qr',lambda:np.linalg.solve(r,q.T@b)),('svd',lambda:np.linalg.lstsq(a,b,rcond=None)[0])]:
            try: z=solve()
            except np.linalg.LinAlgError: continue
            errors[m].append(np.linalg.norm(z-x)/np.linalg.norm(x)); residuals[m].append(np.linalg.norm(a@z-b)/np.linalg.norm(b))
    out['solver'].append(dict(kappa=k,methods={m:dict(error=float(np.median(e)),residual=float(np.median(residuals[m])),failures=100-len(e)) for m,e in errors.items()}))
v=np.ones(30)/np.sqrt(30); eye=np.eye(30); cov=eye+3*np.outer(v,v)
for t in [20,60,200]:
    errors=[]
    for _ in range(100):
        x=rng.multivariate_normal(np.zeros(30),cov,size=t); s=np.cov(x,rowvar=False); d,u=np.linalg.eigh(s)
        errors.append([np.linalg.norm(z-cov,'fro')/np.linalg.norm(cov,'fro') for z in [s,.7*s+.3*np.trace(s)/30*eye,(u*np.maximum(d,.5))@u.T]])
    e=np.array(errors); out['covariance'].append(dict(t=t,mean=e.mean(0).tolist(),se=(e.std(0,ddof=1)/10).tolist()))
for spike in [.5,2,8]:
    for t in [30,120,480]:
        vals=[]
        for _ in range(100):
            x=rng.normal(size=(t,30))+np.sqrt(spike)*rng.normal(size=(t,1))*v
            u=np.linalg.eigh(np.cov(x,rowvar=False))[1][:,-1]; vals.append((u@v)**2)
        out['pca'].append(dict(spike=spike,t=t,mean=float(np.mean(vals)),se=float(np.std(vals,ddof=1)/10)))
Path(__file__).with_name('results').joinpath('results.json').write_text(json.dumps(out,indent=2)+'\n')
