import json, math, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'evoquant/python'))
from evoquant.pricing.normal_numerics import implied_vol
from evoquant.pricing.bachelier import price
rng=np.random.default_rng(20261203)
exact=20/math.sqrt(2*math.pi)
errors=[]
for i in range(200):
    z=rng.normal(size=2000); y=20*np.maximum(z,0); a=rng.normal(size=1000)
    errors.append([y.mean()-exact,10*np.abs(a).mean()-exact,(y-10*z).mean()-exact])
e=np.array(errors)
q=[]
for n in [16,64,256]:
    v=(rng.normal(size=(2000,n))**2/n).sum(axis=1)
    q.append([n,float(v.mean()),float(v.var(ddof=1)),2/n])
x=np.column_stack([np.zeros(20000),np.cumsum(rng.normal(size=(20000,16))/4,axis=1)])
hit=(x.max(axis=1)>=1); p=np.exp(-2*np.maximum(1-x[:,:-1],0)*np.maximum(1-x[:,1:],0)*16)
bridge=1-np.prod(1-p,axis=1)
res={'rmse':np.sqrt((e**2).mean(axis=0)).tolist(),'bias':e.mean(axis=0).tolist(),'replications':200,'quadratic_variation':q,'barrier':[float(hit.mean()),float(bridge.mean()),math.erfc(1/math.sqrt(2)),float(bridge.std(ddof=1)/math.sqrt(len(bridge)))],'max_vol_error':max(abs(implied_vol(f,k,price(f,k,15,1),1)-15) for f in [-10,0,10] for k in [-20,0,20])}
(Path(__file__).parent/'results/expanded.json').write_text(json.dumps(res,indent=2)+'\n');print(res)
