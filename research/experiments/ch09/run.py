import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'evoquant/python'))
from evoquant.numerical import integrate,heat
import numpy as np
from scipy.stats import norm
out={'ode':[], 'heat':[], 'calibration':[]}
for n in (10,20,40,80):
    out['ode'].append([n,*[float(abs(integrate(lambda t,y:-y,1,0,1,n,m)-np.exp(-1))) for m in ('euler','midpoint','rk4')]])
for n in (10,20,40):
    row=[n]
    for theta in (0,.5,1):
        x,y=heat(n,n*n,.1,theta); row.append(float(max(abs(y-np.exp(-np.pi**2*.1)*np.sin(np.pi*x)))))
    out['heat'].append(row)
def call(k,t,s):
    d=(np.log(100/k)+(.02+s*s/2)*t)/(s*np.sqrt(t)); return 100*norm.cdf(d)-k*np.exp(-.02*t)*norm.cdf(d-s*np.sqrt(t)),100*norm.pdf(d)*np.sqrt(t)
for k in (80,100,120):
 for t in (.25,1):
  for true in (.15,.4):
   target=call(k,t,true)[0]
   for method in ('bisect','newton','safe'):
    a,b=.001,3.; s=.3 if method!='bisect' else (a+b)/2; ok=False
    for i in range(1,101):
     p,v=call(k,t,s); f=p-target
     if abs(f)<1e-10: ok=True; break
     if f>0: b=s
     else: a=s
     z=s-f/v if v>0 else np.nan
     if method=='bisect' or (method=='safe' and not a<z<b): z=(a+b)/2
     if not np.isfinite(z) or z<=0: break
     s=z
    out['calibration'].append(dict(k=k,t=t,true=true,method=method,success=ok,iterations=i,error=abs(s-true)))
Path(__file__).with_name('results').joinpath('results.json').write_text(json.dumps(out,indent=2))
print(out['ode'],out['heat']); print([(m,sum(r['success'] for r in out['calibration'] if r['method']==m)) for m in ('bisect','newton','safe')])
