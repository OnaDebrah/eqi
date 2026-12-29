import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'evoquant/python'))
from evoquant.numerical_advanced import adaptive_rk4,diffusion
out={'adaptive':[],'diffusion':[]}
for tol in [1e-4,1e-6,1e-8]:
    y,a,r=adaptive_rk4(lambda t,y:y*(1-y),.1,0.,5.,tol,tol)
    out['adaptive'].append(dict(tol=tol,error=float(abs(y-1/(1+9*np.exp(-5)))),accepted=a,rejected=r))
for n in [10,20,40,80]:
    row={'n':n}
    for theta in [0.,.5,1.]:
        x,y=diffusion(lambda x:np.sin(np.pi*x)+.3*np.sin(3*np.pi*x),n,n*n,.1,theta)
        exact=np.exp(-np.pi**2*.1)*np.sin(np.pi*x)+.3*np.exp(-9*np.pi**2*.1)*np.sin(3*np.pi*x)
        row[str(theta)]=float(np.max(abs(y-exact)))
    out['diffusion'].append(row)
x,y=diffusion(lambda x:x,20,10,.1,left=lambda t:t,right=lambda t:1+t,source=lambda x,t:1.)
out['manufactured_error']=float(np.max(abs(y-x-.1)))
Path(__file__).with_name('results').joinpath('advanced.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
