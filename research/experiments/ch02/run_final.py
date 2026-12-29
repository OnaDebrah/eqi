import json, pathlib, subprocess, tempfile, sys
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'evoquant/python'))
from evoquant.pricing.normal_numerics import fd_call, implied_vol, bridge_crossing
from evoquant.pricing.bachelier import price
out={}; p=price(100,100,20,1,.02)
out['fd']=[dict(width=w,cells=n,price=(v:=fd_call(100,100,20,1,.02,w,n)),error=abs(v-p)) for w in (4,8) for n in (80,160,320)]
rng=np.random.default_rng(20261204);out['noise']=[]
for n in (16,64,256,1024):
    x=np.column_stack((np.zeros(2000),np.cumsum(rng.normal(size=(2000,n))/np.sqrt(n),axis=1)))
    q=np.sum(np.diff(x+rng.normal(scale=.05,size=x.shape),axis=1)**2,axis=1)
    out['noise'].append(dict(n=n,mean=float(q.mean()),se=float(q.std(ddof=1)/np.sqrt(len(q))),theory=1+2*n*.05**2))
source='''#include <iostream>
#include <iomanip>
#include "evoquant/pricing/normal_numerics.hpp"
int main(){std::cout<<std::setprecision(17);for(double f:{-10.,0.,100.})for(double d:{-15.,0.,15.}){double k=f+d,p=evoquant::normal_price(f,k,20,1,.02);std::cout<<p<<" "<<evoquant::normal_implied_vol(f,k,p,1,.02)<<" "<<evoquant::normal_bridge_crossing(f,f+1,f+5,20,1)<<"\\n";}}'''
with tempfile.TemporaryDirectory() as tmp:
    s=pathlib.Path(tmp)/'a.cpp';s.write_text(source);exe=s.with_suffix('');subprocess.run(['c++','-std=c++20','-I',str(ROOT/'evoquant/cpp/include'),str(s),'-o',str(exe)],check=True);native=np.loadtxt(subprocess.check_output([str(exe)],text=True).splitlines())
py=np.array([[price(f,f+d,20,1,.02),implied_vol(f,f+d,price(f,f+d,20,1,.02),1,.02),bridge_crossing(f,f+1,f+5,20,1)] for f in (-10,0,100) for d in (-15,0,15)])
out['cross_language_max_abs']=np.max(abs(native-py),axis=0).tolist();out['analytic']=p
path=pathlib.Path(__file__).parent/'results/final.json';path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
