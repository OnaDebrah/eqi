import sys,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[3];sys.path.insert(0,str(root/'evoquant/python'))
from evoquant.strategies.pairs import fit_pair,cointegration,backtest
out={}
for scenario in ['stable','independent','break']:
    rows=[]
    for seed in range(28000,28060):
        rng=np.random.default_rng(seed); x=4.5+np.cumsum(rng.normal(0,.012,1000)); e=np.zeros(1000)
        for i in range(1,1000): e[i]=.94*e[i-1]+rng.normal(0,.012)
        y=.3+.95*x+e
        if scenario=='independent': y=4.5+np.cumsum(rng.normal(0,.012,1000))
        if scenario=='break': y=y+.0015*np.maximum(np.arange(1000)-700,0)
        a,b,res=fit_pair(y[:400],x[:400]); p=cointegration(y[:400],x[:400])[1]; z=(y[400:]-a-b*x[400:])/res.std(ddof=2)
        r=backtest(np.exp(np.column_stack([y[400:],x[400:]])),z,np.full(600,b))['equity'][-1]-1
        rows.append([r,r if p<=.05 else 0,p<=.05])
    a=np.array(rows);out[scenario]={'acceptance':float(a[:,2].mean()),'ungated_mean':float(a[:,0].mean()),'gated_mean':float(a[:,1].mean()),'ungated_se':float(a[:,0].std(ddof=1)/np.sqrt(60)),'gated_se':float(a[:,1].std(ddof=1)/np.sqrt(60)),'ungated_loss':float((a[:,0]<0).mean()),'gated_loss':float((a[:,1]<0).mean())}
path=Path(__file__).parent/'results/final.json';path.write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
