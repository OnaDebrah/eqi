from pathlib import Path
import sys,json
import numpy as np
from scipy.stats import norm,t,genpareto
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'evoquant/python'))
from evoquant.probability import empirical_es,gpd_quantile
rng=np.random.default_rng(7072026); a=.99; df=5; s=np.sqrt(3/5); q=t.ppf(a,df); truth=np.array([s*q,s*(df+q*q)/(df-1)*t.pdf(q,df)/(1-a)])
rows={k:[] for k in ['Gaussian','Student-t oracle df','Empirical','GPD']}
for x in rng.standard_t(df,(300,2000))*s:
    m=x.mean(); sd=x.std(ddof=1); z=norm.ppf(a)
    rows['Gaussian'].append([m+sd*z,m+sd*norm.pdf(z)/(1-a)])
    rows['Student-t oracle df'].append(m+sd*truth)
    rows['Empirical'].append([np.quantile(x,a),empirical_es(x,a)])
    u=np.quantile(x,.95); y=x[x>u]-u; shape,_,scale=genpareto.fit(y,floc=0); v=u+gpd_quantile(1-(1-a)/(len(y)/len(x)),scale,shape)
    rows['GPD'].append([v,(v+scale-shape*u)/(1-shape) if shape<1 else np.nan])
result={'truth':truth.tolist(),'tail':{}}
for k,v in rows.items():
    d=np.array(v)-truth; result['tail'][k]={'bias':np.nanmean(d,axis=0).tolist(),'rmse':np.sqrt(np.nanmean(d*d,axis=0)).tolist(),'finite_es':int(np.isfinite(d[:,1]).sum())}
z=rng.normal(size=(300,2000)); plain=np.exp(z).mean(axis=1); anti=np.cosh(z[:,:1000]).mean(axis=1); result['mc']={k:float(np.sqrt(np.mean((v-np.exp(.5))**2))) for k,v in [('plain',plain),('antithetic',anti)]}
Path(__file__).with_name('results').joinpath('results.json').write_text(json.dumps(result,indent=2)+'\n'); print(result)
