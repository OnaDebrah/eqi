"""Reference valuation and cross-sectional ranking kernels."""
import numpy as np
from scipy.stats import rankdata

def dcf(cashflows, rate, growth):
    x=np.asarray(cashflows,float)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all() or not np.isfinite([rate,growth]).all() or rate<=growth or growth<=-1 or rate<=-1:
        raise ValueError('invalid DCF inputs')
    return float(np.sum(x/(1+rate)**np.arange(1,len(x)+1))+x[-1]*(1+growth)/(rate-growth)/(1+rate)**len(x))

def sector_score(values, sectors):
    """Average within-sector percentile ranks; complete cases only."""
    x=np.asarray(values,float); s=np.asarray(sectors)
    if x.ndim!=2 or x.shape[1]==0 or s.shape!=(len(x),): raise ValueError('shape mismatch')
    out=np.full(len(x),np.nan)
    for group in np.unique(s):
        idx=np.flatnonzero((s==group)&np.isfinite(x).all(axis=1))
        if len(idx): out[idx]=np.mean((rankdata(x[idx],axis=0)-.5)/len(idx),axis=1)
    return out

def margin(price, value):
    if not np.isfinite([price,value]).all() or price<0 or value<=0: raise ValueError('invalid price/value')
    return 1-price/value
