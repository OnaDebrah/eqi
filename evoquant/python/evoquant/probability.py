"""Reference probability kernels; losses use positive adverse values."""
import numpy as np
from scipy.special import ndtr, ndtri

def normal_tail(z):
    return ndtr(-np.asarray(z, dtype=float))

def normal_quantile(p):
    p=np.asarray(p,dtype=float)
    if not np.all((p>0)&(p<1)): raise ValueError('interior probability required')
    return ndtri(p)

def empirical_es(losses, alpha):
    x=np.sort(np.asarray(losses,dtype=float))[::-1]
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all() or not 0<alpha<1: raise ValueError('invalid inputs')
    mass=len(x)*(1-alpha); k=min(int(mass),len(x)-1)
    return float((x[:k].sum()+(mass-k)*x[k])/mass)

def gpd_quantile(p, scale, shape):
    if not np.isfinite([p,scale,shape]).all() or not 0<p<1 or scale<=0: raise ValueError('invalid inputs')
    z=-np.log1p(-p)
    return float(scale*z if shape==0 else scale*np.expm1(shape*z)/shape)

def online_moments(values):
    n=0; mean=0.; m2=0.
    for x in values:
        if not np.isfinite(x): raise ValueError('nonfinite observation')
        n+=1; d=x-mean; mean+=d/n; m2+=d*(x-mean)
    if n<2: raise ValueError('two observations required')
    return mean,m2/(n-1)
