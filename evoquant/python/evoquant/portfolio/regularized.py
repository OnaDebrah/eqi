"""Regularized allocation reference kernels."""
import numpy as np
from .markowitz import minimum_variance

def shrink_covariance(returns, strength):
    x=np.asarray(returns,float)
    if x.ndim!=2 or x.shape[0]<2 or x.shape[1]<1 or not np.isfinite(x).all() or not 0<strength<=1:
        raise ValueError('invalid observations or shrinkage')
    z=x-x.mean(axis=0)
    s=z.T@z/(len(x)-1)
    scale=np.trace(s)/s.shape[0]
    if scale<=0: raise ValueError('zero total variance')
    return (1-strength)*s+strength*scale*np.eye(s.shape[0])

def regularized_gmv(returns,strength):
    return minimum_variance(shrink_covariance(returns,strength))
