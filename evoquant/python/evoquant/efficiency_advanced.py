"""Reference diagnostics for prespecified stationary moment processes."""
import numpy as np
from scipy.stats import chi2

def hac(x, lag):
    x=np.asarray(x,float)
    if x.ndim==1: x=x[:,None]
    if x.ndim!=2 or len(x)<2 or not x.shape[1] or not np.isfinite(x).all() or not isinstance(lag,(int,np.integer)) or not 0<=lag<len(x):
        raise ValueError('invalid moments or bandwidth')
    u=x-x.mean(axis=0); n=len(u); a=u.T@u/n
    for j in range(1,lag+1):
        g=u[j:].T@u[:-j]/n
        a+=(1-j/(lag+1))*(g+g.T)
    return a

def moment_test(x,lag):
    x=np.asarray(x,float)
    if x.ndim==1: x=x[:,None]
    a=hac(x,lag)
    if np.linalg.matrix_rank(a)<a.shape[0]: raise ValueError('singular covariance')
    m=x.mean(axis=0); j=float(len(x)*m@np.linalg.solve(a,m))
    return j,float(chi2.sf(j,len(m)))
