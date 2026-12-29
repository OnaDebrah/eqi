"""Formation-only selection and online diagnostics."""
import numpy as np

def bh(pvalues, alpha=.05):
    p=np.asarray(pvalues,float)
    if p.ndim!=1 or not np.isfinite(p).all() or np.any((p<0)|(p>1)) or not 0<alpha<1: raise ValueError('invalid p-values')
    order=np.argsort(p,kind='stable'); passed=np.flatnonzero(p[order]<=alpha*np.arange(1,len(p)+1)/max(1,len(p)))
    result=np.zeros(len(p),bool)
    if len(passed): result[order[:passed[-1]+1]]=True
    return result

def cusum(scores, allowance=.5, threshold=5.):
    z=np.asarray(scores,float)
    if z.ndim!=1 or not np.isfinite(z).all() or allowance<0 or threshold<=0: raise ValueError('invalid CUSUM')
    up=down=0.; alarms=np.zeros(len(z),bool)
    for i,x in enumerate(z):
        up=max(0.,up+x-allowance); down=max(0.,down-x-allowance)
        alarms[i]=max(up,down)>=threshold
        if alarms[i]: up=down=0.
    return alarms

def net_exposure(matrix, allocations):
    h,a=np.asarray(matrix,float),np.asarray(allocations,float)
    if h.ndim!=2 or a.shape!=(h.shape[1],) or not np.isfinite(h).all() or not np.isfinite(a).all(): raise ValueError('invalid exposures')
    return h@a
