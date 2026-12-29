"""Random-walk diagnostics; asymptotic tests, not trading recommendations."""
import numpy as np
from scipy.stats import norm, chi2

def _series(x):
    x=np.asarray(x,dtype=float)
    if x.ndim!=1 or len(x)<3 or not np.isfinite(x).all():
        raise ValueError('finite one-dimensional series required')
    return x

def variance_ratio(x,q):
    """Overlapping, finite-sample corrected Lo--MacKinlay VR and robust z."""
    x=_series(x); n=len(x)
    if not isinstance(q,(int,np.integer)) or not 2<=q<n:
        raise ValueError('invalid horizon')
    u=x-x.mean(); ss=u@u
    if ss<=0: raise ValueError('constant series')
    sums=np.convolve(u,np.ones(q),mode='valid')
    vr=(sums@sums)/(q*(n-q+1)*(1-q/n))/(ss/(n-1))
    delta=sum((2*(q-j)/q)**2 * ((u[j:]**2)@(u[:-j]**2))/ss**2 for j in range(1,q))
    if delta<=0: raise ValueError('degenerate robust variance')
    z=(vr-1)/np.sqrt(delta)
    return float(vr),float(z),float(2*norm.sf(abs(z)))

def ljung_box(x,h):
    x=_series(x); n=len(x)
    if not isinstance(h,(int,np.integer)) or not 1<=h<n: raise ValueError('invalid lag')
    u=x-x.mean(); ss=u@u
    if ss<=0: raise ValueError('constant series')
    stat=n*(n+2)*sum(((u[j:]@u[:-j])/ss)**2/(n-j) for j in range(1,h+1))
    return float(stat),float(chi2.sf(stat,h))

def runs(x):
    """Normal approximation for signs relative to zero; zeros omitted."""
    x=_series(x); s=x[x!=0]>0; n=len(s); a=int(s.sum()); b=n-a
    if min(a,b)<2: raise ValueError('insufficient signs')
    r=1+np.count_nonzero(s[1:]!=s[:-1]); m=1+2*a*b/n
    v=2*a*b*(2*a*b-n)/(n*n*(n-1))
    z=(r-m)/np.sqrt(v)
    return int(r),float(z),float(2*norm.sf(abs(z)))

def holm(p):
    p=np.asarray(p,float)
    if p.ndim!=1 or not np.isfinite(p).all() or np.any((p<0)|(p>1)): raise ValueError('invalid p-values')
    idx=np.argsort(p,kind='stable'); out=np.empty_like(p)
    out[idx]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[idx]))
    return out
