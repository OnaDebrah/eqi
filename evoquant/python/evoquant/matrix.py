"""Educational dense linear algebra kernels; float64, real inputs."""
import numpy as np
from .errors import ConvergenceError


def cholesky(a):
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not a.size or not np.isfinite(a).all() or not np.array_equal(a, a.T):
        raise ValueError('finite symmetric square matrix required')
    l = np.zeros_like(a)
    for i in range(len(a)):
        for j in range(i+1):
            v = a[i,j] - l[i,:j] @ l[j,:j]
            if i == j:
                if v <= 0: raise ValueError('nonpositive pivot')
                l[i,j] = np.sqrt(v)
            else: l[i,j] = v/l[j,j]
    return l


def qr_solve(a,b):
    a,b = np.asarray(a,float),np.asarray(b,float)
    if a.ndim != 2 or a.shape[0]<a.shape[1] or not a.shape[1] or b.shape != (a.shape[0],) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('invalid least squares inputs')
    if np.linalg.matrix_rank(a) != a.shape[1]: raise ValueError('rank deficient')
    q,r = np.linalg.qr(a,mode='reduced')
    return np.linalg.solve(r,q.T@b)


def shrink(a,weight):
    a=np.asarray(a,float)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or not a.size or not np.isfinite(a).all() or not np.allclose(a,a.T) or not 0<=weight<=1: raise ValueError('invalid covariance or weight')
    a=(a+a.T)/2
    if np.linalg.eigvalsh(a)[0]<-1e-12*max(1,np.linalg.norm(a,2)): raise ValueError('not PSD')
    return (1-weight)*a+weight*np.trace(a)/len(a)*np.eye(len(a))


def pca(x,k):
    x=np.asarray(x,float)
    if x.ndim!=2 or len(x)<2 or not np.isfinite(x).all() or not isinstance(k,(int,np.integer)) or not 1<=k<=min(x.shape[1],len(x)-1): raise ValueError('invalid PCA inputs')
    _,s,v=np.linalg.svd(x-x.mean(axis=0),full_matrices=False)
    return s[:k]**2/(len(x)-1),v[:k].T


def cg(a,b,tol=1e-10,maxiter=None):
    a,b=np.asarray(a,float),np.asarray(b,float)
    cholesky(a)
    if b.shape!=(len(a),) or not np.isfinite(b).all() or not np.isfinite(tol) or tol<=0: raise ValueError('invalid CG inputs')
    limit=10*len(a) if maxiter is None else maxiter
    if not isinstance(limit,int) or limit<1: raise ValueError('invalid iteration limit')
    x=np.zeros_like(b); r=b.copy(); p=r.copy(); rr=r@r
    target=tol*np.linalg.norm(b)
    for i in range(limit):
        if np.sqrt(rr)<=target:
            if np.linalg.norm(b-a@x)<=target: return x,i
            r=b-a@x; p=r.copy(); rr=r@r
        ap=a@p; alpha=rr/(p@ap); x+=alpha*p; r-=alpha*ap
        new=r@r; p=r+(new/rr)*p; rr=new
    if np.linalg.norm(b-a@x)<=target: return x,limit
    raise ConvergenceError('CG did not converge')
