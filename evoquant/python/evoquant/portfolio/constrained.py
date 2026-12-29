"""Small dense reference optimizers; not an execution engine."""
import numpy as np
from scipy.optimize import minimize
from ..errors import SolverError
from .markowitz import _inputs

def allocate(mu,cov,previous,gamma=1.,radius=0.,cost=0.,turnover=2.):
    m,s=_inputs(mu,cov); p=np.asarray(previous,float); n=len(m)
    if p.shape!=m.shape or not np.isfinite(p).all() or min(p)<0 or abs(p.sum()-1)>1e-8 or not np.isfinite([gamma,radius,cost,turnover]).all() or gamma<=0 or min(radius,cost,turnover)<0: raise ValueError('invalid allocation parameters')
    q=s+radius*np.eye(n)
    def obj(z):
        w=z[:n]; return gamma/2*w@q@w-m@w+cost*z[n:].sum()
    def jac(z): return np.r_[gamma*q@z[:n]-m,np.full(n,cost)]
    def slack(z):
        w,u=z[:n],z[n:]; return np.r_[u-w+p,u+w-p,turnover-u.sum()]
    r=minimize(obj,np.r_[p,np.zeros(n)],jac=jac,bounds=[(0,1)]*n+[(0,2)]*n,constraints=[{'type':'eq','fun':lambda z:z[:n].sum()-1},{'type':'ineq','fun':slack}],method='SLSQP',options={'ftol':1e-12,'maxiter':500})
    if not r.success or min(slack(r.x)) < -1e-7 or abs(r.x[:n].sum()-1)>1e-7: raise SolverError(r.message)
    return r.x[:n]
