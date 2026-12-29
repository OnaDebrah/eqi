"""Educational adaptive integration and one-dimensional diffusion solvers."""
import numpy as np
from scipy.linalg import solve_banded
from .errors import ConvergenceError
from .numerical import integrate

def adaptive_rk4(f, y0, t0, t1, atol=1e-8, rtol=1e-6):
    if not np.isfinite([t0,t1,atol,rtol]).all() or t1<=t0 or atol<=0 or rtol<0:
        raise ValueError('invalid integration parameters')
    y=np.asarray(y0,dtype=float); t=t0; h=(t1-t0)/10; accepted=rejected=0
    if not np.isfinite(y).all(): raise ValueError('invalid initial state')
    for _ in range(100000):
        end=min(t+h,t1); h=end-t
        if h<=0: raise ConvergenceError('step underflow')
        coarse=integrate(f,y,t,end,1); fine=integrate(f,y,t,end,2)
        err=np.max(np.abs(fine-coarse)/15/(atol+rtol*np.maximum(np.abs(y),np.abs(fine))))
        if err<=1:
            y=fine; t=end; accepted+=1
            if t==t1: return y,accepted,rejected
        else: rejected+=1
        h*=np.clip(.9*max(err,1e-16)**(-.2),.2,5.)
    raise ConvergenceError('step limit')

def diffusion(initial,n,steps,T,theta=.5,kappa=1.,left=lambda t:0.,right=lambda t:0.,source=lambda x,t:0.):
    if not isinstance(n,int) or not isinstance(steps,int) or n<2 or steps<1 or not np.isfinite([T,theta,kappa]).all() or T<=0 or kappa<=0 or not 0<=theta<=1:
        raise ValueError('invalid grid')
    dt=T/steps; r=kappa*dt*n*n
    if theta<.5 and r>1/(2*(1-2*theta)): raise ValueError('unstable grid')
    x=np.arange(1,n)/n; y=np.asarray(initial(x),dtype=float)
    if y.shape!=x.shape or not np.isfinite(y).all(): raise ValueError('invalid initial data')
    ab=np.zeros((3,n-1)); ab[1]=1+2*theta*r; ab[0,1:]=-theta*r; ab[2,:-1]=-theta*r
    for j in range(steps):
        t=j*dt; old=np.r_[left(t),y,right(t)]
        rhs=y+(1-theta)*r*(old[:-2]-2*y+old[2:])+dt*((1-theta)*np.asarray(source(x,t))+theta*np.asarray(source(x,t+dt)))
        rhs[0]+=theta*r*left(t+dt); rhs[-1]+=theta*r*right(t+dt)
        y=solve_banded((1,1),ab,rhs) if theta and n>2 else rhs/(1+2*theta*r)
        if not np.isfinite(y).all(): raise ValueError('nonfinite state')
    return x,y
