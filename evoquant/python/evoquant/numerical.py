"""Reference deterministic numerical methods."""
import numpy as np
from .errors import ConvergenceError

def bisect(f,a,b,tol=1e-10):
    if not a<b or tol<=0: raise ValueError('invalid interval')
    fa,fb=f(a),f(b)
    if not np.isfinite([fa,fb]).all(): raise ValueError('root not bracketed')
    if fa==0: return a
    if fb==0: return b
    if np.sign(fa)==np.sign(fb): raise ValueError('root not bracketed')
    for _ in range(200):
        m=a+(b-a)/2; fm=f(m)
        if not np.isfinite(fm): raise ValueError('nonfinite residual')
        if fm==0 or b-a<=tol or m==a or m==b: return m
        if np.sign(fm)==np.sign(fa): a,fa=m,fm
        else: b=m
    raise ConvergenceError('iteration limit')

def integrate(f,y0,t0,t1,n,method='rk4'):
    if not isinstance(n,int) or n<1 or t1<=t0 or method not in ('euler','midpoint','rk4'): raise ValueError('invalid grid or method')
    y=np.array(y0,dtype=float); h=(t1-t0)/n
    for i in range(n):
        t=t0+i*h; k1=np.asarray(f(t,y))
        if method=='euler': y=y+h*k1
        else:
            k2=np.asarray(f(t+h/2,y+h*k1/2))
            if method=='midpoint': y=y+h*k2
            else:
                k3=np.asarray(f(t+h/2,y+h*k2/2)); k4=np.asarray(f(t+h,y+h*k3))
                y=y+h*(k1+2*k2+2*k3+k4)/6
        if not np.isfinite(y).all(): raise ValueError('nonfinite state')
    return y

def heat(n,steps,T,theta):
    """Unit diffusivity, zero boundaries, sin(pi*x) initial data."""
    if n<2 or steps<1 or T<=0 or not 0<=theta<=1: raise ValueError('invalid grid')
    r=T*n*n/steps
    if theta==0 and r>.5: raise ValueError('unstable explicit grid')
    x=np.arange(1,n)/n; y=np.sin(np.pi*x)
    # This particular initial condition is a discrete eigenvector.
    z=4*r*np.sin(np.pi/(2*n))**2
    return x,y*((1-(1-theta)*z)/(1+theta*z))**steps
