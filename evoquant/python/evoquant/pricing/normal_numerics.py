"""Reference numerical methods for the normal forward model."""
import math
from .bachelier import price

def implied_vol(forward, strike, premium, t, rate=0., put=False):
    if not all(map(math.isfinite,(forward,strike,premium,t,rate))) or t<=0:
        raise ValueError('finite inputs and positive maturity required')
    floor=price(forward,strike,0,t,rate,put)
    if premium<floor: raise ValueError('premium below intrinsic')
    if premium==floor: return 0.
    lo,hi=0.,max(1.,abs(forward-strike)/math.sqrt(t))
    for _ in range(1024):
        if price(forward,strike,hi,t,rate,put)>=premium: break
        hi*=2
        if not math.isfinite(hi): raise ValueError('cannot bracket')
    else: raise ValueError('cannot bracket')
    for _ in range(100):
        mid=lo+(hi-lo)/2
        if price(forward,strike,mid,t,rate,put)<premium: lo=mid
        else: hi=mid
    return (lo+hi)/2

def bridge_crossing(x,y,barrier,vol,dt):
    if not all(map(math.isfinite,(x,y,barrier,vol,dt))) or vol<0 or dt<=0:
        raise ValueError('invalid bridge')
    if max(x,y)>=barrier: return 1.
    if vol==0: return 0.
    return math.exp(-2*(barrier-x)*(barrier-y)/(vol*vol*dt))

def fd_call(forward, strike, vol, t, rate=0., half_width=8., cells=200):
    """Explicit heat solver, centered at forward; nonnegative rate only."""
    import numpy as np
    if not all(map(math.isfinite,(forward,strike,vol,t,rate,half_width))) or min(vol,t,half_width)<=0 or rate<0 or cells<4 or cells%2:
        raise ValueError('invalid grid or parameters')
    width=half_width*vol*math.sqrt(t)
    x=np.linspace(forward-width,forward+width,cells+1)
    dx=2*width/cells
    steps=max(1,math.ceil(t*(vol**2/dx**2+rate)/.9))
    dt=t/steps; lam=vol**2*dt/(2*dx**2)
    v=np.maximum(x-strike,0.)
    for i in range(steps):
        v[1:-1]=lam*(v[:-2]+v[2:])+(1-2*lam-rate*dt)*v[1:-1]
        v[[0,-1]]=math.exp(-rate*(i+1)*dt)*np.maximum(x[[0,-1]]-strike,0.)
    return float(v[cells//2])
