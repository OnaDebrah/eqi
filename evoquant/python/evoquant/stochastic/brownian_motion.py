"""Reference arithmetic Brownian motion on an equally spaced grid."""
import math
import random

def path(s0, mu, sigma, t, steps, rng):
    if not all(map(math.isfinite,(s0,mu,sigma,t))) or sigma<0 or t<0 or steps<1:
        raise ValueError('invalid parameters')
    dt=t/steps
    out=[s0]
    for _ in range(steps):
        out.append(out[-1]+mu*dt+sigma*math.sqrt(dt)*rng.gauss(0,1))
    return out

def terminal(s0,mu,sigma,t,rng):
    return path(s0,mu,sigma,t,1,rng)[-1]
