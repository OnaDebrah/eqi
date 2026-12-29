"""Recombining European, Bermudan and American vanilla lattices.

Time is in years, rates continuously compounded, yield continuous. Values
are currency per unit underlying. Trinomial groups two CRR half steps.
"""
from dataclasses import dataclass
from collections.abc import Iterable
import numpy as np
from ..errors import NumericalError

@dataclass(frozen=True)
class LatticeResult:
    price: float
    # (layer, time, min exercised spot, max exercised spot, count)
    boundary: tuple[tuple[int,float,float,float,int], ...]

def probabilities(volatility: float, dt: float, rate: float=0.,
                  yield_rate: float=0., trinomial: bool=False) -> tuple[float,...]:
    """Strictly interior probabilities; reject non-arbitrage-free step sizes."""
    if (not np.isfinite([volatility,dt,rate,yield_rate]).all()
        or volatility<=0 or dt<=0):
        raise ValueError("finite parameters and positive vol/dt required")
    h=dt/2 if trinomial else dt
    x=volatility*np.sqrt(h);carry=(rate-yield_rate)*h
    if not -x<carry<x:
        raise ValueError("step violates strict no-arbitrage condition; refine grid")
    # Equivalent to (exp(carry)-exp(-x))/(exp(x)-exp(-x)).
    p=np.expm1(carry+x)/np.expm1(2*x)
    if not np.isfinite(p) or not 0<p<1:
        raise ValueError("probabilities not representable in the supported precision")
    return ((1-p)**2,2*p*(1-p),p*p) if trinomial else (1-p,p)

def lattice_price(spot: float,strike: float,volatility: float,maturity: float,
                  rate: float=0.,yield_rate: float=0.,steps: int=200,
                  put: bool=False,american: bool=False,trinomial: bool=False,
                  exercise_steps: Iterable[int]|None=None,
                  record_boundary: bool=False) -> LatticeResult:
    """O(N^2) time/O(N) working storage, plus O(N) optional boundary summaries.

    exercise_steps adds Bermudan grid indices; cannot be combined with american.
    Zero vol uses the exact deterministic stock path and allowed exercise dates.
    Reject invalid input, inadmissible probabilities and overflowing stock grids.
    No discrete dividends, fees, path-dependent contracts or stochastic carry.
    """
    if (not np.isfinite([spot,strike,volatility,maturity,rate,yield_rate]).all()
        or spot<=0 or strike<=0 or volatility<0 or maturity<0
        or not isinstance(steps,int) or isinstance(steps,bool) or steps<1):
        raise ValueError("invalid contract or grid")
    if american and exercise_steps is not None:
        raise ValueError("choose American or explicit exercise dates")
    allowed=set()
    if exercise_steps is not None:
        for i in exercise_steps:
            if not isinstance(i,(int,np.integer)) or isinstance(i,bool) or not 0<=i<=steps:
                raise ValueError("exercise index outside grid or noninteger")
            allowed.add(int(i))
    if american: allowed=set(range(steps+1))
    allowed.add(steps)
    sign=-1. if put else 1.
    def payoff(s):return np.maximum(sign*(s-strike),0.)
    if maturity==0:return LatticeResult(float(payoff(spot)),())
    dt=maturity/steps
    if volatility==0:
        dates=np.array(sorted(allowed))*dt
        with np.errstate(over="raise",invalid="raise"):
            values=np.exp(-rate*dates)*payoff(spot*np.exp((rate-yield_rate)*dates))
        # No branching boundary is defined in this deterministic special case.
        return LatticeResult(float(np.max(values)),())
    weights=probabilities(volatility,dt,rate,yield_rate,trinomial)
    dx=volatility*np.sqrt(2*dt if trinomial else dt)
    extent=steps*dx
    if abs(np.log(spot))+extent>700 or abs(rate*maturity)>700:
        raise ValueError("stock/funding grid exceeds supported exponential range")
    def stocks(i):
        index=np.arange(-i,i+1) if trinomial else 2*np.arange(i+1)-i
        return spot*np.exp(index*dx)
    value=payoff(stocks(steps));discount=np.exp(-rate*dt);boundary=[]
    for i in range(steps-1,-1,-1):
        if trinomial:
            continuation=discount*(weights[0]*value[:-2]+weights[1]*value[1:-1]+weights[2]*value[2:])
        else:
            continuation=discount*(weights[0]*value[:-1]+weights[1]*value[1:])
        if i in allowed:
            s=stocks(i);intrinsic=payoff(s)
            active=(intrinsic>0)&(intrinsic-continuation>1e-12*max(1.,strike))
            if record_boundary and np.any(active):
                exercised=s[active]
                boundary.append((i,i*dt,float(exercised.min()),float(exercised.max()),int(active.sum())))
            value=np.maximum(intrinsic,continuation)
        else:value=continuation
    if not np.isfinite(value[0]):raise NumericalError("nonfinite lattice value")
    return LatticeResult(float(value[0]),tuple(reversed(boundary)))
