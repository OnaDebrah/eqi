"""European BSM reference pricing and an explicitly financed call hedge."""
from typing import NamedTuple
import numpy as np
from numpy.typing import ArrayLike,NDArray
from scipy.special import ndtr
from scipy.linalg import solve_banded
from ..errors import ConvergenceError

def _inputs(spot,strike,volatility,maturity,rate,yield_rate):
    s=np.asarray(spot,dtype=float)
    if (not np.isfinite(s).all() or np.any(s<=0) or
        not np.isfinite([strike,volatility,maturity,rate,yield_rate]).all() or
        strike<=0 or volatility<0 or maturity<0):
        raise ValueError("positive spot/strike, nonnegative vol/time and finite inputs required")
    return s

def price(spot: ArrayLike,strike: float,volatility: float,maturity: float,
          rate: float=0.,yield_rate: float=0.,put: bool=False) -> NDArray[np.float64]:
    """Currency premium per unit underlying; rates continuously compounded.

    Zero maturity and zero volatility use deterministic payoff limits.
    OTM side is evaluated first and parity used for the ITM side. Extreme
    tails may underflow; no relative-accuracy guarantee near zero premium.
    """
    s=_inputs(spot,strike,volatility,maturity,rate,yield_rate)
    a=s*np.exp(-yield_rate*maturity);b=strike*np.exp(-rate*maturity)
    if maturity==0 or volatility==0:
        return np.maximum(b-a,0.) if put else np.maximum(a-b,0.)
    v=volatility*np.sqrt(maturity)
    d1=(np.log(s/strike)+(rate-yield_rate)*maturity)/v+v/2
    d2=d1-v
    call_otm=np.maximum(a*ndtr(d1)-b*ndtr(d2),0.)
    put_otm=np.maximum(b*ndtr(-d2)-a*ndtr(-d1),0.)
    call=np.where(a<=b,call_otm,put_otm+a-b)
    return np.where(a<=b,call_otm+b-a,put_otm) if put else call

def call_delta(spot: ArrayLike,strike: float,volatility: float,remaining: ArrayLike,
               rate: float=0.,yield_rate: float=0.) -> NDArray[np.float64]:
    """Call delta for positive remaining time and volatility; broadcasting allowed."""
    s,t=np.broadcast_arrays(np.asarray(spot,dtype=float),np.asarray(remaining,dtype=float))
    if (not np.isfinite(s).all() or np.any(s<=0) or not np.isfinite(t).all() or np.any(t<=0)
        or not np.isfinite([strike,volatility,rate,yield_rate]).all() or strike<=0 or volatility<=0):
        raise ValueError("delta requires positive spot, strike, vol and remaining time")
    v=volatility*np.sqrt(t)
    return np.exp(-yield_rate*t)*ndtr((np.log(s/strike)+(rate-yield_rate)*t)/v+v/2)

def greeks(spot: ArrayLike,strike: float,volatility: float,maturity: float,
           rate: float=0.,yield_rate: float=0.,put: bool=False) -> dict[str,NDArray[np.float64]]:
    """Delta, gamma, vega per unit vol, calendar theta/year, rho per unit rate.

    Positive volatility and time required; kink/expiry derivatives excluded.
    """
    s=_inputs(spot,strike,volatility,maturity,rate,yield_rate)
    if volatility<=0 or maturity<=0:raise ValueError("Greeks exclude degenerate boundaries")
    v=volatility*np.sqrt(maturity)
    d1=(np.log(s/strike)+(rate-yield_rate)*maturity)/v+v/2;d2=d1-v
    disc=np.exp(-yield_rate*maturity);bond=strike*np.exp(-rate*maturity)
    density=np.exp(-.5*d1*d1)/np.sqrt(2*np.pi)
    gamma=disc*density/(s*v);vega=s*disc*density*np.sqrt(maturity)
    theta=-s*disc*density*volatility/(2*np.sqrt(maturity))
    if put:
        delta=disc*(ndtr(d1)-1)
        theta=theta+rate*bond*ndtr(-d2)-yield_rate*s*disc*ndtr(-d1)
        rho=-maturity*bond*ndtr(-d2)
    else:
        delta=disc*ndtr(d1)
        theta=theta-rate*bond*ndtr(d2)+yield_rate*s*disc*ndtr(d1)
        rho=maturity*bond*ndtr(d2)
    return dict(delta=delta,gamma=gamma,vega=vega,theta=theta,rho=rho)

class IVResult(NamedTuple):
    volatility: float
    iterations: int
    residual: float
    bracket_width: float

def implied_vol(spot: float,strike: float,premium: float,maturity: float,
                rate: float=0.,yield_rate: float=0.,put: bool=False,
                max_vol: float=8.,price_tolerance: float=1e-9,
                vol_tolerance: float=1e-12) -> IVResult:
    """Bracketed finite-volatility inversion; rejects unsupported upper endpoint.

    Reports currency residual and volatility bracket width. Search is bounded
    by max_vol; quotes beyond that bracket raise even if theoretically valid.
    """
    s=_inputs(spot,strike,0.,maturity,rate,yield_rate)
    if s.ndim!=0 or maturity<=0 or not np.isfinite([premium,max_vol,price_tolerance,vol_tolerance]).all():
        raise ValueError("scalar finite quote and positive maturity required")
    if min(max_vol,price_tolerance,vol_tolerance)<=0:raise ValueError("positive solver settings required")
    floor=float(price(spot,strike,0.,maturity,rate,yield_rate,put))
    ceiling=strike*np.exp(-rate*maturity) if put else spot*np.exp(-yield_rate*maturity)
    if premium<floor or premium>=ceiling:raise ValueError("quote outside finite-volatility bounds")
    if premium==floor:return IVResult(0.,0,0.,0.)
    if float(price(spot,strike,max_vol,maturity,rate,yield_rate,put))<premium:
        raise ValueError("quote not bracketed by max_vol")
    lo,hi=0.,max_vol
    for iteration in range(1,201):
        mid=(lo+hi)/2
        residual=float(price(spot,strike,mid,maturity,rate,yield_rate,put))-premium
        if residual<0:lo=mid
        else:hi=mid
        if hi-lo<=vol_tolerance and abs(residual)<=price_tolerance:
            return IVResult(mid,iteration,residual,hi-lo)
    raise ConvergenceError("implied volatility did not satisfy both tolerances")

def fd_call(spot: float,strike: float,volatility: float,maturity: float,
            rate: float=0.,yield_rate: float=0.,s_max: float=400.,
            cells: int=200,steps: int=800) -> float:
    """Implicit Euler on a uniform stock grid, European call only.

    Scope: positive vol/time, nonnegative rate, |r-q| <= sigma**2 ensures
    nonnegative central-difference off-diagonals. Far-boundary is asymptotic.
    O(cells*steps) time and O(cells) storage.
    """
    _inputs(spot,strike,volatility,maturity,rate,yield_rate)
    if (volatility<=0 or maturity<=0 or rate<0 or abs(rate-yield_rate)>volatility**2
        or not np.isfinite(s_max) or s_max<=max(spot,strike)
        or not isinstance(cells,int) or not isinstance(steps,int) or cells<4 or steps<1):
        raise ValueError("invalid or nonmonotone finite-difference setup")
    grid=np.linspace(0,s_max,cells+1);dt=maturity/steps
    i=np.arange(1,cells)
    lower=.5*volatility**2*i*i-.5*(rate-yield_rate)*i
    center=-volatility**2*i*i-rate
    upper=.5*volatility**2*i*i+.5*(rate-yield_rate)*i
    matrix=np.zeros((3,cells-1))
    matrix[0,1:]=-dt*upper[:-1];matrix[1]=1-dt*center;matrix[2,:-1]=-dt*lower[1:]
    value=np.maximum(grid-strike,0)
    for k in range(1,steps+1):
        remaining=k*dt
        boundary=max(s_max*np.exp(-yield_rate*remaining)-strike*np.exp(-rate*remaining),0.)
        rhs=value[1:-1].copy();rhs[-1]+=dt*upper[-1]*boundary
        value[1:-1]=solve_banded((1,1),matrix,rhs,check_finite=False)
        value[0]=0.;value[-1]=boundary
    return float(np.interp(spot,grid,value))

def hedge_call(paths: ArrayLike,times: ArrayLike,strike: float,hedge_vol: float,
               rate: float=0.,cost_rate: float=0.) -> dict[str,NDArray[np.float64]]:
    """Terminal short-call replication residual, cash-settled, zero dividends.

    Writer receives BSM premium, holds predictable call delta, finances cash at
    rate, and liquidates stock at expiry. Proportional costs on initial purchase,
    every rebalance and final liquidation; all costs carried to expiry at rate.
    paths is M by n+1, times starts at zero. Positive residual benefits writer.
    """
    s,t=np.asarray(paths,dtype=float),np.asarray(times,dtype=float)
    if (s.ndim!=2 or t.ndim!=1 or len(t)<2 or s.shape[1]!=len(t) or s.shape[0]<1
        or t[0]!=0 or not np.isfinite(t).all() or np.any(np.diff(t)<=0)
        or not np.isfinite(s).all() or np.any(s<=0)
        or not np.isfinite([cost_rate,rate]).all() or cost_rate<0):
        raise ValueError("invalid price paths, grid or costs")
    horizon=t[-1];delta=call_delta(s[:,:-1],strike,hedge_vol,horizon-t[:-1],rate)
    premium=price(s[:,0],strike,hedge_vol,horizon,rate)
    # Discounted gains identity for held shares and the money-market account.
    gain=delta*(s[:,1:]-s[:,:-1]*np.exp(rate*np.diff(t)))
    gross=premium*np.exp(rate*horizon)+np.sum(gain*np.exp(rate*(horizon-t[1:])),axis=1)
    gross-=np.maximum(s[:,-1]-strike,0.)
    changes=np.diff(np.column_stack([np.zeros(len(s)),delta,np.zeros(len(s))]),axis=1)
    traded=np.abs(changes)*s
    cost=cost_rate*np.sum(traded*np.exp(rate*(horizon-t)),axis=1)
    return dict(gross=gross,net=gross-cost,cost=cost,notional=traded.sum(axis=1))
