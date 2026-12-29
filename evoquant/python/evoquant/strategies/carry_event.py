"""Chapter 30 educational kernels; rates/returns decimal, dates integer indices."""
import numpy as np


def fx_excess(spot0, spot1, home_rate, foreign_rate, horizon=1.0):
    """Foreign deposit minus home deposit per initial home-currency unit."""
    x=np.asarray([spot0,spot1,home_rate,foreign_rate,horizon],dtype=float)
    if not np.all(np.isfinite(x)) or min(spot0,spot1,horizon)<=0:
        raise ValueError('finite inputs and positive spot/horizon required')
    if min(1+home_rate*horizon,1+foreign_rate*horizon)<=0:
        raise ValueError('deposit gross factors must be positive')
    return (spot1/spot0)*(1+foreign_rate*horizon)-(1+home_rate*horizon)


def covered_forward(spot,home_rate,foreign_rate,horizon=1.0):
    fx_excess(spot,spot,home_rate,foreign_rate,horizon)
    return spot*(1+home_rate*horizon)/(1+foreign_rate*horizon)


def zero_price(face,yield_cc,maturity):
    if not np.all(np.isfinite([face,yield_cc,maturity])) or face<=0 or maturity<0:
        raise ValueError('invalid zero-coupon contract')
    value=face*np.exp(-yield_cc*maturity)
    if not np.isfinite(value): raise ValueError('price overflow')
    return float(value)


def lagged_scale(unit_returns,window=63,target=.10,floor=.02,cap=2.,annual=252):
    """Scale[t] uses returns[t-window:t] only; zero until full window exists."""
    r=np.asarray(unit_returns,dtype=float)
    if r.ndim!=1 or not np.all(np.isfinite(r)) or not isinstance(window,int) or window<2:
        raise ValueError('finite vector and integer window >=2 required')
    if not np.all(np.isfinite([target,floor,cap,annual])) or min(target,floor,cap,annual)<=0:
        raise ValueError('positive risk controls required')
    out=np.zeros(len(r))
    for t in range(window,len(r)):
        vol=np.std(r[t-window:t],ddof=1)*np.sqrt(annual)
        out[t]=min(cap,target/max(floor,vol))
    return out


def reset_swap_returns(underlying_excess,exposure,cost_bps,liquidate=True):
    """Daily-reset excess-return swap; traded exposure measured per current NAV.

    This is not a fixed-share spot-position backtester. Initial exposure is zero.
    Final liquidation cost belongs to the last period. Return (net, turnover).
    """
    r=np.asarray(underlying_excess,dtype=float);w=np.asarray(exposure,dtype=float)
    if r.ndim!=1 or r.shape!=w.shape or not len(r) or not np.all(np.isfinite(r)) or not np.all(np.isfinite(w)):
        raise ValueError('nonempty finite matching vectors required')
    if not np.isfinite(cost_bps) or cost_bps<0: raise ValueError('invalid costs')
    turn=np.abs(np.diff(np.r_[0.,w]))
    if liquidate: turn[-1]+=abs(w[-1])
    return w*r-cost_bps/10000*turn,turn


def event_windows(returns,indices,pre=1,post=1):
    """Strict complete event windows on a pre-mapped trading-session index."""
    r=np.asarray(returns,dtype=float);idx=np.asarray(indices)
    if r.ndim!=1 or not np.all(np.isfinite(r)) or idx.ndim!=1 or not np.issubdtype(idx.dtype,np.integer):
        raise ValueError('finite return vector and integer event indices required')
    if not isinstance(pre,int) or not isinstance(post,int) or min(pre,post)<0:
        raise ValueError('nonnegative integer window sizes required')
    if np.any(idx-pre<0) or np.any(idx+post>=len(r)):
        raise ValueError('incomplete event window; do not silently drop events')
    return r[idx[:,None]+np.arange(-pre,post+1)]


def metrics(returns,annual=252):
    r=np.asarray(returns,dtype=float)
    if r.ndim!=1 or len(r)<2 or not np.all(np.isfinite(r)) or np.any(r<=-1):
        raise ValueError('finite returns above -100% required')
    wealth=np.r_[1.,np.cumprod(1+r)]
    sd=float(np.std(r,ddof=1)*np.sqrt(annual));mean=float(np.mean(r)*annual)
    return dict(mean=mean,vol=sd,sharpe=mean/sd if sd>0 else None,
                mdd=float(np.max(1-wealth/np.maximum.accumulate(wealth))),
                worst=float(np.min(r)))
