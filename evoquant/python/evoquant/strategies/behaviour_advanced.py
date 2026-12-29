"""Cumulative prospect evaluation and stylized heterogeneous demand clearing."""
import numpy as np
from .behaviour import prospect_value, probability_weight


def cumulative_prospect(outcomes, probabilities, alpha=.88, beta=.88, loss=2.25, gain_gamma=.7, loss_gamma=.7):
    x=np.asarray(outcomes,float); p=np.asarray(probabilities,float)
    if x.ndim!=1 or x.shape!=p.shape or not len(x) or not np.isfinite(x).all() or not np.isfinite(p).all() or (p<0).any() or not np.isclose(p.sum(),1,rtol=0,atol=1e-12):
        raise ValueError('invalid lottery')
    order=np.argsort(x); x=x[order]; p=p[order]/p.sum()
    v=prospect_value(x,alpha,beta,loss)
    neg=x<0; pos=~neg
    a=np.clip(np.r_[0,np.cumsum(p[neg])],0,1)
    b=np.clip(np.r_[0,np.cumsum(p[pos][::-1])],0,1)
    return float(v[neg]@np.diff(probability_weight(a,loss_gamma))+v[pos]@np.diff(probability_weight(b,gain_gamma))[::-1])


def clearing_market(news, extrapolation=0., fundamental_demand=1., liquidity=1.):
    """Zero net flow clearing with lagged trend demand; log levels, not shares."""
    news=np.asarray(news,float)
    if news.ndim!=1 or not np.isfinite(news).all() or not np.isfinite([extrapolation,fundamental_demand,liquidity]).all() or fundamental_demand<=0 or liquidity<=0:
        raise ValueError('invalid market')
    f=np.cumsum(news); p=np.empty_like(f); prev=ret=0.
    for i,level in enumerate(f):
        change=(fundamental_demand*(level-prev)+extrapolation*ret)/(liquidity+fundamental_demand)
        prev+=change; ret=change; p[i]=prev
    return f,p
