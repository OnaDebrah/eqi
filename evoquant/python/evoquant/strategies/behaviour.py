"""Reference behavioural decision and price-adjustment models."""
import numpy as np


def prospect_value(x, alpha=.88, beta=.88, loss=2.25):
    x=np.asarray(x,dtype=float)
    if not np.isfinite(x).all() or not (0<alpha<=1 and 0<beta<=1 and np.isfinite(loss) and loss>0):
        raise ValueError('invalid prospect parameters')
    return np.maximum(x,0)**alpha-loss*np.maximum(-x,0)**beta


def probability_weight(p, gamma=.7):
    p=np.asarray(p,dtype=float)
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)) or not (np.isfinite(gamma) and gamma>0):
        raise ValueError('invalid probability parameters')
    # Prelec weighting; endpoints handled explicitly.
    out=np.zeros_like(p); mask=p>0
    out[mask]=np.exp(-(-np.log(p[mask]))**gamma)
    return out


def adjust_price(news, speed):
    """Log fundamental random walk, price partial adjustment, initial levels zero."""
    news=np.asarray(news,dtype=float)
    if news.ndim!=1 or not np.isfinite(news).all() or not (0<speed<2):
        raise ValueError('invalid news or speed')
    fundamental=np.cumsum(news); price=np.empty_like(news); prev=0.
    for i,f in enumerate(fundamental):
        prev+=speed*(f-prev); price[i]=prev
    return fundamental,price


def sign_policy(price, cost=.001):
    """Additive log-change diagnostic, one observation lag; no terminal exit."""
    p=np.asarray(price,dtype=float)
    if p.ndim!=1 or len(p)<3 or not np.isfinite(p).all() or not (0<=cost<1):
        raise ValueError('invalid price or cost')
    r=np.diff(p); w=np.sign(r[:-1]); turnover=np.abs(np.diff(np.r_[0.,w]))
    return w*r[1:]-cost*turnover,turnover
