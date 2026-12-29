"""Reference valuation and robust screening utilities."""
import numpy as np

def residual_income(book, earnings, dividends, rate, terminal_residual=0.):
    e,d=np.asarray(earnings,float),np.asarray(dividends,float)
    if e.ndim!=1 or e.shape!=d.shape or not len(e) or not np.isfinite(np.r_[e,d,book,rate,terminal_residual]).all() or rate<=-1:
        raise ValueError('invalid inputs')
    v=float(book); b=float(book)
    for t,(et,dt) in enumerate(zip(e,d),1):
        v+=(et-rate*b)/(1+rate)**t
        b+=et-dt
    return v+terminal_residual/(1+rate)**len(e)

def reverse_growth(price, flow, rate):
    if not np.isfinite([price,flow,rate]).all() or price<=0 or flow<=0 or rate<=-1: raise ValueError('invalid inputs')
    g=rate-flow/price
    if g<=-1: raise ValueError('inadmissible growth')
    return g

def robust_z(values, limit=3.):
    x=np.asarray(values,float)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all() or not np.isfinite(limit) or limit<=0: raise ValueError('invalid inputs')
    m=np.median(x); s=1.4826*np.median(np.abs(x-m))
    if s==0: return np.zeros_like(x)
    return np.clip((x-m)/s,-limit,limit)

def posterior_log_value(prior, variance, observation, noise_variance):
    if not np.isfinite([prior,variance,observation,noise_variance]).all() or min(variance,noise_variance)<=0: raise ValueError('invalid inputs')
    w=variance/(variance+noise_variance)
    return prior+w*(observation-prior), (1-w)*variance
