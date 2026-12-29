"""Reference pairs research kernels; no live execution."""
import numpy as np
from statsmodels.tsa.stattools import coint

def fit_pair(y, x):
    y,x=np.asarray(y,float),np.asarray(x,float)
    if y.ndim!=1 or x.shape!=y.shape or len(y)<10 or not np.isfinite([y,x]).all() or np.std(x)==0:
        raise ValueError('invalid pair')
    a,b=np.linalg.lstsq(np.column_stack([np.ones(len(x)),x]),y,rcond=None)[0]
    return float(a),float(b),y-a-b*x

def cointegration(y,x):
    fit_pair(y,x)
    return coint(y,x,trend='c',autolag='aic')

def ou_fit(s,dt=1.):
    s=np.asarray(s,float)
    if dt<=0 or len(s)<11: raise ValueError('invalid time series')
    a,b,e=fit_pair(s[1:],s[:-1])
    if not 0<b<1: raise ValueError('not a sampled stationary OU')
    k=-np.log(b)/dt
    return dict(kappa=k,theta=a/(1-b),sigma=np.sqrt(np.mean(e**2)*2*k/(1-b*b)),half_life=np.log(2)/k)

def signal(z,position,entry=2.,exit=.5,stop=4.):
    if not np.isfinite(z) or not 0<=exit<entry<stop or position not in (-1,0,1): raise ValueError('invalid signal')
    if position:
        return 0 if abs(z)>=stop or position*z>=-exit else position
    return -1 if entry<=z<stop else 1 if -stop<z<=-entry else 0

def kalman(y,x,q=1e-5,r=.01):
    """Posterior intercept/slope; innovations are pre-update."""
    y,x=np.asarray(y,float),np.asarray(x,float)
    if y.ndim!=1 or x.shape!=y.shape or not np.isfinite([y,x]).all() or q<0 or r<=0: raise ValueError('invalid filter inputs')
    m=np.zeros(2); P=np.eye(2)*10; out=[]
    for yi,xi in zip(y,x):
        h=np.array([1.,xi]); P=P+q*np.eye(2); e=yi-h@m; v=h@P@h+r; g=P@h/v
        m=m+g*e; A=np.eye(2)-np.outer(g,h); P=A@P@A.T+r*np.outer(g,g)
        out.append([*m,e,np.sqrt(v)])
    return np.asarray(out)

def backtest(prices, scores, betas, cost=.001, borrow=.03, entry=2., exit=.5, stop=4.):
    """Close signal t, execute close t+1, hold until next close. Cash ledger, fixed gross target."""
    p=np.asarray(prices,float); z=np.asarray(scores,float); b=np.asarray(betas,float)
    if p.ndim!=2 or p.shape[1]!=2 or z.shape!=(len(p),) or b.shape!=z.shape or not np.isfinite(p).all() or np.any(p<=0) or cost<0 or borrow<0: raise ValueError('invalid backtest')
    cash=1.; shares=np.zeros(2); state=0; pending=0; equity=[1.]; turnover=[]; fees=[]; positions=[]
    for t in range(1,len(p)):
        carry=borrow/252*np.maximum(-shares*p[t-1],0).sum(); cash-=carry
        nav=cash+shares@p[t]
        if nav<=0: raise ValueError('insolvent portfolio')
        target=shares.copy()
        if t==len(p)-1: target=np.zeros(2)
        elif pending!=state:
            h=b[t-1]; w=pending*np.array([1.,-h])/(1+abs(h)); target=nav*w/p[t]
        traded=np.abs((target-shares)*p[t]).sum(); fee=cost*traded
        cash-=(target-shares)@p[t]+fee; shares=target; state=pending
        equity.append(float(cash+shares@p[t])); turnover.append(float(traded/nav)); fees.append(float(fee+carry)); positions.append(state if t<len(p)-1 else 0)
        pending=signal(z[t],state,entry,exit,stop) if np.isfinite(z[t]) and np.isfinite(b[t]) else 0
    return dict(equity=np.array(equity),turnover=np.array(turnover),fees=np.array(fees),positions=np.array(positions))
