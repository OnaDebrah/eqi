"""Causal indicators and paired stationary-bootstrap diagnostic."""
from collections import deque
import numpy as np
from .trend import _prices, ema

def breakout_stream(p,n):
    p=_prices(p)
    if not isinstance(n,int) or n<1: raise ValueError('invalid window')
    hi,lo=deque(),deque(); out=np.zeros(len(p))
    for i,x in enumerate(p):
        while hi and hi[0]<i-n: hi.popleft()
        while lo and lo[0]<i-n: lo.popleft()
        if i>=n: out[i]=1 if x>p[hi[0]] else 0 if x<p[lo[0]] else out[i-1]
        while hi and p[hi[-1]]<=x: hi.pop()
        while lo and p[lo[-1]]>=x: lo.pop()
        hi.append(i); lo.append(i)
    return out

def rsi(p,n=14):
    p=_prices(p)
    if not isinstance(n,int) or n<1: raise ValueError('invalid window')
    out=np.full(len(p),np.nan); d=np.diff(p)
    if len(d)<n: return out
    up=np.maximum(d,0); down=np.maximum(-d,0)
    a,b=up[:n].mean(),down[:n].mean()
    for i in range(n,len(p)):
        if i>n: a=((n-1)*a+up[i-1])/n; b=((n-1)*b+down[i-1])/n
        out[i]=100*a/(a+b) if a+b else 50
    return out

def macd(p,fast=12,slow=26,signal=9):
    if not all(isinstance(n,int) and n>0 for n in (fast,slow,signal)) or fast>=slow: raise ValueError('invalid spans')
    line=ema(p,2/(fast+1))-ema(p,2/(slow+1)); smooth=line.copy()
    for i in range(1,len(line)): smooth[i]=2/(signal+1)*line[i]+(1-2/(signal+1))*smooth[i-1]
    return line,smooth,line-smooth

def reality_check(d,block=10,reps=999,seed=1):
    """Centered stationary bootstrap max mean; rows time, columns rules."""
    d=np.asarray(d,float)
    if d.ndim!=2 or min(d.shape)<1 or len(d)<2 or not np.isfinite(d).all() or not np.isfinite(block) or block<1 or not isinstance(reps,int) or reps<1: raise ValueError('invalid bootstrap inputs')
    rng=np.random.default_rng(seed); n=len(d); centered=d-d.mean(axis=0); obs=np.sqrt(n)*d.mean(axis=0).max(); exceed=0
    for _ in range(reps):
        idx=np.empty(n,int); idx[0]=rng.integers(n)
        for i in range(1,n): idx[i]=rng.integers(n) if rng.random()<1/block else (idx[i-1]+1)%n
        exceed+=np.sqrt(n)*centered[idx].mean(axis=0).max()>=obs
    return float((exceed+1)/(reps+1))
