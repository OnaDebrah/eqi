"""Long-only, fully invested total-return reference ledger."""
import numpy as np

def wealth(returns, target, every=0, cost=0., inflation=None):
    r=np.asarray(returns,dtype=float); w=np.asarray(target,dtype=float).copy()
    if r.ndim!=2 or w.shape!=(r.shape[1],) or not np.isfinite(r).all() or not np.isfinite(w).all() or (r<=-1).any() or (w<0).any() or not np.isclose(w.sum(),1) or not isinstance(every,int) or every<0 or not 0<=cost<.5:
        raise ValueError('invalid ledger inputs')
    inf=np.zeros(len(r)) if inflation is None else np.asarray(inflation,dtype=float)
    if inf.shape!=(len(r),) or not np.isfinite(inf).all() or (inf<=-1).any(): raise ValueError('invalid inflation')
    target=w.copy(); v=1.; deflator=1.; out=[v]; real=[v]; turnover=[]
    for i,row in enumerate(r):
        trade=0.
        if i and every and i%every==0:
            # Solve post-cost wealth fraction k = 1 - c ||k target - w||_1.
            lo,hi=0.,1.
            for _ in range(50):
                k=(lo+hi)/2
                if k+cost*np.abs(k*target-w).sum()>1: hi=k
                else: lo=k
            k=(lo+hi)/2; trade=np.abs(k*target-w).sum(); v*=k; w=target.copy()
        gross=w*(1+row); growth=gross.sum(); v*=growth; w=gross/growth
        deflator*=1+inf[i]; out.append(v); real.append(v/deflator); turnover.append(trade)
    return np.array(out),np.array(real),np.array(turnover)
