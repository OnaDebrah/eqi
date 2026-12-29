"""Chapter 36 finite-grid planning; normalized daily-reset exposures, not shares."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Plan:
    path: np.ndarray
    objective: float
    feasibility_residual: float

def threshold_trade(mean: float, curvature: float, previous: float, cost: float) -> float:
    """Unconstrained scalar optimizer of mean*w-curvature*w²/2-cost*|w-previous|."""
    if not np.all(np.isfinite([mean,curvature,previous,cost])) or curvature<=0 or cost<0:
        raise ValueError('finite inputs, positive curvature and nonnegative cost required')
    g=mean-curvature*previous
    return float(previous+np.sign(g)*max(abs(g)-cost,0)/curvature)

def grid_plan(forecasts: np.ndarray, previous: float, grid: np.ndarray,
              curvature: float=.00144, cost: float=.0005, impact: float=.0002,
              change_limit: float=.4, terminal: float=0.) -> Plan:
    """Exact finite-grid DP. First increasing-grid maximizer wins ties.

    Forecasts are supplied as-of the decision; zero terminal value unless specified.
    Raises ValueError for invalid inputs or an infeasible initial transition.
    O(H*M²) work and O(H*M) reconstruction storage; float64.
    """
    f=np.asarray(forecasts,dtype=float);g=np.asarray(grid,dtype=float)
    if f.ndim!=1 or not len(f) or g.ndim!=1 or not len(g) or not np.all(np.isfinite(f)) or not np.all(np.isfinite(g)) or np.any(np.diff(g)<=0):
        raise ValueError('finite forecast vector and strictly increasing grid required')
    controls=[previous,curvature,cost,impact,change_limit,terminal]
    if not np.all(np.isfinite(controls)) or min(curvature,cost,impact,change_limit,terminal)<0:
        raise ValueError('invalid controls')
    d=g[None,:]-g[:,None];pen=cost*np.abs(d)+impact*d*d
    pen=np.where(np.abs(d)<=change_limit+1e-12,pen,np.inf)
    val=-terminal*np.abs(g);choices=[]
    for mu in f[:0:-1]:
        scores=mu*g[None,:]-.5*curvature*g[None,:]**2-pen+val[None,:]
        idx=np.argmax(scores,axis=1);choices.append(idx);val=scores[np.arange(len(g)),idx]
    delta=g-previous
    scores=f[0]*g-.5*curvature*g*g-cost*np.abs(delta)-impact*delta*delta+val
    scores=np.where(np.abs(delta)<=change_limit+1e-12,scores,-np.inf)
    i=int(np.argmax(scores));obj=float(scores[i])
    if not np.isfinite(obj):raise ValueError('no feasible initial trade')
    path=[g[i]]
    for idx in choices[::-1]:i=int(idx[i]);path.append(g[i])
    path=np.array(path);res=max(0.,float(np.max(np.abs(np.diff(np.r_[previous,path])))-change_limit))
    return Plan(path,obj,res)

def path_value(path: np.ndarray, forecasts: np.ndarray, previous: float=0.,
               curvature: float=.00144,cost: float=.0005,impact: float=.0002,
               terminal: float=0.) -> float:
    """Independent arithmetic evaluation of a supplied normalized exposure path."""
    w=np.asarray(path);f=np.asarray(forecasts);d=np.diff(np.r_[previous,w])
    return float(np.sum(f*w-.5*curvature*w*w-cost*np.abs(d)-impact*d*d)-terminal*abs(w[-1]))

def cash_step(holdings: np.ndarray,cash: float,trades: np.ndarray,
              returns: np.ndarray,fee: float,cash_return: float=0.) -> tuple:
    """Dollar trades at current marks; deduct explicit dollar fee, then apply returns."""
    h=np.asarray(holdings,dtype=float);u=np.asarray(trades,dtype=float);r=np.asarray(returns,dtype=float)
    if h.ndim!=1 or h.shape!=u.shape or h.shape!=r.shape or not np.all(np.isfinite(np.r_[h,u,r,cash,fee,cash_return])) or fee<0 or np.any(r< -1) or cash_return< -1:
        raise ValueError('invalid dollar ledger')
    post_cash=cash-u.sum()-fee
    return (h+u)*(1+r),float(post_cash*(1+cash_return))

def grid_first_batch(forecasts: np.ndarray, previous: np.ndarray, grid: np.ndarray,
                     curvature: float=.00144,cost: float=.0005,impact: float=.0002,
                     change_limit: float=.4) -> np.ndarray:
    """Independent zero-terminal finite-grid plans, returning only each first action.

    forecasts: (batch,horizon), previous: (batch,), grid: (M,). Same tie rule as
    grid_plan. Work O(batch*H*M²), working storage O(batch*M²). No shared decisions.
    """
    f=np.asarray(forecasts,dtype=float);p=np.asarray(previous,dtype=float);g=np.asarray(grid,dtype=float)
    if f.ndim!=2 or not f.shape[0] or not f.shape[1] or p.shape!=(f.shape[0],) or g.ndim!=1 or not len(g) or np.any(np.diff(g)<=0):
        raise ValueError('invalid batch shapes/grid')
    if not all(np.all(np.isfinite(x)) for x in [f,p,g]) or not np.all(np.isfinite([curvature,cost,impact,change_limit])) or min(curvature,cost,impact,change_limit)<0:
        raise ValueError('invalid batch inputs')
    d=g[None,:]-g[:,None];pen=np.where(np.abs(d)<=change_limit+1e-12,cost*np.abs(d)+impact*d*d,np.inf)
    value=np.zeros((len(p),len(g)));risk=.5*curvature*g*g
    for k in range(f.shape[1]-1,0,-1):
        score=f[:,k,None,None]*g[None,None,:]-risk[None,None,:]-pen[None,:,:]+value[:,None,:]
        value=np.max(score,axis=2)
    d=g[None,:]-p[:,None]
    score=f[:,0,None]*g[None,:]-risk[None,:]-cost*np.abs(d)-impact*d*d+value
    score=np.where(np.abs(d)<=change_limit+1e-12,score,-np.inf)
    idx=np.argmax(score,axis=1)
    if np.any(~np.isfinite(score[np.arange(len(p)),idx])):raise ValueError('infeasible batch initial trade')
    return g[idx]
