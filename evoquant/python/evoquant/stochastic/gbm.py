"""Log-domain GBM simulation, irregular-grid likelihood, and bridge monitoring."""
import numpy as np
from numpy.typing import ArrayLike, NDArray


def log_path(s0: float, mu: float, sigma: float, times: ArrayLike,
             normals: ArrayLike) -> NDArray[np.float64]:
    """Exact log prices for a positive start; times start at zero and increase.

    normals has final axis len(times)-1; leading axes identify independent
    paths. The caller supplies randomness. mu is price drift per time unit.
    """
    t,z=np.asarray(times,dtype=float),np.asarray(normals,dtype=float)
    if (not np.isfinite([s0,mu,sigma]).all() or s0<=0 or sigma<0
            or t.ndim!=1 or len(t)<2 or t[0]!=0 or not np.isfinite(t).all()
            or np.any(np.diff(t)<=0) or z.ndim<1
            or z.shape[-1]!=len(t)-1 or not np.isfinite(z).all()):
        raise ValueError("invalid GBM parameters, ordered grid or shocks")
    dt=np.diff(t)
    increments=(mu-.5*sigma*sigma)*dt+sigma*np.sqrt(dt)*z
    start=np.full(z.shape[:-1]+(1,),np.log(s0))
    return np.concatenate([start,start+np.cumsum(increments,axis=-1)],axis=-1)


def fit_log_increments(increments: ArrayLike, durations: ArrayLike) -> tuple[float,float,float]:
    """Return price drift mu, volatility sigma, and log drift b by Gaussian MLE.

    Inputs are aligned finite 1D vectors with >=2 observations and positive
    durations. Variance uses the likelihood divisor n, not n-1. Zero estimated
    variance is returned as a boundary estimate, not used as a Gaussian density.
    """
    y,dt=np.asarray(increments,dtype=float),np.asarray(durations,dtype=float)
    if (y.ndim!=1 or len(y)<2 or dt.shape!=y.shape or
            not np.isfinite(y).all() or not np.isfinite(dt).all() or np.any(dt<=0)):
        raise ValueError("expected aligned increments and positive durations")
    b=float(y.sum()/dt.sum())
    variance=float(np.mean((y-b*dt)**2/dt))
    return b+.5*variance,float(np.sqrt(variance)),b


def lower_bridge_probability(log_start: ArrayLike, log_end: ArrayLike,
                             log_barrier: float, sigma: float,
                             duration: float) -> NDArray[np.float64]:
    """Conditional lower-barrier crossing probability for a constant GBM segment.

    Endpoint logs are observed. Touching the barrier counts as crossing.
    sigma=0 gives the deterministic linear-log-path result. No random draws.
    """
    x,y=np.broadcast_arrays(np.asarray(log_start,dtype=float),np.asarray(log_end,dtype=float))
    if (not np.isfinite(x).all() or not np.isfinite(y).all() or
            not np.isfinite([log_barrier,sigma,duration]).all() or sigma<0 or duration<=0):
        raise ValueError("expected finite endpoints, nonnegative sigma, positive duration")
    hit=np.minimum(x,y)<=log_barrier
    result=np.ones(x.shape)
    safe=~hit
    if sigma==0: result[safe]=0.
    else:
        result[safe]=np.exp(-2*(x[safe]-log_barrier)*(y[safe]-log_barrier)/
                            (sigma*sigma*duration))
    return result
