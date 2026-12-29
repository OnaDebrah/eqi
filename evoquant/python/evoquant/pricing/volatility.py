"""Chapter 22 teaching kernels: decimal returns, years, currency prices.

No market-data access or global RNG. Heston quadrature is a finite numerical
approximation; users must check cutoff/node sensitivity for their domain.
"""
from functools import lru_cache
import math
import numpy as np
from scipy.special import ndtr
from scipy.stats import poisson
from scipy.optimize import brentq
from ..errors import NumericalError


def garch_filter(residuals, omega: float, alpha: float, beta: float, h0: float):
    """Return n+1 variances: h[t] precedes residual[t], h[n] forecasts next."""
    e = np.asarray(residuals, dtype=float)
    if e.ndim != 1 or not np.all(np.isfinite(e)):
        raise ValueError('finite one-dimensional residuals required')
    if not all(map(math.isfinite, (omega, alpha, beta, h0))):
        raise ValueError('finite parameters required')
    if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 1 or h0 <= 0:
        raise ValueError('positive finite-variance stationary specification required')
    h = np.empty(len(e) + 1)
    h[0] = h0
    for t, x in enumerate(e):
        h[t+1] = omega + alpha*x*x + beta*h[t]
    if not np.all(np.isfinite(h)):
        raise NumericalError('variance overflow')
    return h


def _contract(s, k, t, r, q):
    if not all(np.all(np.isfinite(x)) for x in (s, k, t, r, q)):
        raise ValueError('nonfinite contract')
    if s <= 0 or np.any(np.asarray(k) <= 0) or t <= 0:
        raise ValueError('positive spot, strike and maturity required')


def bsm_call(s, k, t, r, q, sigma):
    """European call with deterministic carry; handles zero volatility."""
    _contract(s, k, t, r, q)
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError('nonnegative finite volatility required')
    k = np.asarray(k, dtype=float)
    if sigma == 0:
        return np.maximum(s*math.exp(-q*t)-k*math.exp(-r*t), 0)
    a = sigma*math.sqrt(t)
    d1 = (np.log(s/k)+(r-q)*t)/a + a/2
    return s*math.exp(-q*t)*ndtr(d1)-k*math.exp(-r*t)*ndtr(d1-a)


def implied_vol(price, s, k, t, r, q):
    """Invert a strictly interior call value; reject boundary/invalid values."""
    _contract(s, k, t, r, q)
    lo = max(s*math.exp(-q*t)-k*math.exp(-r*t), 0)
    hi = s*math.exp(-q*t)
    if not math.isfinite(price) or not lo < price < hi:
        raise ValueError('call price must be strictly inside arbitrage bounds')
    upper = 1.
    while bsm_call(s, k, t, r, q, upper) < price and upper < 64:
        upper *= 2
    return brentq(lambda v: float(bsm_call(s,k,t,r,q,v))-price, 0, upper, xtol=1e-12)


def merton_call(s, k, t, r, q, sigma, intensity, jump_mean, jump_sd, tol=1e-10):
    """Lognormal-jump call; returns (price, absolute truncation bound, nmax).

    Parameters are under Q. Intensity per year; jump_mean/sd are log jumps.
    The bound is S exp(-qT) times a Poisson(lambda*T*E[J]) survival probability.
    """
    _contract(s, k, t, r, q)
    if not all(map(math.isfinite,(sigma,intensity,jump_mean,jump_sd,tol))):
        raise ValueError('finite parameters required')
    if sigma < 0 or intensity < 0 or jump_sd < 0 or tol <= 0:
        raise ValueError('invalid jump specification')
    a = math.exp(jump_mean+jump_sd**2/2)
    mean = intensity*t
    tilted = mean*a
    nmax = max(0, int(poisson.isf(min(tol/(s*math.exp(-q*t)), .5), tilted))) if tilted else 0
    n = np.arange(nmax+1)
    prob = poisson.pmf(n, mean)
    variance = sigma*sigma*t+n*jump_sd**2
    logmean = math.log(s)+(r-q-intensity*(a-1)-sigma*sigma/2)*t+n*jump_mean
    expected = np.exp(logmean+variance/2)
    root = np.sqrt(variance)
    safe = np.where(root > 0, root, 1.)
    d2 = (logmean-np.log(k))/safe
    conditional = expected*ndtr(d2+root)-k*ndtr(d2)
    conditional = np.where(root > 0, conditional, np.maximum(expected-k,0))
    price = math.exp(-r*t)*np.dot(prob, conditional)
    bound = s*math.exp(-q*t)*poisson.sf(nmax, tilted)
    return float(price), float(bound), nmax


def heston_cf(u, s, t, r, q, kappa, theta, xi, rho, v0):
    """Characteristic function of log(S_T) under Q; Re(d)>=0 branch.

    Positive xi required; xi=0 is handled by the call-price function.
    """
    u = np.asarray(u, dtype=complex)
    b = kappa-rho*xi*1j*u
    d = np.sqrt(b*b+xi*xi*(u*u+1j*u))
    d = np.where(d.real < 0, -d, d)
    g = (b-d)/(b+d)
    decay = np.exp(-d*t)
    c = kappa*theta/xi**2*((b-d)*t-2*(np.log1p(-g*decay)-np.log1p(-g)))
    dv = (b-d)/xi**2*(1-decay)/(1-g*decay)
    return np.exp(1j*u*(math.log(s)+(r-q)*t)+c+dv*v0)


@lru_cache(maxsize=16)
def _quadrature(nodes, cutoff):
    x, w = np.polynomial.legendre.leggauss(nodes)
    return (x+1)*cutoff/2, w*cutoff/2


def heston_call(s, k, t, r, q, kappa, theta, xi, rho, v0, nodes=256, cutoff=200.):
    """European call array; kappa>0, theta/v0>0, xi>=0, abs(rho)<1.

    Returns raw quadrature values (no clipping of arbitrage violations).
    """
    _contract(s, k, t, r, q)
    if not all(map(math.isfinite,(kappa,theta,xi,rho,v0,cutoff))):
        raise ValueError('finite Heston parameters required')
    if min(kappa,theta,v0,cutoff) <= 0 or xi < 0 or abs(rho) >= 1:
        raise ValueError('invalid Heston parameters')
    if not isinstance(nodes,int) or nodes < 16:
        raise ValueError('at least 16 quadrature nodes required')
    if xi == 0:
        total = theta*t+(v0-theta)*(-math.expm1(-kappa*t))/kappa
        return bsm_call(s,k,t,r,q,math.sqrt(total/t))
    u, w = _quadrature(nodes,cutoff)
    strikes = np.atleast_1d(np.asarray(k,dtype=float))
    phase = np.exp(-1j*np.log(strikes)[:,None]*u)
    args = (s,t,r,q,kappa,theta,xi,rho,v0)
    p2 = .5+(np.real(phase*heston_cf(u,*args)/(1j*u))@w)/math.pi
    p1 = .5+(np.real(phase*heston_cf(u-1j,*args)/(1j*u*s*math.exp((r-q)*t)))@w)/math.pi
    result = s*math.exp(-q*t)*p1-strikes*math.exp(-r*t)*p2
    return float(result[0]) if np.ndim(k)==0 else result


def sabr_iv(f, k, t, alpha, beta, rho, nu):
    """Hagan lognormal implied-volatility approximation; positive F,K only."""
    if not all(map(math.isfinite,(f,k,t,alpha,beta,rho,nu))):
        raise ValueError('finite SABR parameters required')
    if min(f,k,alpha) <= 0 or t < 0 or not 0 <= beta <= 1 or abs(rho)>=1 or nu<0:
        raise ValueError('invalid SABR domain')
    ell = math.log(f/k)
    b = 1-beta
    fk = (f*k)**(b/2)
    z = nu*fk*ell/alpha
    if abs(z)<1e-5:
        ratio = 1-rho*z/2+(2-3*rho*rho)*z*z/12
    else:
        x = math.log((math.sqrt(1-2*rho*z+z*z)+z-rho)/(1-rho))
        ratio = z/x
    leading = alpha/(fk*(1+b*b*ell*ell/24+b**4*ell**4/1920))
    correction = (b*b*alpha*alpha/(24*fk*fk)+rho*beta*nu*alpha/(4*fk)+(2-3*rho*rho)*nu*nu/24)
    result = leading*ratio*(1+correction*t)
    if result <= 0:
        raise ValueError('asymptotic volatility nonpositive: approximation invalid')
    return result
