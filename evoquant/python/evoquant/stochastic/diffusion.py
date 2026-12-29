"""Reference scalar diffusion transitions; caller owns random generator."""
import numpy as np


def gbm_step(x, mu, sigma, dt, z):
    if dt < 0 or sigma < 0:
        raise ValueError('invalid time or volatility')
    return np.asarray(x)*np.exp((mu-sigma**2/2)*dt+sigma*np.sqrt(dt)*z)


def ou_step(x, kappa, mean, sigma, dt, z):
    if kappa <= 0 or sigma < 0 or dt < 0:
        raise ValueError('invalid OU parameters')
    return mean+(np.asarray(x)-mean)*np.exp(-kappa*dt)+sigma*np.sqrt(-np.expm1(-2*kappa*dt)/(2*kappa))*z


def cir_step(x, kappa, mean, sigma, dt, rng):
    x=np.asarray(x)
    if kappa <= 0 or mean <= 0 or sigma <= 0 or dt <= 0 or np.any(x<0):
        raise ValueError('invalid CIR parameters')
    c=sigma**2*(-np.expm1(-kappa*dt))/(4*kappa)
    return c*rng.noncentral_chisquare(4*kappa*mean/sigma**2,x*np.exp(-kappa*dt)/c)


def gbm_discrete(x, mu, sigma, dt, dw, milstein=False):
    return x*(1+mu*dt+sigma*dw+(0.5*sigma**2*(dw**2-dt) if milstein else 0))
