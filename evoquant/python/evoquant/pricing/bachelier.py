"""Normal forward option model; volatility in price units per sqrt(year)."""
import math

def cdf(x): return 0.5*math.erfc(-x/math.sqrt(2))
def pdf(x): return math.exp(-0.5*x*x)/math.sqrt(2*math.pi)

def price(forward,strike,vol,t,rate=0.0,put=False):
    if not all(map(math.isfinite,(forward,strike,vol,t,rate))) or vol<0 or t<0:
        raise ValueError('invalid parameters')
    m=(strike-forward) if put else (forward-strike)
    a=vol*math.sqrt(t)
    return math.exp(-rate*t)*(max(m,0) if a==0 else max(0,m*cdf(m/a)+a*pdf(m/a)))
