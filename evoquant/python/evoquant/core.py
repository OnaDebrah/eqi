"""Small dependency-free reference kernels; no market execution."""
from math import isfinite, isclose
from datetime import datetime

def portfolio_variance(weights, covariance):
    n = len(weights)
    if not n or len(covariance) != n or any(len(row) != n for row in covariance):
        raise ValueError("shape mismatch")
    if not all(isfinite(x) for x in weights) or not all(isfinite(x) for row in covariance for x in row):
        raise ValueError("nonfinite input")
    if any(not isclose(covariance[i][j], covariance[j][i], rel_tol=1e-12, abs_tol=1e-12) for i in range(n) for j in range(n)):
        raise ValueError("covariance must be symmetric")
    # PSD is a caller precondition; this is not a covariance estimator.
    return sum(weights[i]*covariance[i][j]*weights[j] for i in range(n) for j in range(n))

def abm_moments(s0, mu, sigma, t):
    if not all(map(isfinite, (s0, mu, sigma, t))) or sigma < 0 or t < 0:
        raise ValueError("invalid ABM parameters")
    return s0 + mu*t, sigma*sigma*t

def asof_value(records, decision):
    # Records: (event, available, value); one instrument and field per call.
    if decision.tzinfo is None or decision.utcoffset() is None:
        raise ValueError("timezone required")
    eligible = []
    seen = set()
    for event, available, value in records:
        if any(t.tzinfo is None or t.utcoffset() is None for t in (event, available)) or event > available:
            raise ValueError("invalid timestamps")
        if (event, available) in seen:
            raise ValueError("ambiguous revision")
        seen.add((event, available))
        if available <= decision:
            eligible.append((event, available, value))
    return max(eligible, key=lambda x: (x[0], x[1]))[2] if eligible else None
