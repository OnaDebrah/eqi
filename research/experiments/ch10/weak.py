"""Reproduce the two smooth-payoff comparisons in C10-WEAK-02."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import t
from evoquant.stochastic.diffusion import gbm_discrete, gbm_step


def compare(steps, rng):
    mu, sigma = 0.05, 0.3
    h = 1 / steps
    batches = []
    for _ in range(32):
        dw = rng.normal(scale=np.sqrt(h), size=(steps, 1024))
        euler = np.ones(1024)
        for increment in dw:
            euler = gbm_discrete(euler, mu, sigma, h, increment)
        exact = gbm_step(1, mu, sigma, 1, dw.sum(axis=0))
        batches.append([(euler - exact).mean(), (euler**2 - exact**2).mean()])
    estimates = np.mean(batches, axis=0)
    errors = np.std(batches, axis=0, ddof=1) / np.sqrt(len(batches))
    biases = [(1 + mu*h)**steps - np.exp(mu),
              ((1 + mu*h)**2 + sigma**2*h)**steps - np.exp(2*mu + sigma**2)]
    result = {}
    for name, estimate, error, bias in zip(("level", "square"), estimates, errors, biases):
        half = t.ppf(.975, len(batches)-1) * error
        result[name] = dict(estimate=estimate, se=error, analytic=bias,
                            interval=[estimate-half, estimate+half])
    return result


if __name__ == "__main__":
    rng = np.random.Generator(np.random.PCG64(1002027))
    results = {n: compare(n, rng) for n in (4, 16, 64, 256)}
    Path(__file__).with_name("results").joinpath("weak_v2.json").write_text(
        json.dumps(results, indent=2) + "\n")
