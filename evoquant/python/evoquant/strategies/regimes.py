"""Gaussian hidden Markov models for regime switching.

A two- or three-state HMM with Gaussian emissions ``r_t | S_t=k ~ N(mu_k, Sigma_k)``
and a row-stochastic transition matrix ``P``. The forward-backward recursions are
computed in log space; Baum-Welch is the EM algorithm for the parameters; Viterbi
returns the most likely state path.
"""
import numpy as np
from scipy import stats

from evoquant.sampling import cholesky_multivariate_normal

__all__ = ["simulate_hmm", "forward_backward", "baum_welch", "viterbi",
           "filtered_probabilities", "detection_delay", "regime_weights",
           "blend_weights"]


def _validate_hmm(mu, cov, P, pi):
    mu = np.asarray(mu, dtype=float)
    cov = np.asarray(cov, dtype=float)
    P = np.asarray(P, dtype=float)
    pi = np.asarray(pi, dtype=float)
    k = mu.shape[0]
    if cov.shape != (k, mu.shape[1], mu.shape[1]):
        raise ValueError("cov must be states x assets x assets")
    if P.shape != (k, k) or pi.shape != (k,):
        raise ValueError("transition and initial shapes must match states")
    if np.any(P < 0) or not np.allclose(P.sum(axis=1), 1.0, atol=1e-9):
        raise ValueError("rows of P must sum to one")
    if np.any(pi < 0) or not np.isclose(pi.sum(), 1.0, atol=1e-9):
        raise ValueError("initial distribution must sum to one")
    return mu, cov, P, pi


def _log_emission(x, mu, cov):
    k, n = mu.shape[0], x.shape[0]
    out = np.empty((n, k))
    for s in range(k):
        out[:, s] = stats.multivariate_normal.logpdf(x, mean=mu[s], cov=cov[s],
                                                     allow_singular=True)
    return out


def simulate_hmm(mu, cov, P, pi, n_steps, seed=0):
    """Simulate states and observations from a Gaussian HMM."""
    mu, cov, P, pi = _validate_hmm(mu, cov, P, pi)
    rng = np.random.default_rng(seed)
    k = mu.shape[0]
    states = np.empty(n_steps, dtype=int)
    states[0] = rng.choice(k, p=pi)
    for t in range(1, n_steps):
        states[t] = rng.choice(k, p=P[states[t - 1]])
    x = np.empty((n_steps, mu.shape[1]))
    for t, s in enumerate(states):
        x[t] = cholesky_multivariate_normal(rng, mu[s], cov[s])
    return x, states


def _forward_backward_full(x, mu, cov, P, pi):
    mu, cov, P, pi = _validate_hmm(mu, cov, P, pi)
    x = np.asarray(x, dtype=float)
    n, k = x.shape[0], mu.shape[0]
    logB = _log_emission(x, mu, cov)
    logP = np.log(np.maximum(P, 1e-300))
    logpi = np.log(np.maximum(pi, 1e-300))
    alpha = np.empty((n, k))
    alpha[0] = logpi + logB[0]
    for t in range(1, n):
        m = alpha[t - 1][:, None] + logP
        alpha[t] = logB[t] + np.logaddexp.reduce(m, axis=0)
    ll = float(np.logaddexp.reduce(alpha[-1]))
    beta = np.zeros((n, k))
    for t in range(n - 2, -1, -1):
        m = logP + logB[t + 1][None, :] + beta[t + 1][None, :]
        beta[t] = np.logaddexp.reduce(m, axis=1)
    return alpha, beta, logB, ll


def forward_backward(x, mu, cov, P, pi):
    """Forward-backward in log space.

    Returns filtered (alpha_t), smoothed (gamma_t) and the log-likelihood.
    """
    alpha, beta, _, ll = _forward_backward_full(x, mu, cov, P, pi)
    gamma = alpha + beta
    gamma -= np.logaddexp.reduce(gamma, axis=1, keepdims=True)
    filtered = alpha - np.logaddexp.reduce(alpha, axis=1, keepdims=True)
    return np.exp(filtered), np.exp(gamma), ll


def filtered_probabilities(x, mu, cov, P, pi):
    return forward_backward(x, mu, cov, P, pi)[0]


def viterbi(x, mu, cov, P, pi):
    """Most likely state path by dynamic programming."""
    mu, cov, P, pi = _validate_hmm(mu, cov, P, pi)
    x = np.asarray(x, dtype=float)
    n, k = x.shape[0], mu.shape[0]
    logB = _log_emission(x, mu, cov)
    logP = np.log(np.maximum(P, 1e-300))
    delta = np.empty((n, k))
    back = np.zeros((n, k), dtype=int)
    delta[0] = np.log(np.maximum(pi, 1e-300)) + logB[0]
    for t in range(1, n):
        scores = delta[t - 1][:, None] + logP
        back[t] = np.argmax(scores, axis=0)
        delta[t] = scores[back[t], np.arange(k)] + logB[t]
    path = np.empty(n, dtype=int)
    path[-1] = int(np.argmax(delta[-1]))
    for t in range(n - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]
    return path


def _m_step(x, gamma):
    n, k = gamma.shape
    weights = gamma.sum(axis=0) + 1e-10
    mu = (gamma.T @ x) / weights[:, None]
    cov = np.empty((k, x.shape[1], x.shape[1]))
    for s in range(k):
        d = x - mu[s]
        cov[s] = (d * gamma[:, s][:, None]).T @ d / weights[s]
        cov[s] += 1e-8 * np.eye(x.shape[1])
    return mu, cov


def baum_welch(x, n_states=2, n_iter=50, tol=1e-6, seed=0):
    """Fit a Gaussian HMM by EM, returning parameters and the log-likelihood."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or n_states < 2:
        raise ValueError("observations x assets and at least two states required")
    n, d = x.shape
    z = x @ np.linalg.svd(x - x.mean(axis=0), full_matrices=False)[2][0]
    order = np.argsort(z)
    chunks = np.array_split(order, n_states)
    mu = np.array([x[c].mean(axis=0) for c in chunks])
    cov = np.array([np.cov(x[c], rowvar=False) + 1e-6 * np.eye(d) for c in chunks])
    P = np.full((n_states, n_states), 0.1 / max(n_states - 1, 1))
    np.fill_diagonal(P, 0.9)
    pi = np.full(n_states, 1.0 / n_states)
    previous = -np.inf
    for _ in range(n_iter):
        alpha, beta, logB, ll = _forward_backward_full(x, mu, cov, P, pi)
        gamma = alpha + beta
        gamma -= np.logaddexp.reduce(gamma, axis=1, keepdims=True)
        gamma = np.exp(gamma)
        if ll - previous < tol:
            break
        previous = ll
        mu, cov = _m_step(x, gamma)
        logP = np.log(np.maximum(P, 1e-300))
        xi_sum = np.zeros((n_states, n_states))
        for t in range(n - 1):
            logxi = (alpha[t][:, None] + logP + logB[t + 1][None, :]
                     + beta[t + 1][None, :] - ll)
            xi_sum += np.exp(logxi)
        P = xi_sum / np.maximum(xi_sum.sum(axis=1, keepdims=True), 1e-300)
        pi = gamma[0] / gamma[0].sum()
    _, gamma, ll = forward_backward(x, mu, cov, P, pi)
    return {"mu": mu, "cov": cov, "P": P, "pi": pi, "gamma": gamma,
            "loglik": ll}


def detection_delay(true_states, filtered, stress_state=1, threshold=0.5):
    """First month at which the filtered probability of the stress state
    exceeds ``threshold`` after each true stress onset; returns delays."""
    true_states = np.asarray(true_states)
    p = np.asarray(filtered)[:, stress_state]
    onsets = np.where((true_states[1:] == stress_state)
                      & (true_states[:-1] != stress_state))[0] + 1
    delays = []
    for onset in onsets:
        after = np.where(p[onset:] >= threshold)[0]
        delays.append(int(after[0]) if after.size else np.nan)
    return np.array(delays, dtype=float)


def regime_weights(mu, cov, lam=3.0):
    """Long-only mean-variance weights for one regime (simplex, no cash)."""
    mu = np.asarray(mu, dtype=float)
    cov = np.asarray(cov, dtype=float)
    if cov.shape != (mu.size, mu.size) or lam <= 0:
        raise ValueError("covariance shape and positive lam required")
    raw = np.linalg.pinv(cov) @ mu / lam
    # Project onto the simplex by the sort-based algorithm.
    u = np.sort(raw)[::-1]
    css = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, u.size + 1) > (css - 1.0))[0]
    theta = (css[rho[-1]] - 1.0) / (rho[-1] + 1.0) if rho.size else 0.0
    w = np.maximum(raw - theta, 0.0)
    return w / w.sum()


def blend_weights(probabilities, weights):
    """Blend regime weights with the filtered state probabilities."""
    p = np.asarray(probabilities, dtype=float)
    w = np.asarray(weights, dtype=float)
    one_dim = p.ndim == 1
    if one_dim:
        p = p[None, :]
    if w.shape[0] != p.shape[1]:
        raise ValueError("one weight vector per state required")
    out = p @ w
    return out[0] if one_dim else out
