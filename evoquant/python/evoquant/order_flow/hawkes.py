"""Small univariate exponential Hawkes utilities for research and diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class ExponentialHawkes:
    """Linear Hawkes process with intensity mu + alpha*sum(exp(-beta*age)).

    Parameters use inverse seconds when event times are expressed in seconds.
    Stationary methods require alpha < beta.
    """

    mu: float
    alpha: float
    beta: float

    def __post_init__(self) -> None:
        if self.mu <= 0 or self.alpha < 0 or self.beta <= 0:
            raise ValueError("require mu>0, alpha>=0, beta>0")

    @property
    def branching_ratio(self) -> float:
        return self.alpha / self.beta

    @property
    def stationary_mean_rate(self) -> float:
        if self.alpha >= self.beta:
            raise ValueError("stationary mean requires alpha < beta")
        return self.mu / (1.0 - self.branching_ratio)

    def log_likelihood(self, event_times: np.ndarray | list[float], horizon: float) -> float:
        """Conditional log likelihood on [0,horizon], with no prehistory."""
        times = np.asarray(event_times, dtype=float)
        if horizon < 0 or np.any(~np.isfinite(times)):
            raise ValueError("horizon and event times must be finite and valid")
        if np.any(times < 0) or np.any(times > horizon) or np.any(np.diff(times) <= 0):
            raise ValueError("event times must be strictly increasing in [0,horizon]")
        state = 0.0
        previous = 0.0
        log_sum = 0.0
        for time in times:
            state *= math.exp(-self.beta * (time - previous))
            log_sum += math.log(self.mu + state)
            state += self.alpha
            previous = float(time)
        compensator = self.mu * horizon
        if len(times):
            compensator += self.alpha / self.beta * float(
                np.sum(-np.expm1(-self.beta * (horizon - times)))
            )
        return log_sum - compensator

    def conditional_mean_rate(self, intensity_now: float, horizon: float) -> float:
        """Expected intensity at horizon given current predictable intensity."""
        if self.alpha >= self.beta:
            raise ValueError("stationary conditional-mean formula requires alpha < beta")
        if intensity_now < 0 or horizon < 0:
            raise ValueError("intensity and horizon must be nonnegative")
        kappa = self.beta - self.alpha
        mean = self.stationary_mean_rate
        return mean + (intensity_now - mean) * math.exp(-kappa * horizon)

    def expected_count(self, intensity_now: float, horizon: float) -> float:
        """Expected event count in the next horizon, conditional on current intensity."""
        if self.alpha >= self.beta:
            raise ValueError("stationary conditional-mean formula requires alpha < beta")
        if intensity_now < 0 or horizon < 0:
            raise ValueError("intensity and horizon must be nonnegative")
        kappa = self.beta - self.alpha
        mean = self.stationary_mean_rate
        return mean * horizon + (intensity_now - mean) * (-math.expm1(-kappa * horizon)) / kappa

    def simulate(self, horizon: float, rng: np.random.Generator) -> np.ndarray:
        """Ogata thinning simulation with an exponential-kernel upper bound."""
        if horizon < 0:
            raise ValueError("horizon must be nonnegative")
        time = 0.0
        previous_time = 0.0
        state = 0.0
        events: list[float] = []
        while time < horizon:
            upper = self.mu + state
            time += float(rng.exponential(1.0 / upper))
            if time >= horizon:
                break
            state *= math.exp(-self.beta * (time - previous_time))
            previous_time = time
            intensity = self.mu + state
            if rng.random() <= intensity / upper:
                events.append(time)
                state += self.alpha
        return np.asarray(events, dtype=float)
