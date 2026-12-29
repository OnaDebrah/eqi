#pragma once
#include <cmath>
#include <stdexcept>

namespace evoquant {
struct FilterState {
    double mean;
    double variance;
};

inline double ar1_forecast(double last, double intercept, double coefficient) {
    return intercept + coefficient * last;
}

inline FilterState filter_step(FilterState state, double observation, double phi,
                               double intercept, double q, double r) {
    if (!std::isfinite(state.mean) || !std::isfinite(state.variance) ||
        !std::isfinite(observation) || !std::isfinite(phi) || !std::isfinite(intercept) ||
        !std::isfinite(q) || !std::isfinite(r) || state.variance < 0 || q < 0 || r <= 0)
        throw std::invalid_argument("invalid scalar filter input");
    const double prior = ar1_forecast(state.mean, intercept, phi);
    const double variance = phi * phi * state.variance + q;
    const double gain = variance / (variance + r);
    return {prior + gain * (observation - prior), gain * r};
}
}
