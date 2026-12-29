#pragma once
#include <cmath>
#include <cstddef>
#include <span>
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace evoquant {
// Mean-reversion analytics (header-only, deterministic).
// Time in years, dt the observation step, spread in price units.

inline double ou_half_life_from_theta(double theta) {
    if (!(theta > 0.0)) throw std::invalid_argument("theta must be positive");
    return std::log(2.0) / theta;
}

struct OuFit {
    double theta;
    double mu;
    double sigma;
    double half_life;
    double slope;
};

inline OuFit ar1_fit(std::span<const double> x, double dt = 1.0 / 252.0) {
    if (x.size() < 10 || !(dt > 0.0))
        throw std::invalid_argument("ar1_fit: path >= 10 and dt > 0");
    const std::size_t n = x.size() - 1;
    double mean_x = 0.0, mean_y = 0.0;
    for (std::size_t i = 0; i < n; ++i) { mean_x += x[i]; mean_y += x[i + 1]; }
    mean_x /= n; mean_y /= n;
    double sxx = 0.0, sxy = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        sxx += (x[i] - mean_x) * (x[i] - mean_x);
        sxy += (x[i] - mean_x) * (x[i + 1] - mean_y);
    }
    if (!(sxx > 0.0)) throw std::invalid_argument("ar1_fit: degenerate path");
    const double b = sxy / sxx;
    if (!(b > 0.0 && b < 1.0))
        throw std::invalid_argument("ar1_fit: slope outside (0, 1)");
    const double a = mean_y - b * mean_x;
    double s2 = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double e = x[i + 1] - (a + b * x[i]);
        s2 += e * e;
    }
    if (n < 3) throw std::invalid_argument("ar1_fit: too few transitions");
    s2 /= static_cast<double>(n - 2);
    const double theta = -std::log(b) / dt;
    return OuFit{theta, a / (1.0 - b),
                 std::sqrt(std::max(s2 * 2.0 * theta / (1.0 - b * b), 0.0)),
                 std::log(2.0) / theta, b};
}

inline std::vector<double> zscore_positions(std::span<const double> z,
                                            double entry = 2.0, double exit = 0.5,
                                            int max_hold = 126) {
    if (!(entry > exit) || exit < 0.0 || max_hold < 1)
        throw std::invalid_argument("zscore_positions: entry > exit >= 0 and max_hold >= 1");
    std::vector<double> pos(z.size(), 0.0);
    int state = 0, held = 0;
    for (std::size_t t = 0; t < z.size(); ++t) {
        if (!std::isfinite(z[t])) { state = 0; held = 0; pos[t] = 0.0; continue; }
        if (state == 0) {
            if (z[t] >= entry) { state = -1; held = 0; }
            else if (z[t] <= -entry) { state = 1; held = 0; }
        } else {
            ++held;
            if (std::fabs(z[t]) <= exit || held > max_hold) { state = 0; held = 0; }
        }
        pos[t] = static_cast<double>(state);
    }
    return pos;
}
}  // namespace evoquant
