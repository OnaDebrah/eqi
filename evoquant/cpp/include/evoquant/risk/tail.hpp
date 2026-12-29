#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace evoquant {
// Historical VaR/ES and the Kupiec proportion-of-failures test (header-only).
// Losses are positive; the quantile uses the "higher" convention.

inline std::vector<double> sorted_losses(std::span<const double> losses) {
    if (losses.size() < 10)
        throw std::invalid_argument("sorted_losses: length >= 10 required");
    std::vector<double> x(losses.begin(), losses.end());
    std::sort(x.begin(), x.end());
    return x;
}

inline double historical_var(std::span<const double> losses, double level = 0.99) {
    if (!(level > 0.5 && level < 1.0))
        throw std::invalid_argument("historical_var: level in (0.5, 1)");
    const auto x = sorted_losses(losses);
    const double pos = level * static_cast<double>(x.size() - 1);
    std::size_t idx = static_cast<std::size_t>(std::ceil(pos));
    if (idx >= x.size()) idx = x.size() - 1;
    return x[idx];
}

inline double historical_es(std::span<const double> losses, double level = 0.99) {
    const double var = historical_var(losses, level);
    double sum = 0.0;
    std::size_t count = 0;
    for (double value : losses) {
        if (value >= var) { sum += value; ++count; }
    }
    return count ? sum / static_cast<double>(count) : var;
}

inline double kupiec_pof(std::span<const int> hits, std::size_t n, double level) {
    if (n == 0 || hits.size() != n || !(level > 0.5 && level < 1.0))
        throw std::invalid_argument("kupiec_pof: matching counts and level");
    std::size_t x = 0;
    for (int h : hits) x += (h ? 1u : 0u);
    const double p = 1.0 - level;
    const double n_d = static_cast<double>(n);
    const double x_d = static_cast<double>(x);
    double lr = 0.0;
    if (x == 0) { lr = -2.0 * n_d * std::log(1.0 - p); }
    else if (x == n) { lr = -2.0 * n_d * std::log(p); }
    else {
        const double ph = x_d / n_d;
        lr = -2.0 * ((n_d - x_d) * std::log(1.0 - p) + x_d * std::log(p)
                     - (n_d - x_d) * std::log(1.0 - ph) - x_d * std::log(ph));
    }
    return lr;
}

inline double chi2_1_sf(double x) {
    return std::erfc(std::sqrt(std::max(x, 0.0) / 2.0));
}
}  // namespace evoquant
