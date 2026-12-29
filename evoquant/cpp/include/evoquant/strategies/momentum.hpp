#pragma once
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <algorithm>
#include <vector>

namespace evoquant {
// Cross-sectional momentum analytics (header-only, deterministic).
// Returns are simple monthly returns in row-major assets x months order.

inline std::vector<double> xs_scores(const std::vector<double>& returns,
                                     std::size_t assets, std::size_t months,
                                     std::size_t lookback, std::size_t skip = 1) {
    if (assets == 0 || months == 0 || returns.size() != assets * months)
        throw std::invalid_argument("xs_scores: shape mismatch");
    if (lookback < 1) throw std::invalid_argument("xs_scores: lookback >= 1");
    if (lookback + skip > months)
        throw std::invalid_argument("xs_scores: window exceeds sample");
    std::vector<double> out(assets * months,
                            std::numeric_limits<double>::quiet_NaN());
    for (std::size_t t = lookback + skip; t < months; ++t) {
        for (std::size_t i = 0; i < assets; ++i) {
            double growth = 1.0;
            for (std::size_t j = 0; j < lookback; ++j) {
                const std::size_t col = t - lookback - skip + 1 + j;
                const double r = returns[i * months + col];
                if (!std::isfinite(r))
                    throw std::invalid_argument("xs_scores: non-finite return");
                growth *= 1.0 + r;
            }
            out[i * months + t] = growth - 1.0;
        }
    }
    return out;
}

inline std::vector<double> quantile_weights(
    const std::vector<double>& scores, std::size_t assets, std::size_t months,
    std::size_t n_quantiles = 5) {
    if (assets == 0 || months == 0 || scores.size() != assets * months)
        throw std::invalid_argument("quantile_weights: shape mismatch");
    if (n_quantiles < 2)
        throw std::invalid_argument("quantile_weights: at least two quantiles");
    const std::size_t k = assets / n_quantiles;
    std::vector<double> out(assets * months, 0.0);
    for (std::size_t t = 0; t < months; ++t) {
        std::vector<std::size_t> valid;
        for (std::size_t i = 0; i < assets; ++i)
            if (std::isfinite(scores[i * months + t])) valid.push_back(i);
        if (valid.size() < 2 * k) continue;
        std::vector<std::size_t> order = valid;
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return scores[a * months + t] < scores[b * months + t];
        });
        for (std::size_t j = 0; j < k; ++j) {
            out[order[j] * months + t] = -1.0 / static_cast<double>(k);
            out[order[valid.size() - 1 - j] * months + t] = 1.0 / static_cast<double>(k);
        }
    }
    return out;
}
}  // namespace evoquant
