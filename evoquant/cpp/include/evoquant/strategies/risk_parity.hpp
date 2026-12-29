#pragma once
#include <cmath>
#include <cstddef>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace evoquant {
// Risk contribution and risk-budgeting weights for a covariance matrix given
// in row-major order (assets x assets). The risk contributions sum to the
// portfolio volatility; the fractional contributions sum to one.

inline double portfolio_vol(std::span<const double> w,
                            std::span<const double> cov, std::size_t n) {
    if (w.size() != n || cov.size() != n * n)
        throw std::invalid_argument("portfolio_vol: dimension mismatch");
    double var = 0.0;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            var += w[i] * cov[i * n + j] * w[j];
    if (!(var > 0.0)) throw std::invalid_argument("portfolio_vol: nonpositive variance");
    return std::sqrt(var);
}

inline std::vector<double> risk_contributions(std::span<const double> w,
                                              std::span<const double> cov,
                                              std::size_t n) {
    const double vol = portfolio_vol(w, cov, n);
    std::vector<double> rc(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        double marginal = 0.0;
        for (std::size_t j = 0; j < n; ++j) marginal += cov[i * n + j] * w[j];
        rc[i] = w[i] * marginal / vol;
    }
    return rc;
}

inline std::vector<double> erc_weights(std::span<const double> cov, std::size_t n,
                                       double tol = 1e-14, int max_iter = 10000) {
    if (cov.size() != n * n || n < 2)
        throw std::invalid_argument("erc_weights: square covariance of dim >= 2");
    for (std::size_t i = 0; i < n; ++i)
        if (!(cov[i * n + i] > 0.0))
            throw std::invalid_argument("erc_weights: positive variances");
    std::vector<double> w(n), w_old(n);
    double total = 0.0;
    for (std::size_t i = 0; i < n; ++i) { w[i] = 1.0 / std::sqrt(cov[i * n + i]); total += w[i]; }
    for (double& value : w) value /= total;
    const double budget = 1.0 / static_cast<double>(n);
    for (int iter = 0; iter < max_iter; ++iter) {
        w_old = w;
        for (std::size_t i = 0; i < n; ++i) {
            double cross = 0.0;
            for (std::size_t j = 0; j < n; ++j)
                if (j != i) cross += cov[i * n + j] * w[j];
            const double a = cov[i * n + i];
            w[i] = (-cross + std::sqrt(cross * cross + 4.0 * a * budget)) / (2.0 * a);
        }
        double diff = 0.0;
        for (std::size_t i = 0; i < n; ++i) diff = std::max(diff, std::fabs(w[i] - w_old[i]));
        if (diff < tol) break;
    }
    total = std::accumulate(w.begin(), w.end(), 0.0);
    for (double& value : w) value /= total;
    return w;
}
}  // namespace evoquant
