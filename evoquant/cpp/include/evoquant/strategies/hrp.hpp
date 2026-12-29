#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace evoquant {
// Hierarchical risk parity allocation (header-only).
// The Python component builds the dendrogram; this component implements the
// correlation distance and the recursive bisection of a quasi-diagonal order.

inline std::vector<double> corr_distance(std::span<const double> corr, std::size_t n) {
    if (corr.size() != n * n || n < 2)
        throw std::invalid_argument("corr_distance: square matrix of dim >= 2");
    std::vector<double> d(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            double rho = corr[i * n + j];
            if (std::fabs(rho) > 1.0 + 1e-9)
                throw std::invalid_argument("corr_distance: rho outside [-1, 1]");
            rho = std::min(std::max(rho, -1.0), 1.0);
            d[i * n + j] = std::sqrt(std::max((1.0 - rho) / 2.0, 0.0));
        }
    }
    return d;
}

inline double cluster_variance(std::span<const double> cov, std::size_t n,
                               std::span<const std::size_t> idx) {
    double sum_inv = 0.0;
    for (std::size_t i : idx) {
        const double var = cov[i * n + i];
        if (!(var > 0.0)) throw std::invalid_argument("cluster_variance: zero variance");
        sum_inv += 1.0 / std::sqrt(var);
    }
    if (!(sum_inv > 0.0)) throw std::invalid_argument("cluster_variance: zero scale");
    double value = 0.0;
    for (std::size_t i : idx) {
        for (std::size_t j : idx) {
            const double wi = (1.0 / std::sqrt(cov[i * n + i])) / sum_inv;
            const double wj = (1.0 / std::sqrt(cov[j * n + j])) / sum_inv;
            value += wi * wj * cov[i * n + j];
        }
    }
    return value;
}

inline std::vector<double> hrp_weights(std::span<const double> cov, std::size_t n,
                                       std::span<const std::size_t> order) {
    if (cov.size() != n * n || order.size() != n)
        throw std::invalid_argument("hrp_weights: covariance and order must match");
    std::vector<double> w(n, 1.0);
    std::vector<std::vector<std::size_t>> queue(1, std::vector<std::size_t>(order.begin(), order.end()));
    while (!queue.empty()) {
        auto idx = queue.back();
        queue.pop_back();
        if (idx.size() < 2) continue;
        const std::size_t split = idx.size() / 2;
        std::vector<std::size_t> left(idx.begin(), idx.begin() + static_cast<long>(split));
        std::vector<std::size_t> right(idx.begin() + static_cast<long>(split), idx.end());
        const double var_l = cluster_variance(cov, n, left);
        const double var_r = cluster_variance(cov, n, right);
        const double alpha = 1.0 - var_l / (var_l + var_r);
        for (std::size_t i : left) w[i] *= alpha;
        for (std::size_t i : right) w[i] *= (1.0 - alpha);
        queue.push_back(left);
        queue.push_back(right);
    }
    const double total = std::accumulate(w.begin(), w.end(), 0.0);
    for (double& value : w) value /= total;
    return w;
}
}  // namespace evoquant
