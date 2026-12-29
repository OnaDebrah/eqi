#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace evoquant {
// Robust portfolio choice on the probability simplex (header-only).
// Minimises the negative of the robust objective with projected gradient.

inline std::vector<double> project_simplex(std::span<const double> v) {
    if (v.empty()) throw std::invalid_argument("project_simplex: empty vector");
    std::vector<double> u(v.begin(), v.end());
    std::sort(u.begin(), u.end(), std::greater<double>());
    std::vector<double> css(u.size());
    std::partial_sum(u.begin(), u.end(), css.begin());
    std::size_t rho = 0;
    for (std::size_t i = 0; i < u.size(); ++i) {
        const double lhs = u[i] * static_cast<double>(i + 1);
        const double rhs = css[i] - 1.0;
        if (lhs > rhs) rho = i;
    }
    const double theta = (css[rho] - 1.0) / static_cast<double>(rho + 1);
    std::vector<double> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = std::max(v[i] - theta, 0.0);
    return out;
}

inline std::vector<double> solve_linear(std::vector<std::vector<double>> a,
                                        std::vector<double> b) {
    const std::size_t n = b.size();
    for (std::size_t col = 0; col < n; ++col) {
        std::size_t pivot = col;
        for (std::size_t row = col + 1; row < n; ++row)
            if (std::fabs(a[row][col]) > std::fabs(a[pivot][col])) pivot = row;
        if (std::fabs(a[pivot][col]) < 1e-14)
            throw std::invalid_argument("solve_linear: singular matrix");
        std::swap(a[col], a[pivot]);
        std::swap(b[col], b[pivot]);
        const double diag = a[col][col];
        for (std::size_t j = col; j < n; ++j) a[col][j] /= diag;
        b[col] /= diag;
        for (std::size_t row = 0; row < n; ++row) {
            if (row == col) continue;
            const double factor = a[row][col];
            for (std::size_t j = col; j < n; ++j) a[row][j] -= factor * a[col][j];
            b[row] -= factor * b[col];
        }
    }
    return b;
}

inline std::vector<double> nominal_weights(std::span<const double> mu,
                                           std::span<const double> cov,
                                           double lam = 2.0) {
    const std::size_t n = mu.size();
    if (cov.size() != n * n || !(lam > 0))
        throw std::invalid_argument("nominal_weights: shape and lam > 0");
    std::vector<std::vector<double>> a(n, std::vector<double>(n));
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) a[i][j] = cov[i * n + j];
    std::vector<double> b(n);
    for (std::size_t i = 0; i < n; ++i) b[i] = mu[i] / lam;
    std::vector<double> raw = solve_linear(a, b);
    return project_simplex(raw);
}

inline double worst_case_return(std::span<const double> w,
                                std::span<const double> mu, double kappa) {
    if (w.size() != mu.size() || kappa < 0)
        throw std::invalid_argument("worst_case_return: shapes and kappa >= 0");
    double value = 0.0, norm = 0.0;
    for (std::size_t i = 0; i < w.size(); ++i) {
        value += w[i] * mu[i];
        norm += w[i] * w[i];
    }
    return value - kappa * std::sqrt(norm);
}
}  // namespace evoquant
