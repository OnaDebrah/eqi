#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace evoquant {
namespace execution {

// Almgren--Chriss liquidation model with linear temporary and permanent impact.
// Header-only; the moments and the optimal schedule use the same conventions as
// the Python reference, and the fixtures in tests/test_schedule.cpp are taken
// from that reference.

inline std::vector<double> solve_tridiagonal(const std::vector<double>& lower,
                                             const std::vector<double>& diag,
                                             const std::vector<double>& upper,
                                             const std::vector<double>& rhs) {
    const std::size_t n = diag.size();
    if (lower.size() != n || upper.size() != n || rhs.size() != n)
        throw std::invalid_argument("tridiagonal arrays must align");
    if (n == 0) throw std::invalid_argument("empty system");
    std::vector<double> cp(n), dp(n), x(n);
    if (diag[0] == 0.0) throw std::invalid_argument("zero diagonal");
    cp[0] = upper[0] / diag[0];
    dp[0] = rhs[0] / diag[0];
    for (std::size_t i = 1; i < n; ++i) {
        const double m = diag[i] - lower[i] * cp[i - 1];
        if (m == 0.0) throw std::invalid_argument("singular tridiagonal system");
        cp[i] = upper[i] / m;
        dp[i] = (rhs[i] - lower[i] * dp[i - 1]) / m;
    }
    x[n - 1] = dp[n - 1];
    for (std::size_t i = n - 1; i-- > 0;) x[i] = dp[i] - cp[i] * x[i + 1];
    return x;
}

class AlmgrenChriss {
public:
    AlmgrenChriss(double quantity, double horizon, int intervals,
                  double volatility, double temporary, double permanent = 0.0,
                  double risk_aversion = 0.0, double fixed_cost = 0.0)
        : quantity_(quantity), horizon_(horizon), intervals_(intervals),
          volatility_(volatility), temporary_(temporary), permanent_(permanent),
          risk_aversion_(risk_aversion), fixed_cost_(fixed_cost) {
        if (quantity <= 0.0) throw std::invalid_argument("quantity must be positive");
        if (horizon <= 0.0) throw std::invalid_argument("horizon must be positive");
        if (intervals < 1) throw std::invalid_argument("intervals must be >= 1");
        if (volatility < 0.0) throw std::invalid_argument("volatility >= 0");
        if (temporary <= 0.0) throw std::invalid_argument("temporary impact > 0");
        if (permanent < 0.0) throw std::invalid_argument("permanent impact >= 0");
        if (risk_aversion < 0.0) throw std::invalid_argument("risk aversion >= 0");
        if (fixed_cost < 0.0) throw std::invalid_argument("fixed cost >= 0");
        if (eta_effective() <= 0.0)
            throw std::invalid_argument("eta - gamma*tau/2 must be positive");
    }

    double quantity() const { return quantity_; }
    double horizon() const { return horizon_; }
    int intervals() const { return intervals_; }
    double tau() const { return horizon_ / static_cast<double>(intervals_); }
    double eta_effective() const { return temporary_ - 0.5 * permanent_ * tau(); }

    std::vector<double> twap() const {
        std::vector<double> x(intervals_ + 1);
        for (int k = 0; k <= intervals_; ++k)
            x[k] = quantity_ * (1.0 - static_cast<double>(k) / intervals_);
        return x;
    }

    // x_k = X sinh(kappa (N-k)) / sinh(kappa N),
    // cosh(kappa) = 1 + lambda sigma^2 tau^2 / (2 eta_eff).
    std::vector<double> optimal_analytic() const {
        const int n = intervals_;
        std::vector<double> x(n + 1);
        if (risk_aversion_ == 0.0 || volatility_ == 0.0) return twap();
        const double c = 1.0 + risk_aversion_ * volatility_ * volatility_ *
                                   tau() * tau() / (2.0 * eta_effective());
        if (c <= 1.0) return twap();
        const double kappa = std::acosh(c);
        if (kappa * n > 350.0) {          // immediate liquidation
            x[0] = quantity_;
            return x;
        }
        const double denom = std::sinh(kappa * n);
        for (int k = 0; k <= n; ++k)
            x[k] = quantity_ * std::sinh(kappa * (n - k)) / denom;
        return x;
    }

    // First-order conditions of E + lam Var, solved as a tridiagonal system.
    std::vector<double> optimal(double alpha = 0.0) const {
        if (alpha < 0.0) throw std::invalid_argument("alpha must be non-negative");
        const int n = intervals_;
        std::vector<double> x(n + 1);
        if (n == 1) { x[0] = quantity_; return x; }
        const double a = eta_effective() / tau();
        std::vector<double> lower(n - 1), diag(n - 1), upper(n - 1),
            rhs(n - 1, -0.5 * alpha * tau());
        for (int k = 1; k < n; ++k) {
            const int i = k - 1;
            diag[i] = 2.0 * a + risk_aversion_ * volatility_ * volatility_ * tau();
            lower[i] = -a;
            upper[i] = -a;
            if (k == 1) rhs[i] += a * quantity_;
        }
        lower[0] = 0.0;
        upper[n - 2] = 0.0;
        const auto inner = solve_tridiagonal(lower, diag, upper, rhs);
        x[0] = quantity_;
        for (int k = 1; k < n; ++k) x[k] = inner[k - 1];
        return x;
    }

    std::vector<double> trades(const std::vector<double>& x) const {
        if (static_cast<int>(x.size()) != intervals_ + 1)
            throw std::invalid_argument("inventory path must have N+1 points");
        std::vector<double> n(intervals_);
        for (int k = 0; k < intervals_; ++k) n[k] = x[k] - x[k + 1];
        return n;
    }

    double expected_cost(const std::vector<double>& x) const {
        const auto n = trades(x);
        double sum = 0.0;
        for (double v : n) sum += v * v;
        return 0.5 * permanent_ * quantity_ * quantity_
               + eta_effective() / tau() * sum + fixed_cost_ * quantity_;
    }

    double variance(const std::vector<double>& x) const {
        if (static_cast<int>(x.size()) != intervals_ + 1)
            throw std::invalid_argument("inventory path must have N+1 points");
        double sum = 0.0;
        for (int k = 1; k < intervals_; ++k) sum += x[k] * x[k];
        return volatility_ * volatility_ * tau() * sum;
    }

    double objective(const std::vector<double>& x) const {
        return expected_cost(x) + risk_aversion_ * variance(x);
    }

    // Continuous risk-aversion rate, arccosh(cosh(kappa))/tau, per sqrt(day).
    double kappa() const {
        if (risk_aversion_ == 0.0 || volatility_ == 0.0) return 0.0;
        const double c = 1.0 + risk_aversion_ * volatility_ * volatility_ *
                                   tau() * tau() / (2.0 * eta_effective());
        return std::acosh(std::max(c, 1.0)) / tau();
    }

private:
    double quantity_, horizon_, volatility_, temporary_, permanent_,
        risk_aversion_, fixed_cost_;
    int intervals_;
};

}  // namespace execution
}  // namespace evoquant
