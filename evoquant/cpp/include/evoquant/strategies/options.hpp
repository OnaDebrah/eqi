#pragma once

#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

#include "evoquant/statistics/black_scholes.hpp"

namespace evoquant {
// Option-strategy analytics (header-only, deterministic, no external deps).
//
// Conventions
// -----------
//  * Prices are currency per unit of underlying, rates are continuously
//    compounded decimals, and time is measured in years.
//  * A leg is {strike, is_put, quantity}; quantity is positive for a long
//    position and negative for a short.  A strategy's net premium is positive
//    when the holder pays it.
//  * Delta-hedge accounting uses the money-market numeraire: a share position
//    h held over [t_k, t_{k+1}] earns h*(S_{k+1} - S_k*exp(r*dt)), the
//    discounted-gains identity behind the Black-Scholes replication argument.
//    Trading costs are proportional to traded notional and are carried to the
//    horizon at the money-market rate.
//  * Invalid input throws std::invalid_argument: non-finite values, negative
//    spot or time, empty spans, size mismatches, non-increasing strikes or
//    maturities, SVI parameters outside b >= 0, |rho| < 1, sigma > 0, and
//    weights that do not sum to one.
//  * Spans are std::span<const double>; every function that returns a curve
//    returns std::vector<double>.
//  * Inputs are validated before any arithmetic so failures are deterministic
//    and do not depend on the data values encountered.

namespace options_detail {

inline void check_finite(double x, const char* msg) {
    if (!std::isfinite(x)) throw std::invalid_argument(msg);
}

// Finite and strictly increasing; also rejects an empty range.
inline void check_strictly_increasing(const std::span<const double> values,
                                      const char* msg) {
    if (values.empty()) throw std::invalid_argument(msg);
    for (std::size_t i = 0; i < values.size(); ++i)
        if (!std::isfinite(values[i]) || (i > 0 && !(values[i] > values[i - 1])))
            throw std::invalid_argument(msg);
}

inline void check_positive_strikes(const std::span<const double> strikes,
                                   const char* msg) {
    for (double k : strikes)
        if (!std::isfinite(k) || !(k > 0.0)) throw std::invalid_argument(msg);
}

// Black-Scholes delta with a zero dividend yield: call = N(d1) and
// put = N(d1) - 1.  The caller guarantees s > 0, k > 0, vol > 0 and t > 0.
inline double bsm_delta(double s, double k, double vol, double t, double r,
                        bool is_put) {
    const double v = vol * std::sqrt(t);
    const double d1 = (std::log(s / k) + r * t) / v + 0.5 * v;
    const double nd1 = bsm_cdf(d1);
    return is_put ? nd1 - 1.0 : nd1;
}

}  // namespace options_detail

// Terminal intrinsic value per unit underlying:
//   call: max(terminal - strike, 0),  put: max(strike - terminal, 0).
// strike must be finite and positive, terminal finite and non-negative.
inline double vanilla_payoff(double terminal, double strike, bool is_put) {
    if (!std::isfinite(terminal) || !std::isfinite(strike) || terminal < 0.0 ||
        !(strike > 0.0))
        throw std::invalid_argument(
            "vanilla_payoff: terminal must be finite and non-negative, strike positive");
    return is_put ? std::fmax(strike - terminal, 0.0)
                  : std::fmax(terminal - strike, 0.0);
}

// One leg of a terminal-payoff strategy.  Quantity is positive for a long.
struct OptionLeg {
    double strike;
    bool is_put;
    double quantity;
};

// Sum of leg payoffs on a terminal-price grid: sum_i q_i * payoff(S, K_i).
// Zero-quantity legs are skipped, but every quantity, strike and terminal
// price must still be finite (and strikes positive, terminals non-negative).
// Empty terminal or leg spans are rejected.
inline std::vector<double> strategy_payoff(std::span<const double> terminal,
                                           std::span<const OptionLeg> legs) {
    if (terminal.empty() || legs.empty())
        throw std::invalid_argument("strategy_payoff: empty terminal or legs");
    for (double s : terminal)
        if (!std::isfinite(s) || s < 0.0)
            throw std::invalid_argument(
                "strategy_payoff: terminal prices must be finite and non-negative");
    for (const OptionLeg& leg : legs) {
        if (!std::isfinite(leg.strike) || !(leg.strike > 0.0))
            throw std::invalid_argument("strategy_payoff: strikes must be positive");
        if (!std::isfinite(leg.quantity))
            throw std::invalid_argument("strategy_payoff: leg quantities must be finite");
    }
    std::vector<double> payoff(terminal.size(), 0.0);
    for (const OptionLeg& leg : legs) {
        if (leg.quantity == 0.0) continue;
        for (std::size_t i = 0; i < terminal.size(); ++i) {
            const double intrinsic = leg.is_put
                                         ? std::fmax(leg.strike - terminal[i], 0.0)
                                         : std::fmax(terminal[i] - leg.strike, 0.0);
            payoff[i] += leg.quantity * intrinsic;
        }
    }
    return payoff;
}

// Terminal profit and loss: strategy_payoff - net_premium.  net_premium is
// positive when the holder paid it.
inline std::vector<double> strategy_pnl(std::span<const double> terminal,
                                        std::span<const OptionLeg> legs,
                                        double net_premium) {
    if (!std::isfinite(net_premium))
        throw std::invalid_argument("strategy_pnl: net premium must be finite");
    std::vector<double> pnl = strategy_payoff(terminal, legs);
    for (double& p : pnl) p -= net_premium;
    return pnl;
}

// Gatheral's raw SVI total implied variance at log-moneyness k:
//   w(k) = a + b*(rho*(k - m) + sqrt((k - m)^2 + sigma^2)).
// Requires b >= 0, |rho| < 1 and sigma > 0.  No density admissibility check is
// applied here (the fit layer owns a + b*sigma*sqrt(1 - rho^2) >= 0).
inline double svi_total_variance(double k, double a, double b, double rho,
                                 double m, double sigma) {
    if (!std::isfinite(k) || !std::isfinite(a) || !std::isfinite(b) ||
        !std::isfinite(rho) || !std::isfinite(m) || !std::isfinite(sigma) ||
        b < 0.0 || !(std::fabs(rho) < 1.0) || !(sigma > 0.0))
        throw std::invalid_argument("svi_total_variance: invalid input");
    const double d = k - m;
    return a + b * (rho * d + std::hypot(d, sigma));
}

// Implied volatility implied by an SVI slice: sqrt(max(w(k), 0)/T), T > 0.
inline double svi_implied_vol(double k, double maturity, double a, double b,
                              double rho, double m, double sigma) {
    if (!std::isfinite(maturity) || !(maturity > 0.0))
        throw std::invalid_argument("svi_implied_vol: maturity must be positive");
    const double w = svi_total_variance(k, a, b, rho, m, sigma);
    return std::sqrt(std::fmax(w, 0.0) / maturity);
}

// Breeden-Litzenberger risk-neutral density on the interior of a strike grid:
//   q(K_i) = exp(rT) * 2*((C_{i+1} - C_i)/(K_{i+1} - K_i)
//                          - (C_i - C_{i-1})/(K_i - K_{i-1}))
//                    / (K_{i+1} - K_{i-1}),   i = 1 .. n-2.
// Returns n - 2 values.  Strikes must be positive and strictly increasing and
// calls finite; negative densities are returned as computed (no clipping).
inline std::vector<double> butterfly_density(std::span<const double> strikes,
                                             std::span<const double> calls,
                                             double rate, double maturity) {
    if (strikes.size() != calls.size() || strikes.size() < 3)
        throw std::invalid_argument(
            "butterfly_density: matching strike/call spans of at least three points required");
    options_detail::check_strictly_increasing(
        strikes, "butterfly_density: strikes must be positive and strictly increasing");
    options_detail::check_positive_strikes(strikes,
                                           "butterfly_density: strikes must be positive");
    for (double c : calls)
        if (!std::isfinite(c))
            throw std::invalid_argument("butterfly_density: call prices must be finite");
    if (!std::isfinite(rate) || !std::isfinite(maturity) || !(maturity > 0.0))
        throw std::invalid_argument("butterfly_density: invalid rate or maturity");
    const std::size_t n = strikes.size();
    std::vector<double> density;
    density.reserve(n - 2);
    const double discount = std::exp(rate * maturity);
    for (std::size_t i = 1; i + 1 < n; ++i) {
        const double left = (calls[i] - calls[i - 1]) / (strikes[i] - strikes[i - 1]);
        const double right =
            (calls[i + 1] - calls[i]) / (strikes[i + 1] - strikes[i]);
        density.push_back(discount * 2.0 * (right - left) /
                          (strikes[i + 1] - strikes[i - 1]));
    }
    return density;
}

// Count of negative implied densities, using a scale-relative tolerance:
// a value counts when q < -tolerance * max(max|q|, 1e-30).
inline int butterfly_violation_count(std::span<const double> strikes,
                                     std::span<const double> calls, double rate,
                                     double maturity, double tolerance = 1e-10) {
    if (!std::isfinite(tolerance) || tolerance < 0.0)
        throw std::invalid_argument("butterfly_violation_count: invalid tolerance");
    const std::vector<double> density =
        butterfly_density(strikes, calls, rate, maturity);
    if (density.empty()) return 0;
    double scale = 0.0;
    for (double q : density) scale = std::fmax(scale, std::fabs(q));
    scale = std::fmax(scale, 1e-30);  // guard a zero or denormal scale
    int count = 0;
    for (double q : density)
        if (q < -tolerance * scale) ++count;
    return count;
}

// Count of calendar-spread violations on a maturities x strikes price matrix:
// prices[i][j] must be nondecreasing in i at each fixed strike j (nonnegative
// rates, no dividends), so a violation is prices[i+1][j] - prices[i][j] <
// -tolerance.  Maturities must be finite, positive and strictly increasing.
inline int calendar_violation_count(
    std::span<const double> maturities, std::span<const double> strikes,
    const std::vector<std::vector<double>>& prices, double tolerance = 1e-10) {
    if (maturities.empty() || strikes.empty())
        throw std::invalid_argument("calendar_violation_count: empty maturities or strikes");
    if (!std::isfinite(tolerance) || tolerance < 0.0)
        throw std::invalid_argument("calendar_violation_count: invalid tolerance");
    options_detail::check_strictly_increasing(
        maturities,
        "calendar_violation_count: maturities must be positive and strictly increasing");
    options_detail::check_positive_strikes(
        strikes, "calendar_violation_count: strikes must be positive");
    if (prices.size() != maturities.size())
        throw std::invalid_argument("calendar_violation_count: price rows must match maturities");
    for (const std::vector<double>& row : prices) {
        if (row.size() != strikes.size())
            throw std::invalid_argument(
                "calendar_violation_count: every price row must match strikes");
        for (double p : row)
            if (!std::isfinite(p))
                throw std::invalid_argument(
                    "calendar_violation_count: prices must be finite");
    }
    int count = 0;
    for (std::size_t i = 0; i + 1 < maturities.size(); ++i)
        for (std::size_t j = 0; j < strikes.size(); ++j)
            if (prices[i + 1][j] - prices[i][j] < -tolerance) ++count;
    return count;
}

// Model-free variance-swap fair strike from a call/put strip:
//   K_var = (2*exp(rT)/T) * [ int_{K<=F} P(K)/K^2 dK
//                             + int_{K>=F} C(K)/K^2 dK ],
// with the trapezoidal rule on the supplied strikes.  Puts are used at and
// below the forward and calls at and above it; the strip must strictly
// bracket the forward.  A finite strip truncates the wings, so this is an
// approximation to the continuous replication integral.
inline double variance_swap_fair_strike(std::span<const double> strikes,
                                        std::span<const double> calls,
                                        std::span<const double> puts,
                                        double forward, double rate,
                                        double maturity) {
    const std::size_t n = strikes.size();
    if (calls.size() != n || puts.size() != n || n < 3)
        throw std::invalid_argument(
            "variance_swap_fair_strike: matching strikes/calls/puts of at least three points required");
    options_detail::check_strictly_increasing(
        strikes, "variance_swap_fair_strike: strikes must be positive and strictly increasing");
    options_detail::check_positive_strikes(
        strikes, "variance_swap_fair_strike: strikes must be positive");
    for (double p : calls)
        if (!std::isfinite(p) || p < 0.0)
            throw std::invalid_argument("variance_swap_fair_strike: call prices must be finite and non-negative");
    for (double p : puts)
        if (!std::isfinite(p) || p < 0.0)
            throw std::invalid_argument("variance_swap_fair_strike: put prices must be finite and non-negative");
    if (!std::isfinite(forward) || !std::isfinite(rate) ||
        !std::isfinite(maturity) || !(maturity > 0.0))
        throw std::invalid_argument("variance_swap_fair_strike: invalid forward, rate or maturity");
    if (!(strikes.front() < forward && forward < strikes.back()))
        throw std::invalid_argument(
            "variance_swap_fair_strike: strikes must strictly bracket the forward");
    double integral = 0.0;
    std::size_t i = 0;
    // Put segment: every interval with both endpoints at or below the forward.
    while (i + 1 < n && strikes[i + 1] <= forward) {
        const double w0 = 1.0 / (strikes[i] * strikes[i]);
        const double w1 = 1.0 / (strikes[i + 1] * strikes[i + 1]);
        integral += 0.5 * (puts[i] * w0 + puts[i + 1] * w1) *
                    (strikes[i + 1] - strikes[i]);
        ++i;
    }
    // Call segment: from the first strike at or above the forward.
    std::size_t j = i;
    if (strikes[j] < forward) ++j;
    for (; j + 1 < n; ++j) {
        const double w0 = 1.0 / (strikes[j] * strikes[j]);
        const double w1 = 1.0 / (strikes[j + 1] * strikes[j + 1]);
        integral += 0.5 * (calls[j] * w0 + calls[j + 1] * w1) *
                    (strikes[j + 1] - strikes[j]);
    }
    return 2.0 * std::exp(rate * maturity) / maturity * integral;
}

// Annualized realised variance from a log-return sample:
//   sum_i r_i^2 / (n*dt).  No mean adjustment; n >= 2 and dt > 0.
inline double realized_variance(std::span<const double> log_returns, double dt) {
    if (log_returns.size() < 2)
        throw std::invalid_argument("realized_variance: at least two log returns required");
    if (!std::isfinite(dt) || !(dt > 0.0))
        throw std::invalid_argument("realized_variance: dt must be positive");
    double sum = 0.0;
    for (double r : log_returns) {
        if (!std::isfinite(r))
            throw std::invalid_argument("realized_variance: log returns must be finite");
        sum += r * r;
    }
    return sum / (static_cast<double>(log_returns.size()) * dt);
}

// Implied correlation from an index variance and its constituents:
//   rho = (sigma_I^2 - sum_i w_i^2 sigma_i^2)
//         / (sum_{i!=j} w_i w_j sigma_i sigma_j).
// Weights must be non-negative and sum to one within 1e-8; constituent vols
// must be positive and the cross-variance nonzero.  The result is NOT clipped
// to [-1, 1], so inconsistent inputs surface as out-of-range correlations.
inline double implied_correlation(double index_vol,
                                  std::span<const double> weights,
                                  std::span<const double> single_vols) {
    if (weights.size() != single_vols.size() || weights.empty())
        throw std::invalid_argument(
            "implied_correlation: matching non-empty weights and volatilities required");
    if (!std::isfinite(index_vol) || !(index_vol > 0.0))
        throw std::invalid_argument("implied_correlation: index volatility must be positive");
    double total_weight = 0.0, own_variance = 0.0, weighted_vol = 0.0;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const double w = weights[i], s = single_vols[i];
        if (!std::isfinite(w) || w < 0.0)
            throw std::invalid_argument("implied_correlation: weights must be finite and non-negative");
        if (!std::isfinite(s) || !(s > 0.0))
            throw std::invalid_argument("implied_correlation: constituent volatilities must be positive");
        total_weight += w;
        own_variance += w * w * s * s;
        weighted_vol += w * s;
    }
    if (std::fabs(total_weight - 1.0) > 1e-8)
        throw std::invalid_argument("implied_correlation: weights must sum to one");
    const double cross_variance = weighted_vol * weighted_vol - own_variance;
    if (!(cross_variance > 0.0))
        throw std::invalid_argument("implied_correlation: degenerate cross-variance");
    return (index_vol * index_vol - own_variance) / cross_variance;
}

// Terminal P&L of a delta-hedged European option, per unit quantity.
//
// path has n+1 observations and times has n+1 strictly increasing dates
// starting at 0; the option expires at T = times[n].  The premium is the
// undiscounted Black-Scholes value at t = 0, quantity times
// bsm_price(path[0], strike, implied_vol, T, rate, 0, is_put).  Hedge shares
// are h_k = -quantity*delta_k, with delta evaluated at (path[k], strike,
// hedge_vol, T - times[k], rate, 0).  The hedge is opened at date 0,
// rebalanced at each interior date and liquidated at date n.
//
// Trades at dates 0..n are h_0, h_k - h_{k-1} and -h_{n-1}; their cost is
//   cost_rate * sum_k |trade_k| * path[k] * exp(rate*(T - times[k])),
// the hedge gains carried to the horizon are
//   sum_{k=0..n-1} h_k*(path[k+1] - path[k]*exp(rate*(times[k+1] - times[k])))
//                   * exp(rate*(T - times[k+1])),
// and the result is
//   quantity*payoff(path[n]) - premium*exp(rate*T) + gains - cost.
// Requires positive spot path, positive implied and hedge volatility,
// nonzero quantity, non-negative cost_rate, and T > 0.
inline double delta_hedge_pnl(std::span<const double> path,
                              std::span<const double> times, double strike,
                              bool is_put, double implied_vol, double quantity,
                              double rate, double hedge_vol, double cost_rate) {
    const std::size_t observations = path.size();
    if (observations < 2 || times.size() != observations)
        throw std::invalid_argument(
            "delta_hedge_pnl: path and times must have the same length of at least two");
    if (!std::isfinite(strike) || !(strike > 0.0))
        throw std::invalid_argument("delta_hedge_pnl: strike must be positive");
    if (!std::isfinite(implied_vol) || !(implied_vol > 0.0))
        throw std::invalid_argument("delta_hedge_pnl: implied volatility must be positive");
    if (!std::isfinite(quantity) || quantity == 0.0)
        throw std::invalid_argument("delta_hedge_pnl: quantity must be finite and nonzero");
    if (!std::isfinite(rate))
        throw std::invalid_argument("delta_hedge_pnl: rate must be finite");
    if (!std::isfinite(hedge_vol) || !(hedge_vol > 0.0))
        throw std::invalid_argument("delta_hedge_pnl: hedge volatility must be positive");
    if (!std::isfinite(cost_rate) || cost_rate < 0.0)
        throw std::invalid_argument("delta_hedge_pnl: cost rate must be finite and non-negative");
    if (times[0] != 0.0)
        throw std::invalid_argument("delta_hedge_pnl: times must start at zero");
    for (std::size_t i = 0; i < observations; ++i) {
        if (!std::isfinite(path[i]) || !(path[i] > 0.0))
            throw std::invalid_argument("delta_hedge_pnl: path prices must be positive");
        if (!std::isfinite(times[i]) || (i > 0 && !(times[i] > times[i - 1])))
            throw std::invalid_argument(
                "delta_hedge_pnl: times must be strictly increasing");
    }
    const std::size_t n = observations - 1;
    const double horizon = times[n];
    const double premium =
        quantity * bsm_price(path[0], strike, implied_vol, horizon, rate, 0.0, is_put);
    std::vector<double> hedge(n);
    for (std::size_t k = 0; k < n; ++k)
        hedge[k] = -quantity * options_detail::bsm_delta(
                                  path[k], strike, hedge_vol, horizon - times[k], rate,
                                  is_put);
    double cost = 0.0;
    for (std::size_t k = 0; k <= n; ++k) {
        const double trade = k == 0 ? hedge[0]
                                    : (k == n ? -hedge[n - 1] : hedge[k] - hedge[k - 1]);
        cost += std::fabs(trade) * path[k] * std::exp(rate * (horizon - times[k]));
    }
    cost *= cost_rate;
    double gains = 0.0;
    for (std::size_t k = 0; k < n; ++k) {
        const double growth = std::exp(rate * (times[k + 1] - times[k]));
        gains += hedge[k] * (path[k + 1] - path[k] * growth) *
                 std::exp(rate * (horizon - times[k + 1]));
    }
    return quantity * vanilla_payoff(path[n], strike, is_put) -
           premium * std::exp(rate * horizon) + gains - cost;
}

}  // namespace evoquant
