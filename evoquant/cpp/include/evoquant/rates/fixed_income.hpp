#pragma once

#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace evoquant {
// Fixed-income analytics (header-only, deterministic, no external deps).
//
// Conventions
// -----------
//  * Time is measured in years as a double.
//  * Rates are continuously compounded annual rates unless a function name
//    says "par" or "yield"; bond_price_from_yield/bond_risk take a
//    `frequency`-times-per-year compounded yield to maturity.
//  * Prices are per unit face value and coupons are per unit face.
//  * Invalid input (negative time or volatility, non-positive face, empty
//    vectors, size mismatches, non-increasing or non-positive maturities,
//    non-positive dispersion parameters) throws std::invalid_argument.
//  * Curve inputs are std::span<const double>; curves produced by this
//    header are returned as std::vector<double>.
//  * tau -> 0 limits are guarded explicitly, and std::expm1/std::log1p are
//    used wherever they avoid cancellation.

namespace detail {

inline void check_finite(double x, const char* msg) {
    if (!std::isfinite(x)) throw std::invalid_argument(msg);
}

// Strictly increasing, strictly positive (times[0] > 0) finite times.
inline void check_times(const std::span<const double> times, const char* msg) {
    if (times.empty()) throw std::invalid_argument(msg);
    double prev = 0.0;
    for (double t : times) {
        if (!std::isfinite(t) || t <= prev) throw std::invalid_argument(msg);
        prev = t;
    }
}

// Cashflows are per unit face and may be zero but never negative.
inline void check_cashflows(const std::span<const double> cashflows, const char* msg) {
    for (double c : cashflows)
        if (!std::isfinite(c) || c < 0.0) throw std::invalid_argument(msg);
}

// (1 - e^{-x}) / x, the Nelson-Siegel loading, accurate for x -> 0.
inline double ns_loading(double x) {
    if (x < 1e-6)  // 1 - x/2 + x^2/6 - x^3/24 + x^4/120
        return 1.0 - x * (0.5 - x * (1.0 / 6.0 - x * (1.0 / 24.0 - x * (1.0 / 120.0))));
    return -std::expm1(-x) / x;
}

}  // namespace detail

// Discount factor of a zero-coupon bond: exp(-zero_rate * maturity).
inline double zero_coupon_price(double zero_rate, double maturity) {
    if (!std::isfinite(zero_rate) || !std::isfinite(maturity) || maturity < 0.0)
        throw std::invalid_argument("zero_coupon_price: invalid input");
    return std::exp(-zero_rate * maturity);
}

// Present value of cashflows against a zero curve:
//   sum_i cashflows[i] * exp(-zero_rates[i] * times[i]).
// times must be positive and strictly increasing, and all three spans equal
// length.  Cashflows are per unit face and may not be negative.
inline double bond_price(const std::span<const double> times,
                         const std::span<const double> cashflows,
                         const std::span<const double> zero_rates) {
    if (times.size() != cashflows.size() || times.size() != zero_rates.size())
        throw std::invalid_argument("bond_price: size mismatch");
    detail::check_times(times, "bond_price: times must be positive and strictly increasing");
    detail::check_cashflows(cashflows, "bond_price: cashflows must be non-negative and finite");
    double price = 0.0;
    for (std::size_t i = 0; i < times.size(); ++i) {
        detail::check_finite(zero_rates[i], "bond_price: non-finite zero rate");
        price += cashflows[i] * std::exp(-zero_rates[i] * times[i]);
    }
    return price;
}

// Price from a single yield to maturity compounded `frequency` times per year:
//   sum_i cashflows[i] * (1 + ytm/frequency)^(-frequency * times[i]).
// frequency < 1 and ytm <= -frequency are rejected.
inline double bond_price_from_yield(const std::span<const double> times,
                                    const std::span<const double> cashflows,
                                    double ytm, int frequency) {
    if (times.size() != cashflows.size())
        throw std::invalid_argument("bond_price_from_yield: size mismatch");
    detail::check_times(times, "bond_price_from_yield: times must be positive and strictly increasing");
    detail::check_cashflows(cashflows, "bond_price_from_yield: cashflows must be non-negative and finite");
    if (frequency < 1)
        throw std::invalid_argument("bond_price_from_yield: frequency must be positive");
    const double f = static_cast<double>(frequency);
    if (!std::isfinite(ytm) || !(ytm > -f))
        throw std::invalid_argument("bond_price_from_yield: ytm must be finite and exceed -frequency");
    const double log_df = -f * std::log1p(ytm / f);  // ln of the annual discount factor
    double price = 0.0;
    for (std::size_t i = 0; i < times.size(); ++i)
        price += cashflows[i] * std::exp(log_df * times[i]);
    return price;
}

// Price and interest-rate risk measures at a yield to maturity compounded
// `frequency` times per year (same discounting as bond_price_from_yield):
//   Macaulay   = sum_i t_i * PV_i / price
//   modified   = Macaulay / (1 + ytm/frequency)
//   convexity  = sum_i t_i * (t_i + 1/frequency) * PV_i / price
//                / (1 + ytm/frequency)^2
//   dv01       = price * modified * 1e-4   (per 1bp, per unit face)
struct BondRisk {
    double price;
    double macaulay;
    double modified;
    double convexity;
    double dv01;
};

inline BondRisk bond_risk(const std::span<const double> times,
                          const std::span<const double> cashflows,
                          double ytm, int frequency) {
    if (times.size() != cashflows.size())
        throw std::invalid_argument("bond_risk: size mismatch");
    detail::check_times(times, "bond_risk: times must be positive and strictly increasing");
    detail::check_cashflows(cashflows, "bond_risk: cashflows must be non-negative and finite");
    if (frequency < 1)
        throw std::invalid_argument("bond_risk: frequency must be positive");
    const double f = static_cast<double>(frequency);
    if (!std::isfinite(ytm) || !(ytm > -f))
        throw std::invalid_argument("bond_risk: ytm must be finite and exceed -frequency");
    const double log_df = -f * std::log1p(ytm / f);
    double price = 0.0, weighted_time = 0.0, weighted_time_sq = 0.0;
    for (std::size_t i = 0; i < times.size(); ++i) {
        const double pv = cashflows[i] * std::exp(log_df * times[i]);
        price += pv;
        weighted_time += times[i] * pv;
        weighted_time_sq += times[i] * (times[i] + 1.0 / f) * pv;
    }
    if (!(price > 0.0)) throw std::invalid_argument("bond_risk: non-positive price");
    const double growth = 1.0 + ytm / f;
    BondRisk out;
    out.price = price;
    out.macaulay = weighted_time / price;
    out.modified = out.macaulay / growth;
    out.convexity = weighted_time_sq / (price * growth * growth);
    out.dv01 = price * out.modified * 1e-4;
    return out;
}

// Par yield for a unit-face bond whose coupon dates are exactly `times`:
//   c = (1 - P_N) / sum_i P_i,   P_i = exp(-zero_rates[i] * times[i]).
// The return value is the PER-PERIOD coupon rate c (each date pays c per
// unit face); it is not annualized.  The `frequency` argument only validates
// the coupon convention and is not used to rebuild the dates, because the
// given times are authoritative.  times must be positive, strictly
// increasing and all spans equal length.
inline double par_yield(const std::span<const double> times,
                        const std::span<const double> zero_rates, int frequency) {
    if (times.size() != zero_rates.size())
        throw std::invalid_argument("par_yield: size mismatch");
    detail::check_times(times, "par_yield: times must be positive and strictly increasing");
    if (frequency < 1)
        throw std::invalid_argument("par_yield: frequency must be positive");
    double sum = 0.0, last = 0.0;
    for (std::size_t i = 0; i < times.size(); ++i) {
        detail::check_finite(zero_rates[i], "par_yield: non-finite zero rate");
        last = std::exp(-zero_rates[i] * times[i]);
        sum += last;
    }
    return (1.0 - last) / sum;
}

// Nelson-Siegel zero rate:
//   y(tau) = b0 + b1*L(tau/lambda) + b2*(L(tau/lambda) - e^{-tau/lambda}),
//   L(x) = (1 - e^{-x})/x,
// with the tau -> 0 limit b0 + b1 and tau >= 0, lambda > 0.
inline double nelson_siegel(double maturity, double beta0, double beta1,
                            double beta2, double lambda) {
    if (!std::isfinite(maturity) || !std::isfinite(beta0) || !std::isfinite(beta1) ||
        !std::isfinite(beta2) || !std::isfinite(lambda) || maturity < 0.0 || !(lambda > 0.0))
        throw std::invalid_argument("nelson_siegel: invalid input");
    if (maturity == 0.0) return beta0 + beta1;
    const double x = maturity / lambda;
    const double loading = detail::ns_loading(x);
    return beta0 + beta1 * loading + beta2 * (loading - std::exp(-x));
}

// Svensson zero rate: Nelson-Siegel plus a second hump term
//   b3*(L(tau/lambda2) - e^{-tau/lambda2}).
inline double svensson(double maturity, double beta0, double beta1, double beta2,
                       double beta3, double lambda1, double lambda2) {
    if (!std::isfinite(maturity) || !std::isfinite(beta0) || !std::isfinite(beta1) ||
        !std::isfinite(beta2) || !std::isfinite(beta3) || !std::isfinite(lambda1) ||
        !std::isfinite(lambda2) || maturity < 0.0 || !(lambda1 > 0.0) || !(lambda2 > 0.0))
        throw std::invalid_argument("svensson: invalid input");
    if (maturity == 0.0) return beta0 + beta1;
    const double x1 = maturity / lambda1;
    const double x2 = maturity / lambda2;
    const double l1 = detail::ns_loading(x1);
    const double l2 = detail::ns_loading(x2);
    return beta0 + beta1 * l1 + beta2 * (l1 - std::exp(-x1)) +
           beta3 * (l2 - std::exp(-x2));
}

// Vasicek zero-coupon price for short rate dr = kappa*(theta - r)dt + sigma dW:
//   B = (1 - e^{-kappa*tau})/kappa,
//   ln A = (theta - sigma^2/(2*kappa^2))*(B - tau) - sigma^2*B^2/(4*kappa),
//   P = A * exp(-B*r0).
// kappa > 0, sigma >= 0, tau >= 0; r0 may be negative.
inline double vasicek_zero_price(double r0, double kappa, double theta,
                                 double sigma, double maturity) {
    if (!std::isfinite(r0) || !std::isfinite(kappa) || !std::isfinite(theta) ||
        !std::isfinite(sigma) || !std::isfinite(maturity) || !(kappa > 0.0) ||
        sigma < 0.0 || maturity < 0.0)
        throw std::invalid_argument("vasicek_zero_price: invalid input");
    const double B = -std::expm1(-kappa * maturity) / kappa;
    const double s2 = sigma * sigma;
    const double ln_a = (theta - s2 / (2.0 * kappa * kappa)) * (B - maturity) -
                        s2 * B * B / (4.0 * kappa);
    return std::exp(ln_a - B * r0);
}

// CIR zero-coupon price for dr = kappa*(theta - r)dt + sigma*sqrt(r)dW:
//   gamma = sqrt(kappa^2 + 2*sigma^2),
//   B = 2*(e^{gamma*tau} - 1)/((gamma + kappa)*(e^{gamma*tau} - 1) + 2*gamma),
//   A = [2*gamma*e^{(kappa+gamma)*tau/2} /
//        ((gamma + kappa)*(e^{gamma*tau} - 1) + 2*gamma)]^{2*kappa*theta/sigma^2},
//   P = A*exp(-B*r0).
// The implementation is the same expression in a cancellation-free
// rearrangement (terms scaled by e^{-gamma*tau}), so small sigma keeps full
// relative accuracy.  sigma == 0 is the deterministic limit
// exp(-(theta*tau + (r0 - theta)*(1 - e^{-kappa*tau})/kappa)), implemented
// exactly.  kappa > 0, theta >= 0, r0 >= 0, sigma >= 0, tau >= 0.
inline double cir_zero_price(double r0, double kappa, double theta,
                             double sigma, double maturity) {
    if (!std::isfinite(r0) || !std::isfinite(kappa) || !std::isfinite(theta) ||
        !std::isfinite(sigma) || !std::isfinite(maturity) || !(kappa > 0.0) ||
        theta < 0.0 || sigma < 0.0 || r0 < 0.0 || maturity < 0.0)
        throw std::invalid_argument("cir_zero_price: invalid input");
    const double kappa2 = kappa * kappa;
    const double b_det = -std::expm1(-kappa * maturity) / kappa;
    if (sigma == 0.0 || sigma * sigma == 0.0)
        return std::exp(-(theta * maturity + (r0 - theta) * b_det));
    const double s2 = sigma * sigma;
    // s = gamma/kappa = sqrt(1 + 2*sigma^2/kappa^2); h = s - 1 (no cancel).
    const double s = std::sqrt(1.0 + 2.0 * s2 / kappa2);
    const double h = (2.0 * s2 / kappa2) / (s + 1.0);
    const double x = kappa * maturity;
    const double em = std::exp(-s * x);
    const double B = 2.0 * (-std::expm1(-s * x)) / (kappa * ((s + 1.0) + h * em));
    const double w = 0.5 * h * (1.0 + em);
    const double ell = std::log1p(h) - std::log1p(w) - 0.5 * x * h;
    const double ln_a = (2.0 * kappa * theta / s2) * ell;
    return std::exp(ln_a - B * r0);
}

// Feller condition for the CIR process: 2*kappa*theta >= sigma^2.
inline bool cir_feller_condition(double kappa, double theta, double sigma) {
    if (!std::isfinite(kappa) || !std::isfinite(theta) || !std::isfinite(sigma) ||
        !(kappa > 0.0) || theta < 0.0 || sigma < 0.0)
        throw std::invalid_argument("cir_feller_condition: invalid input");
    return 2.0 * kappa * theta >= sigma * sigma;
}

// Hull-White (extended Vasicek) zero-coupon price between t and T given the
// initial discount curve:
//   B = (1 - e^{-a*(T-t)})/a,
//   ln A = ln(p0_T/p0_t) + B*f0_t - (sigma^2/(4a))*(1 - e^{-2at})*B^2,
//   P = A*exp(-B*r0).
// a > 0, 0 <= t < T, p0_t > 0, p0_T > 0.  Identity: at t = 0 with
// p0_t = 1 and f0_t = r0, the price collapses to p0_T.
inline double hull_white_zero_price(double r0, double a, double sigma,
                                    double t, double T, double p0_t,
                                    double p0_T, double f0_t) {
    if (!std::isfinite(r0) || !std::isfinite(a) || !std::isfinite(sigma) ||
        !std::isfinite(t) || !std::isfinite(T) || !std::isfinite(p0_t) ||
        !std::isfinite(p0_T) || !std::isfinite(f0_t) || !(a > 0.0) || sigma < 0.0 ||
        t < 0.0 || !(T > t) || !(p0_t > 0.0) || !(p0_T > 0.0))
        throw std::invalid_argument("hull_white_zero_price: invalid input");
    const double B = -std::expm1(-a * (T - t)) / a;
    const double ln_a = std::log(p0_T / p0_t) + B * f0_t -
                        (sigma * sigma / (4.0 * a)) * (-std::expm1(-2.0 * a * t)) * B * B;
    return std::exp(ln_a - B * r0);
}

// HJM drift for a constant volatility: sigma * integral_t^T sigma ds =
// sigma^2 * (T - t), with sigma >= 0 and T >= t >= 0.
inline double hjm_drift(double t, double T, double sigma) {
    if (!std::isfinite(t) || !std::isfinite(T) || !std::isfinite(sigma) ||
        t < 0.0 || !(T >= t) || sigma < 0.0)
        throw std::invalid_argument("hjm_drift: invalid input");
    return sigma * sigma * (T - t);
}

// Standard normal CDF via erfc: 0.5 * erfc(-x/sqrt(2)).
inline double norm_cdf(double x) {
    return 0.5 * std::erfc(-x / std::sqrt(2.0));
}

// Merton (1974) structural credit model: equity is a call on the firm's
// assets with strike equal to the debt face value,
//   d1 = (ln(V/D) + (r + sigma^2/2)*T)/(sigma*sqrt(T)), d2 = d1 - sigma*sqrt(T),
//   equity = V*N(d1) - D*e^{-rT}*N(d2), risky_debt = V - equity,
//   risk_neutral_pd = N(-d2),
//   spread = -(1/T)*ln(risky_debt/(D*e^{-rT})).
// Rejects V <= 0, D <= 0, sigma <= 0, T <= 0.
struct MertonResult {
    double equity;
    double risky_debt;
    double risk_neutral_pd;
    double spread;
};

inline MertonResult merton_credit(double firm_value, double debt_face,
                                  double firm_volatility, double rate,
                                  double maturity) {
    if (!std::isfinite(firm_value) || !std::isfinite(debt_face) ||
        !std::isfinite(firm_volatility) || !std::isfinite(rate) ||
        !std::isfinite(maturity) || !(firm_value > 0.0) || !(debt_face > 0.0) ||
        !(firm_volatility > 0.0) || !(maturity > 0.0))
        throw std::invalid_argument("merton_credit: invalid input");
    const double s2 = firm_volatility * firm_volatility;
    const double vol_t = firm_volatility * std::sqrt(maturity);
    const double d1 = (std::log(firm_value / debt_face) +
                       (rate + 0.5 * s2) * maturity) / vol_t;
    const double d2 = d1 - vol_t;
    const double riskless_debt = debt_face * std::exp(-rate * maturity);
    MertonResult out;
    out.equity = firm_value * norm_cdf(d1) - riskless_debt * norm_cdf(d2);
    out.risky_debt = firm_value - out.equity;
    out.risk_neutral_pd = norm_cdf(-d2);
    if (!(out.risky_debt > 0.0) || !(riskless_debt > 0.0))
        throw std::invalid_argument("merton_credit: degenerate debt value");
    out.spread = -std::log(out.risky_debt / riskless_debt) / maturity;
    return out;
}

// Bootstrap the zero rate at the last coupon date from a unit-face par bond.
// With per-period coupon c = target_par_coupon and prefix discount factors
// known, solve
//   c*(sum_{i<N} exp(-z_i*t_i)*(1/f) + exp(-z*t_N)*(1/f)) + exp(-z*t_N) = 1
// for z.  This function takes no frequency argument, so it uses annual
// coupon dates (f = 1): the 1/f factor is unity and each period pays c per
// unit face, matching par_yield's per-period convention.
// known_zero_rates holds the rates for the first N-1 coupon dates; a
// full-length vector is also accepted with its last (unknown) entry ignored.
// Bisection on z in [-0.99, 2.0], at most 200 iterations, stopping when the
// bracket is 1e-14 wide; the bracket must contain a sign change.
inline double bootstrap_par_zero_rate(double target_par_coupon,
                                      const std::span<const double> coupon_times,
                                      const std::span<const double> known_zero_rates) {
    const std::size_t n = coupon_times.size();
    if (n == 0) throw std::invalid_argument("bootstrap_par_zero_rate: empty times");
    detail::check_times(coupon_times,
                        "bootstrap_par_zero_rate: times must be positive and strictly increasing");
    if (!std::isfinite(target_par_coupon) || !(target_par_coupon > 0.0))
        throw std::invalid_argument("bootstrap_par_zero_rate: coupon must be positive");
    if (known_zero_rates.size() + 1 != n && known_zero_rates.size() != n)
        throw std::invalid_argument("bootstrap_par_zero_rate: size mismatch");
    const std::size_t prefix = known_zero_rates.size() < n ? known_zero_rates.size() : n - 1;
    for (std::size_t i = 0; i < prefix; ++i)
        detail::check_finite(known_zero_rates[i],
                             "bootstrap_par_zero_rate: non-finite zero rate");
    const double t_last = coupon_times[n - 1];
    auto excess = [&](double z) {
        double pv = 0.0;
        for (std::size_t i = 0; i < prefix; ++i)
            pv += std::exp(-known_zero_rates[i] * coupon_times[i]);
        const double p_last = std::exp(-z * t_last);
        return target_par_coupon * (pv + p_last) + p_last - 1.0;
    };
    double lo = -0.99, hi = 2.0;
    if (!(excess(lo) > 0.0 && excess(hi) < 0.0))
        throw std::invalid_argument("bootstrap_par_zero_rate: no sign change in [-0.99, 2]");
    for (int iteration = 0; iteration < 200 && (hi - lo) > 1e-14; ++iteration) {
        const double mid = 0.5 * (lo + hi);
        if (excess(mid) > 0.0)
            lo = mid;
        else
            hi = mid;
    }
    return 0.5 * (lo + hi);
}

// Convenience wrapper: sequentially bootstrap a full par curve.  par_coupons[i]
// is the per-period (annual, f = 1) par coupon for coupon_times[i]; the return
// value holds the zero rates for the same dates.
inline std::vector<double> bootstrap_zero_curve(const std::span<const double> coupon_times,
                                                const std::span<const double> par_coupons) {
    if (coupon_times.size() != par_coupons.size())
        throw std::invalid_argument("bootstrap_zero_curve: size mismatch");
    detail::check_times(coupon_times,
                        "bootstrap_zero_curve: times must be positive and strictly increasing");
    std::vector<double> zeros;
    zeros.reserve(coupon_times.size());
    for (std::size_t i = 0; i < coupon_times.size(); ++i) {
        const std::span<const double> dates(coupon_times.data(), i + 1);
        const std::span<const double> known(zeros);
        const double z = bootstrap_par_zero_rate(par_coupons[i], dates, known);
        zeros.push_back(z);
    }
    return zeros;
}

}  // namespace evoquant
