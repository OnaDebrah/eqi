#include "evoquant/rates/fixed_income.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

int assertions = 0;

int check(bool ok, const char* expr, int line) {
    ++assertions;
    if (!ok) std::cout << "FAIL line " << line << ": " << expr << "\n";
    return ok ? 0 : 1;
}

double rel_err(double actual, double expected) {
    return std::abs(actual - expected) / std::max(std::abs(expected), 1e-300);
}

template <class F>
bool throws_invalid_argument(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

}  // namespace

#define CHECK(cond)                              \
    do {                                         \
        if (check(static_cast<bool>(cond), #cond, __LINE__)) return 1; \
    } while (0)

int main() {
    using namespace evoquant;

    // 1. Zero-coupon discount factor: exp(-0.05*10) = exp(-0.5).
    {
        const double p = zero_coupon_price(0.05, 10.0);
        CHECK(std::abs(p - std::exp(-0.5)) <= 1e-13);
        CHECK(std::abs(zero_coupon_price(0.05, 0.0) - 1.0) <= 1e-15);
    }

    // 2. 3-year annual 5% coupon bond, unit face, flat 3% continuous curve.
    {
        const std::vector<double> times{1.0, 2.0, 3.0};
        const std::vector<double> cashflows{0.05, 0.05, 1.05};
        const std::vector<double> zeros{0.03, 0.03, 0.03};
        const double expected =
            0.05 * std::exp(-0.03) + 0.05 * std::exp(-0.06) + 1.05 * std::exp(-0.09);
        CHECK(std::abs(bond_price(times, cashflows, zeros) - expected) <= 1e-13);
    }

    // 3. Yield-based price.  Definition: frequency-1 discount factors are
    //    (1 + ytm)^(-t), so a flat continuous curve z corresponds to
    //    ytm = e^z - 1 (NOT ytm = z, which is the annually compounded quote).
    {
        const std::vector<double> times{1.0, 2.0, 3.0};
        const std::vector<double> cashflows{0.05, 0.05, 1.05};
        const std::vector<double> zeros{0.03, 0.03, 0.03};
        const double direct = 0.05 * std::pow(1.03, -1.0) + 0.05 * std::pow(1.03, -2.0) +
                              1.05 * std::pow(1.03, -3.0);
        CHECK(std::abs(bond_price_from_yield(times, cashflows, 0.03, 1) - direct) <= 1e-13);
        const double ytm = std::expm1(0.03);
        CHECK(std::abs(bond_price_from_yield(times, cashflows, ytm, 1) -
                       bond_price(times, cashflows, zeros)) <= 1e-13);
        // Semiannual discount factors are (1 + ytm/2)^(-2t).
        const double p2 = bond_price_from_yield(times, cashflows, 0.03, 2);
        const double d2 = 0.05 * std::pow(1.015, -2.0) + 0.05 * std::pow(1.015, -4.0) +
                          1.05 * std::pow(1.015, -6.0);
        CHECK(std::abs(p2 - d2) <= 1e-13);
    }

    // 4. 10-year annual 5% coupon par bond at ytm 5% (price = 1).
    //    Risk measures checked against central differences of the price
    //    function: duration at h = 1e-6, convexity at h = 1e-5 (a second
    //    difference at 1e-6 loses ~2e-5 to cancellation, above the 1e-6
    //    tolerance; at 1e-5 the observed error is ~3e-8).
    {
        std::vector<double> times(10), cashflows(10, 0.05);
        for (int i = 0; i < 10; ++i) times[static_cast<std::size_t>(i)] = i + 1.0;
        cashflows[9] = 1.05;
        const double ytm = 0.05;
        const BondRisk risk = bond_risk(times, cashflows, ytm, 1);
        CHECK(std::abs(risk.price - 1.0) <= 1e-12);
        auto price = [&](double y) { return bond_price_from_yield(times, cashflows, y, 1); };
        const double h_dur = 1e-6;
        const double modified_fd =
            -(price(ytm + h_dur) - price(ytm - h_dur)) / (2.0 * h_dur * risk.price);
        CHECK(rel_err(risk.modified, modified_fd) <= 1e-6);
        const double h_cvx = 1e-5;
        const double convexity_fd =
            (price(ytm + h_cvx) - 2.0 * price(ytm) + price(ytm - h_cvx)) /
            (h_cvx * h_cvx * risk.price);
        CHECK(rel_err(risk.convexity, convexity_fd) <= 1e-6);
        CHECK(std::abs(risk.macaulay - risk.modified * (1.0 + ytm)) <= 1e-12);
        CHECK(rel_err(risk.dv01, risk.price * risk.modified * 1e-4) <= 1e-15);
        CHECK(risk.macaulay > 7.0 && risk.macaulay < 9.0);
        CHECK(risk.convexity > 60.0 && risk.convexity < 90.0);
    }

    // 5. Par yield on a flat 4% continuous curve, annual dates 1..10.
    //    The per-period (annual) par coupon solves c*sum P_i + P_N = 1 with
    //    P_i = e^{-z*t_i}, hence c = e^z - 1 and log1p(c) = z.  (The literal
    //    "c = 0.04" in the brief is the annually compounded reading.)
    {
        std::vector<double> times(10), zeros(10, 0.04);
        for (int i = 0; i < 10; ++i) times[static_cast<std::size_t>(i)] = i + 1.0;
        const double c = par_yield(times, zeros, 1);
        CHECK(std::abs(c - std::expm1(0.04)) <= 1e-12);
        CHECK(std::abs(std::log1p(c) - 0.04) <= 1e-12);
        double pv = std::exp(-0.4);
        for (int i = 0; i < 10; ++i) pv += c * std::exp(-0.04 * times[static_cast<std::size_t>(i)]);
        CHECK(std::abs(pv - 1.0) <= 1e-12);
    }

    // 6. Bootstrap a non-flat curve z(t) = 0.02 + 0.01*exp(-0.5*t), t = 1..10.
    //    Coupons are generated with the par formula, then each zero is
    //    recovered sequentially to 1e-10 and every par bond reprices to 1.
    {
        const int n = 10;
        std::vector<double> times(n), ztrue(n), par(n);
        for (int i = 0; i < n; ++i) {
            times[static_cast<std::size_t>(i)] = i + 1.0;
            ztrue[static_cast<std::size_t>(i)] =
                0.02 + 0.01 * std::exp(-0.5 * times[static_cast<std::size_t>(i)]);
        }
        double sum = 0.0;
        for (int k = 0; k < n; ++k) {
            const double p = std::exp(-ztrue[static_cast<std::size_t>(k)] * times[static_cast<std::size_t>(k)]);
            sum += p;
            par[static_cast<std::size_t>(k)] = (1.0 - p) / sum;
        }

        // par_yield reproduces the coupon schedule used above.
        for (int k = 0; k < n; ++k) {
            const std::span<const double> t_prefix(times.data(), static_cast<std::size_t>(k) + 1);
            const std::span<const double> z_prefix(ztrue.data(), static_cast<std::size_t>(k) + 1);
            CHECK(std::abs(par_yield(t_prefix, z_prefix, 1) - par[static_cast<std::size_t>(k)]) <= 1e-12);
        }

        // Full vector-returning bootstrap.
        const std::vector<double> zeros = bootstrap_zero_curve(times, par);
        CHECK(zeros.size() == static_cast<std::size_t>(n));
        for (int k = 0; k < n; ++k)
            CHECK(std::abs(zeros[static_cast<std::size_t>(k)] - ztrue[static_cast<std::size_t>(k)]) <= 1e-10);

        // Explicit sequential bootstrapping, one known prefix at a time.
        std::vector<double> known;
        for (int k = 0; k < n; ++k) {
            const std::span<const double> dates(times.data(), static_cast<std::size_t>(k) + 1);
            const double z = bootstrap_par_zero_rate(par[static_cast<std::size_t>(k)], dates, known);
            CHECK(std::abs(z - ztrue[static_cast<std::size_t>(k)]) <= 1e-10);
            double pv = std::exp(-z * times[static_cast<std::size_t>(k)]);
            for (int i = 0; i < k; ++i)
                pv += par[static_cast<std::size_t>(k)] *
                      std::exp(-known[static_cast<std::size_t>(i)] * times[static_cast<std::size_t>(i)]);
            pv += par[static_cast<std::size_t>(k)] * std::exp(-z * times[static_cast<std::size_t>(k)]);
            CHECK(std::abs(pv - 1.0) <= 1e-12);
            known.push_back(z);
        }

        // Every par bond reprices to 1 with the fully bootstrapped curve.
        for (int k = 0; k < n; ++k) {
            double pv = 0.0;
            for (int i = 0; i <= k; ++i)
                pv += par[static_cast<std::size_t>(k)] *
                      std::exp(-zeros[static_cast<std::size_t>(i)] * times[static_cast<std::size_t>(i)]);
            pv += std::exp(-zeros[static_cast<std::size_t>(k)] * times[static_cast<std::size_t>(k)]);
            CHECK(std::abs(pv - 1.0) <= 1e-12);
        }
    }

    // 7. Nelson-Siegel / Svensson limits.
    {
        const double b0 = 0.03, b1 = -0.02, b2 = 0.01, lambda = 2.5;
        CHECK(std::abs(nelson_siegel(0.0, b0, b1, b2, lambda) - (b0 + b1)) <= 1e-9);
        CHECK(std::abs(nelson_siegel(1e-10, b0, b1, b2, lambda) - (b0 + b1)) <= 1e-9);
        CHECK(std::abs(nelson_siegel(1e6, b0, b1, b2, lambda) - b0) <= 1e-6);
        const double l2 = 5.0;
        for (double tau : {0.0, 1e-8, 0.25, 1.0, 5.0, 30.0, 100.0})
            CHECK(std::abs(svensson(tau, b0, b1, b2, 0.0, lambda, l2) -
                           nelson_siegel(tau, b0, b1, b2, lambda)) <= 1e-14);
        CHECK(std::abs(svensson(0.0, b0, b1, b2, 0.01, lambda, l2) - (b0 + b1)) <= 1e-9);
    }

    // 8. Vasicek: tau = 0, monotonicity for r0 > theta, the ln P = ln A - B r0
    //    identity, and the sigma -> 0 deterministic limit.
    {
        const double r0 = -0.01, kappa = 0.5, theta = 0.03, sigma = 0.01, tau = 5.0;
        CHECK(std::abs(vasicek_zero_price(r0, kappa, theta, sigma, 0.0) - 1.0) <= 1e-15);
        bool monotone = true;
        double previous = 1.0;
        for (double t : {0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0}) {
            const double p = vasicek_zero_price(0.05, kappa, theta, sigma, t);
            if (!(p < previous)) monotone = false;
            previous = p;
        }
        CHECK(monotone);
        const double B = -std::expm1(-kappa * tau) / kappa;
        const double s2 = sigma * sigma;
        const double ln_a = (theta - s2 / (2.0 * kappa * kappa)) * (B - tau) -
                            s2 * B * B / (4.0 * kappa);
        const double p = vasicek_zero_price(r0, kappa, theta, sigma, tau);
        CHECK(std::abs(std::log(p) - (ln_a - B * r0)) <= 1e-13);
        const double deterministic =
            std::exp(-(theta * tau + (r0 - theta) * (-std::expm1(-kappa * tau) / kappa)));
        CHECK(std::abs(vasicek_zero_price(r0, kappa, theta, 1e-8, tau) - deterministic) <= 1e-12);
    }

    // 9. CIR: deterministic sigma = 0 limit, sigma -> 0 limit, tau = 0,
    //    the literal closed form, Feller condition, monotonicity.
    {
        const double kappa = 0.5, theta = 0.05, sigma = 0.05, r0 = 0.03, tau = 5.0;
        const double b_det = -std::expm1(-kappa * tau) / kappa;
        const double deterministic = std::exp(-(theta * tau + (r0 - theta) * b_det));
        CHECK(std::abs(cir_zero_price(r0, kappa, theta, 0.0, tau) - deterministic) <= 1e-15);
        CHECK(std::abs(cir_zero_price(r0, kappa, theta, 0.0, 0.0) - 1.0) <= 1e-15);
        CHECK(std::abs(cir_zero_price(r0, kappa, theta, sigma, 0.0) - 1.0) <= 1e-15);
        CHECK(std::abs(cir_zero_price(r0, kappa, theta, 1e-8, tau) - deterministic) <= 1e-9);

        // Literal closed form from the specification (moderate sigma).
        const double gamma = std::sqrt(kappa * kappa + 2.0 * sigma * sigma);
        const double eg = std::exp(gamma * tau);
        const double denominator = (gamma + kappa) * (eg - 1.0) + 2.0 * gamma;
        const double B = 2.0 * (eg - 1.0) / denominator;
        const double ln_a = (2.0 * kappa * theta / (sigma * sigma)) *
                            std::log(2.0 * gamma * std::exp((kappa + gamma) * tau / 2.0) / denominator);
        CHECK(rel_err(cir_zero_price(r0, kappa, theta, sigma, tau), std::exp(ln_a - B * r0)) <= 1e-10);

        CHECK(cir_feller_condition(0.5, 0.05, 0.05));
        CHECK(!cir_feller_condition(0.5, 0.05, 0.5));

        bool monotone = true;
        double previous = 1.0;
        for (double t : {0.5, 1.0, 2.0, 5.0, 10.0, 20.0}) {
            const double p = cir_zero_price(0.06, kappa, theta, sigma, t);
            if (!(p < previous)) monotone = false;
            previous = p;
        }
        CHECK(monotone);
    }

    // 10. Hull-White: t = 0 identity, and P(t,T) <= 1 with monotonicity in T.
    {
        const double r0 = 0.03, a = 0.1, sigma = 0.01;
        CHECK(std::abs(hull_white_zero_price(r0, a, sigma, 0.0, 5.0, 1.0, 0.85, r0) - 0.85) <= 1e-12);
        const double p0_t = std::exp(-0.03);
        bool bounded = true, monotone = true;
        double previous = 2.0;
        for (double T : {1.5, 2.0, 3.0, 5.0, 7.0, 10.0, 30.0}) {
            const double price = hull_white_zero_price(r0, a, sigma, 1.0, T, p0_t,
                                                       std::exp(-0.03 * T), r0);
            if (!(price > 0.0 && price <= 1.0)) bounded = false;
            if (!(price < previous)) monotone = false;
            previous = price;
        }
        CHECK(bounded);
        CHECK(monotone);
    }

    // 11. Merton credit model.
    {
        const MertonResult m = merton_credit(100.0, 60.0, 0.2, 0.05, 1.0);
        CHECK(std::abs(m.equity + m.risky_debt - 100.0) <= 1e-12);
        CHECK(m.spread >= 0.0);
        CHECK(m.risk_neutral_pd >= 0.0 && m.risk_neutral_pd <= 1.0);
        CHECK(m.equity > 0.0 && m.risky_debt > 0.0);
        const MertonResult small = merton_credit(100.0, 60.0, 1e-6, 0.05, 1.0);
        CHECK(std::abs(small.spread) <= 1e-5);
        CHECK(std::abs(m.risk_neutral_pd - norm_cdf(-(std::log(100.0 / 60.0) +
              (0.05 + 0.5 * 0.04)) / 0.2 + 0.2)) <= 1e-14);
        CHECK(std::abs(norm_cdf(0.0) - 0.5) <= 1e-15);
        CHECK(std::abs(norm_cdf(1.96) - 0.9750021048517795) <= 1e-12);
        CHECK(std::abs(norm_cdf(-1.96) - 0.0249978951482205) <= 1e-12);
    }

    // 12. HJM drift for constant volatility: sigma^2 (T - t).
    {
        CHECK(std::abs(hjm_drift(0.0, 2.0, 0.01) - 0.0002) <= 1e-15);
        CHECK(std::abs(hjm_drift(1.0, 3.0, 0.02) - 0.0008) <= 1e-16);
        CHECK(hjm_drift(2.0, 2.0, 0.05) == 0.0);
    }

    // 13. Cross-language parity: expected values were produced by the Python
    //     reference implementation at the current worktree commit.  Equality
    //     is asserted to 1e-12, and to 1e-10 for the bootstrapped zeros.
    {
        // bond_risk: 3-year annual 5% coupon bond at ytm 5%.
        {
            const std::vector<double> times{1.0, 2.0, 3.0};
            const std::vector<double> cashflows{0.05, 0.05, 1.05};
            const BondRisk r = bond_risk(times, cashflows, 0.05, 1);
            CHECK(std::abs(r.price - 0.9999999999999999) <= 1e-12);
            CHECK(std::abs(r.macaulay - 2.8594104308390027) <= 1e-12);
            CHECK(std::abs(r.modified - 2.723248029370479) <= 1e-12);
            CHECK(std::abs(r.convexity - 10.205624199793297) <= 1e-12);
            CHECK(std::abs(r.dv01 - 0.00027232480293704785) <= 1e-12);
        }
        CHECK(std::abs(vasicek_zero_price(0.02, 0.8, 0.03, 0.01, 5.0) -
                       0.8715506966767017) <= 1e-12);
        CHECK(std::abs(cir_zero_price(0.02, 0.8, 0.05, 0.05, 5.0) -
                       0.8082044324011486) <= 1e-12);
        CHECK(std::abs(nelson_siegel(2.5, 0.045, -0.02, -0.008, 1.5) -
                       0.03288411495037153) <= 1e-12);
        CHECK(std::abs(svensson(7.0, 0.045, -0.02, -0.008, 0.018, 1.2, 6.0) -
                       0.045256288750948545) <= 1e-12);
        CHECK(std::abs(hull_white_zero_price(0.03, 0.05, 0.01, 3.0, 7.0, 0.97,
                                             std::exp(-0.28), 0.025) -
                       0.7638598231715268) <= 1e-12);
        {
            const MertonResult m = merton_credit(100.0, 80.0, 0.25, 0.03, 5.0);
            CHECK(std::abs(m.equity - 37.993374635967015) <= 1e-12);
            CHECK(std::abs(m.risky_debt - 62.006625364032985) <= 1e-12);
            CHECK(std::abs(m.risk_neutral_pd - 0.34901135445922893) <= 1e-12);
            CHECK(std::abs(m.spread - 0.02095707892555592) <= 1e-12);
        }
        {
            const std::vector<double> times{1.0, 2.0, 3.0, 4.0, 5.0};
            const std::vector<double> coupons{0.02640797749697318, 0.023990293884429078,
                                              0.022531347276978305, 0.021648685762449927,
                                              0.02111331392413017};
            const double expected[] = {0.026065306597126324, 0.02367879441171437,
                                       0.02223130160148428, 0.02135335283236623,
                                       0.020820849986240064};
            const std::vector<double> zeros = bootstrap_zero_curve(times, coupons);
            CHECK(zeros.size() == 5);
            for (std::size_t i = 0; i < zeros.size(); ++i)
                CHECK(std::abs(zeros[i] - expected[i]) <= 1e-10);
        }
        std::cout << "python parity fixtures pass\n";
    }

    // 14. Invalid-input checks: every one must throw std::invalid_argument.
    {
        const std::span<const double> empty;
        const std::vector<double> times{1.0, 2.0};
        const std::vector<double> cashflows{0.05, 1.05};
        const std::vector<double> zeros{0.03, 0.03};
        const std::vector<double> short_cashflows{0.05};
        const std::vector<double> negative_cashflows{-0.05, 1.05};
        const std::vector<double> bad_times{2.0, 1.0};
        const std::vector<double> zero_start_times{0.0, 1.0};

        // negative time / empty / size mismatch / maturity ordering
        CHECK(throws_invalid_argument([&] { zero_coupon_price(0.05, -1.0); }));
        CHECK(throws_invalid_argument([&] { bond_price(empty, empty, empty); }));
        CHECK(throws_invalid_argument([&] { bond_price(times, short_cashflows, zeros); }));
        CHECK(throws_invalid_argument([&] { bond_price(bad_times, cashflows, zeros); }));
        CHECK(throws_invalid_argument([&] { bond_price(zero_start_times, cashflows, zeros); }));
        CHECK(throws_invalid_argument([&] { bond_price(times, negative_cashflows, zeros); }));
        CHECK(throws_invalid_argument([&] { bond_price_from_yield(times, short_cashflows, 0.03, 1); }));
        CHECK(throws_invalid_argument([&] { bond_price_from_yield(times, cashflows, 0.03, 0); }));
        // ytm <= -frequency
        CHECK(throws_invalid_argument([&] { bond_price_from_yield(times, cashflows, -1.0, 1); }));
        CHECK(throws_invalid_argument([&] { bond_risk(times, cashflows, -1.0, 1); }));
        CHECK(throws_invalid_argument([&] { bond_risk(times, short_cashflows, 0.03, 1); }));
        CHECK(throws_invalid_argument([&] { par_yield(times, short_cashflows, 1); }));
        CHECK(throws_invalid_argument([&] { par_yield(empty, empty, 1); }));
        CHECK(throws_invalid_argument([&] { par_yield(times, zeros, 0); }));
        // bootstrap
        CHECK(throws_invalid_argument([&] { bootstrap_par_zero_rate(0.03, empty, empty); }));
        CHECK(throws_invalid_argument([&] { bootstrap_par_zero_rate(0.0, times, std::span<const double>{}); }));
        CHECK(throws_invalid_argument([&] { bootstrap_par_zero_rate(0.03, std::vector<double>{1.0, 2.0, 3.0}, std::vector<double>{0.03}); }));
        CHECK(throws_invalid_argument([&] { bootstrap_par_zero_rate(0.03, bad_times, empty); }));
        CHECK(throws_invalid_argument([&] { bootstrap_par_zero_rate(100.0, std::vector<double>{1.0}, empty); }));
        CHECK(throws_invalid_argument([&] { bootstrap_zero_curve(times, short_cashflows); }));
        // model parameters
        CHECK(throws_invalid_argument([&] { nelson_siegel(-1.0, 0.03, 0.0, 0.0, 2.0); }));
        CHECK(throws_invalid_argument([&] { nelson_siegel(1.0, 0.03, 0.0, 0.0, 0.0); }));
        CHECK(throws_invalid_argument([&] { svensson(1.0, 0.03, 0.0, 0.0, 0.0, 2.0, -1.0); }));
        CHECK(throws_invalid_argument([&] { vasicek_zero_price(0.03, 0.0, 0.03, 0.01, 1.0); }));
        CHECK(throws_invalid_argument([&] { vasicek_zero_price(0.03, 0.5, 0.03, -0.01, 1.0); }));
        CHECK(throws_invalid_argument([&] { vasicek_zero_price(0.03, 0.5, 0.03, 0.01, -1.0); }));
        CHECK(throws_invalid_argument([&] { cir_zero_price(0.03, 0.0, 0.03, 0.01, 1.0); }));
        CHECK(throws_invalid_argument([&] { cir_zero_price(0.03, 0.5, -0.03, 0.01, 1.0); }));
        CHECK(throws_invalid_argument([&] { cir_zero_price(-0.03, 0.5, 0.03, 0.01, 1.0); }));
        CHECK(throws_invalid_argument([&] { cir_zero_price(0.03, 0.5, 0.03, -0.01, 1.0); }));
        CHECK(throws_invalid_argument([&] { cir_feller_condition(0.0, 0.05, 0.05); }));
        CHECK(throws_invalid_argument([&] { hull_white_zero_price(0.03, 0.1, 0.01, 2.0, 2.0, 1.0, 0.9, 0.03); }));
        CHECK(throws_invalid_argument([&] { hull_white_zero_price(0.03, 0.1, 0.01, 1.0, 2.0, 0.0, 0.9, 0.03); }));
        CHECK(throws_invalid_argument([&] { hull_white_zero_price(0.03, 0.1, 0.01, 1.0, 2.0, 1.0, -0.9, 0.03); }));
        CHECK(throws_invalid_argument([&] { hjm_drift(2.0, 1.0, 0.01); }));
        CHECK(throws_invalid_argument([&] { hjm_drift(0.0, 1.0, -0.01); }));
        CHECK(throws_invalid_argument([&] { merton_credit(0.0, 60.0, 0.2, 0.05, 1.0); }));
        CHECK(throws_invalid_argument([&] { merton_credit(100.0, 0.0, 0.2, 0.05, 1.0); }));
        CHECK(throws_invalid_argument([&] { merton_credit(100.0, 60.0, 0.0, 0.05, 1.0); }));
        CHECK(throws_invalid_argument([&] { merton_credit(100.0, 60.0, 0.2, 0.05, 0.0); }));
    }

    std::cout << "rates fixtures pass (" << assertions << " assertions)\n";
    return 0;
}
