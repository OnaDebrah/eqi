#include "evoquant/strategies/options.hpp"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
int checks = 0;
void expect(bool condition, const char* message) {
    ++checks;
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}
void expect_close(double actual, double expected, double tol,
                  const char* message) {
    ++checks;
    if (!(std::fabs(actual - expected) <= tol)) {
        std::fprintf(stderr, "FAIL: %s (got %.17g expected %.17g)\n", message,
                     actual, expected);
        std::exit(1);
    }
}
template <typename F>
void expect_throws(F&& f, const char* message) {
    ++checks;
    try {
        f();
    } catch (const std::invalid_argument&) {
        return;
    }
    std::fprintf(stderr, "FAIL: %s (no throw)\n", message);
    std::exit(1);
}
}  // namespace

int main() {
    using namespace evoquant;

    // 1. Terminal payoffs and parity.
    expect(vanilla_payoff(120.0, 100.0, false) == 20.0, "call payoff");
    expect(vanilla_payoff(80.0, 100.0, true) == 20.0, "put payoff");
    for (double s : {50.0, 100.0, 150.0}) {
        expect_close(vanilla_payoff(s, 100.0, false) - vanilla_payoff(s, 100.0, true),
                     s - 100.0, 1e-12, "terminal parity");
    }

    // 2. Strategy P&L on a bull call spread.
    std::vector<double> terminal{80.0, 120.0};
    std::vector<OptionLeg> legs{{100.0, false, 1.0}, {120.0, false, -1.0}};
    const auto pnl = strategy_pnl(terminal, legs, 0.0);
    expect_close(pnl[0], 0.0, 1e-12, "spread low");
    expect_close(pnl[1], 20.0, 1e-12, "spread high");

    // 3. SVI fixtures.
    expect_close(svi_total_variance(0.1, 0.02, 0.15, -0.4, -0.05, 0.12),
                 0.039814059068447816, 1e-12, "svi total variance");
    expect_close(svi_implied_vol(0.0, 1.0, 0.02, 0.15, -0.4, -0.05, 0.12),
                 0.19104973174542803, 1e-12, "svi implied vol");

    // 4. Butterfly density and violations on a flat surface.
    std::vector<double> strikes, calls;
    for (double k = 70.0; k <= 130.0; k += 5.0) {
        strikes.push_back(k);
        calls.push_back(bsm_price(100.0, k, 0.2, 0.5, 0.0));
    }
    const auto density = butterfly_density(strikes, calls, 0.0, 0.5);
    expect_close(density[0], 0.005676683395686277, 1e-12, "density 75");
    expect_close(density[1], 0.011445470782630873, 1e-12, "density 80");
    expect_close(density[2], 0.01848506137395134, 1e-12, "density 85");
    expect_close(density[3], 0.02471990179318708, 1e-12, "density 90");
    expect(butterfly_violation_count(strikes, calls, 0.0, 0.5) == 0,
           "flat surface arb free");
    std::vector<double> bad = calls;
    bad[6] -= 2.0;
    expect(butterfly_violation_count(strikes, bad, 0.0, 0.5) >= 1,
           "concavity flagged");

    // 5. Calendar monotonicity.
    std::vector<double> mats{0.25, 0.5, 1.0};
    std::vector<double> ks{80.0, 100.0, 120.0};
    std::vector<std::vector<double>> prices(3, std::vector<double>(3));
    for (std::size_t i = 0; i < mats.size(); ++i)
        for (std::size_t j = 0; j < ks.size(); ++j)
            prices[i][j] = bsm_price(100.0, ks[j], 0.2, mats[i], 0.0);
    expect(calendar_violation_count(mats, ks, prices) == 0, "calendar ok");
    prices[2][1] = prices[1][1] - 1.0;
    expect(calendar_violation_count(mats, ks, prices) >= 1, "calendar flagged");

    // 6. Variance swap replication on a flat smile.
    std::vector<double> strip, strip_calls, strip_puts;
    for (double k = 20.0; k <= 300.0; k += 1.0) {
        strip.push_back(k);
        strip_calls.push_back(bsm_price(100.0, k, 0.2, 1.0, 0.0));
        strip_puts.push_back(bsm_price(100.0, k, 0.2, 1.0, 0.0, 0.0, true));
    }
    expect_close(variance_swap_fair_strike(strip, strip_calls, strip_puts, 100.0,
                                           0.0, 1.0),
                 0.04001666614105784, 1e-10, "variance swap strike");

    // 7. Realised variance and implied correlation.
    std::vector<double> rets{0.01, -0.02, 0.015, 0.0, -0.005};
    expect_close(realized_variance(rets, 1.0 / 252.0), 0.0378, 1e-12,
                 "realised variance");
    std::vector<double> w{0.5, 0.5}, vol{0.2, 0.2};
    expect_close(implied_correlation(0.15, w, vol), 0.12499999999999974, 1e-12,
                 "implied correlation");
    expect_close(implied_correlation(0.2, w, vol), 1.0, 1e-12,
                 "implied correlation one");

    // 8. Delta-hedge accounting on a deterministic path.
    std::vector<double> path, times;
    for (int i = 0; i <= 52; ++i) {
        path.push_back(100.0 * std::exp(0.15 * i / 52.0));
        times.push_back(i / 52.0);
    }
    expect_close(delta_hedge_pnl(path, times, 105.0, false, 0.2, -1.0, 0.0, 0.2,
                                 0.0),
                 5.193750759164775, 1e-10, "delta hedge pnl");
    expect(delta_hedge_pnl(path, times, 105.0, false, 0.2, -1.0, 0.0, 0.2,
                           0.002) <
               delta_hedge_pnl(path, times, 105.0, false, 0.2, -1.0, 0.0, 0.2,
                               0.0),
           "costs reduce hedged pnl");

    // 9. Invalid inputs.
    expect_throws([] { vanilla_payoff(-1.0, 100.0, false); }, "negative terminal");
    expect_throws([] { svi_total_variance(0.0, 0.01, -0.1, 0.0, 0.0, 0.1); },
                  "negative svi b");
    expect_throws([&] { implied_correlation(0.2, std::vector<double>{0.6, 0.6},
                                            vol); },
                  "weights sum");
    expect_throws([&] { delta_hedge_pnl(path, times, 105.0, false, 0.2, 0.0,
                                        0.0, 0.2, 0.0); },
                  "zero quantity");

    std::printf("options fixtures pass (%d assertions)\n", checks);
    return 0;
}
