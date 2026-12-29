#include "evoquant/strategies/risk_parity.hpp"

#include <cassert>
#include <cmath>
#include <vector>

int main() {
    using namespace evoquant;
    const std::size_t n = 3;
    const std::vector<double> cov{0.04, 0.006, 0.004,
                                  0.006, 0.01, 0.002,
                                  0.004, 0.002, 0.09};
    const auto w = erc_weights(cov, n);
    assert(std::abs(w[0] - 0.2675070314623671) < 1e-12);
    assert(std::abs(w[1] - 0.5350140629247322) < 1e-12);
    assert(std::abs(w[2] - 0.19747890561290077) < 1e-12);

    const auto rc = risk_contributions(w, cov, n);
    const double vol = portfolio_vol(w, cov, n);
    double total = 0.0;
    for (double value : rc) total += value;
    assert(std::abs(total - vol) < 1e-12);
    for (double value : rc) assert(std::abs(value / vol - 1.0 / 3.0) < 1e-9);

    bool threw = false;
    try { erc_weights(std::vector<double>{0, 0, 0, 0}, 2); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    return 0;
}
