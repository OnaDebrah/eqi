#include "evoquant/strategies/momentum.hpp"

#include <cassert>
#include <cmath>
#include <vector>

int main() {
    using namespace evoquant;
    // Two assets, eight months: asset 0 returns 1%, asset 1 -1%.
    std::vector<double> r(16, 0.0);
    for (std::size_t t = 0; t < 8; ++t) {
        r[0 * 8 + t] = 0.01;
        r[1 * 8 + t] = -0.01;
    }
    const auto s = xs_scores(r, 2, 8, 3, 1);
    assert(!std::isfinite(s[0 * 8 + 3]));
    assert(std::abs(s[0 * 8 + 4] - (std::pow(1.01, 3) - 1.0)) < 1e-12);
    assert(std::abs(s[1 * 8 + 4] - (std::pow(0.99, 3) - 1.0)) < 1e-12);

    // Quantile weights on a monotone score column.
    std::vector<double> scores(10, 0.0);
    for (std::size_t i = 0; i < 10; ++i) scores[i] = static_cast<double>(i);
    const auto w = quantile_weights(scores, 10, 1, 5);
    double total = 0.0, gross = 0.0;
    for (double x : w) { total += x; gross += std::abs(x); }
    assert(std::abs(total) < 1e-12);
    assert(std::abs(gross - 2.0) < 1e-12);
    assert(w[9] > 0.0 && w[0] < 0.0 && w[4] == 0.0);

    bool threw = false;
    try { xs_scores(r, 2, 8, 0, 1); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    return 0;
}
