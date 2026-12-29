#include "evoquant/strategies/reversion.hpp"

#include <cassert>
#include <cmath>
#include <vector>

int main() {
    using namespace evoquant;
    const std::vector<double> x{0, .1, .15, .05, -.02, .03, .08, .01, -.03, .02, .04, 0};
    const auto f = ar1_fit(x, 1.0 / 252.0);
    assert(std::abs(f.theta - 350.45876359091) < 1e-9);
    assert(std::abs(f.mu - 0.039090909091) < 1e-10);
    assert(std::abs(f.sigma - 1.500005353992) < 1e-9);
    assert(std::abs(f.half_life - std::log(2.0) / f.theta) < 1e-12);

    const std::vector<double> z{0, 0, 2.5, 2.0, 0.2, 0.0, -2.5, -2.0, 0.1, 0.0};
    const std::vector<double> expected{0, 0, -1, -1, 0, 0, 1, 1, 0, 0};
    const auto pos = zscore_positions(z, 2.0, 0.5, 10);
    for (std::size_t i = 0; i < pos.size(); ++i) assert(pos[i] == expected[i]);

    bool threw = false;
    try { zscore_positions(z, 0.5, 1.0, 10); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    return 0;
}
