#include "evoquant/strategies/regimes.hpp"

#include <cassert>
#include <cstdio>
#include <cmath>
#include <vector>

int main() {
    using namespace evoquant;
    const std::size_t n = 3, d = 1, k = 2;
    const std::vector<double> obs{0.01, 0.03, 0.0};
    const std::vector<double> means{0.0, 0.02};
    const std::vector<double> vars{0.0001, 0.0001};
    const std::vector<double> P{0.9, 0.1, 0.2, 0.8};
    const std::vector<double> pi{0.5, 0.5};
    const auto filt = forward_filter(obs, n, d, means, vars, P, pi, k);
    assert(std::abs(filt[2] - 0.021895630087) < 1e-10);
    assert(std::abs(filt[3] - 0.978104369913) < 1e-10);
    assert(std::abs(filt[4] - 0.66971368453) < 1e-10);
    const auto path = viterbi_path(obs, n, d, means, vars, P, pi, k);
    assert(path[0] == 1 && path[1] == 1 && path[2] == 0);
    bool threw = false;
    try { forward_filter(obs, n, d, means, vars, P, pi, 3); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    return 0;
}
