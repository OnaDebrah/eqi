#include "evoquant/strategies/scoring.hpp"

#include <cassert>
#include <cmath>
#include <vector>

int main() {
    using namespace evoquant;
    const std::vector<double> x{1, 2, 3};
    const auto z = zscore(x);
    assert(std::abs(z[0] + 1.224744871391589) < 1e-12);
    assert(std::abs(z[1]) < 1e-12);
    assert(std::abs(z[2] - 1.224744871391589) < 1e-12);

    const std::vector<double> raw{1, 2, 3, 4, 100};
    const auto w = winsorize(raw, 0.0, 0.8);
    assert(std::abs(w[4] - 23.2) < 1e-12);

    const std::vector<double> scores{1, 2, 10, 20};
    const std::vector<int> sectors{0, 0, 1, 1};
    const auto sn = sector_neutral(scores, sectors);
    assert(std::abs(sn[0] + 0.5) < 1e-12);
    assert(std::abs(sn[1] - 0.5) < 1e-12);
    assert(std::abs(sn[2] + 5.0) < 1e-12);
    assert(std::abs(sn[3] - 5.0) < 1e-12);

    bool threw = false;
    try { zscore(std::vector<double>{2.0, 2.0, 2.0}); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    return 0;
}
