#include "evoquant/strategies/hrp.hpp"

#include <cassert>
#include <cmath>
#include <vector>

int main() {
    using namespace evoquant;
    const std::size_t n = 4;
    const std::vector<double> corr{1.0, 0.9, 0.0, 0.0,
                                   0.9, 1.0, 0.0, 0.0,
                                   0.0, 0.0, 1.0, 0.9,
                                   0.0, 0.0, 0.9, 1.0};
    const auto d = corr_distance(corr, n);
    assert(std::abs(d[0 * n + 1] - 0.223606797749979) < 1e-12);
    assert(std::abs(d[0 * n + 2] - 0.707106781186548) < 1e-12);
    assert(std::abs(d[0 * n + 0]) < 1e-15);

    const std::vector<double> vol{0.20, 0.30, 0.15, 0.25};
    std::vector<double> cov(n * n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            cov[i * n + j] = vol[i] * vol[j] * corr[i * n + j];
    const std::vector<std::size_t> order{0, 1, 2, 3};
    const auto w = hrp_weights(cov, n, order);
    assert(std::abs(w[0] - 0.262396790595699) < 1e-10);
    assert(std::abs(w[1] - 0.11662079582031068) < 1e-10);
    assert(std::abs(w[2] - 0.45660471587058116) < 1e-10);
    assert(std::abs(w[3] - 0.16437769771340915) < 1e-10);
    double total = 0.0;
    for (double value : w) total += value;
    assert(std::abs(total - 1.0) < 1e-12);

    bool threw = false;
    try { corr_distance(std::vector<double>{1.0, 2.0, 2.0, 1.0}, 2); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    return 0;
}
