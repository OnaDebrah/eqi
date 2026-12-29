#include "evoquant/risk/tail.hpp"

#include <cassert>
#include <cmath>
#include <vector>

int main() {
    using namespace evoquant;
    std::vector<double> x(10);
    for (std::size_t i = 0; i < 10; ++i) x[i] = 0.01 * static_cast<double>(i + 1);
    assert(std::abs(historical_var(x, 0.80) - 0.09) < 1e-12);
    assert(std::abs(historical_es(x, 0.80) - 0.095) < 1e-12);
    assert(historical_es(x, 0.99) >= historical_var(x, 0.99));

    std::vector<int> hits(100, 0);
    hits[0] = hits[1] = hits[2] = 1;
    const double lr = kupiec_pof(hits, 100, 0.99);
    assert(std::abs(lr - 2.6323526355544757) < 1e-10);
    assert(std::abs(chi2_1_sf(lr) - 0.10470646146666306) < 1e-10);

    bool threw = false;
    try { historical_var(std::vector<double>{1, 2}, 0.99); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    return 0;
}
