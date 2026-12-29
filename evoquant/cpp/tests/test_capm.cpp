#include "evoquant/statistics/capm.hpp"
#include <cassert>
int main() {
    auto fit=evoquant::market_fit({-2,0,1,3},{-3,1,3,7});
    assert(std::abs(fit.first-1)<1e-12 && std::abs(fit.second-2)<1e-12);
    try { evoquant::market_fit({1,1},{0,1}); }
    catch (const std::invalid_argument&) { return 0; }
    return 1;
}
