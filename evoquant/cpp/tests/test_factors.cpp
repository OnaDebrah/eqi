#include "evoquant/statistics/factors.hpp"
#include <cassert>
int main() {
    auto r=evoquant::diagonal_factor_risk({.5,0,.5},{{1,0},{.5,1},{0,1}},{4,1},{1,1,1});
    assert(std::abs(r.first-1.25)<1e-12 && std::abs(r.second-.5)<1e-12);
    try { evoquant::diagonal_factor_risk({1},{{1}},{-1},{1}); }
    catch (const std::invalid_argument&) { return 0; }
    return 1;
}
