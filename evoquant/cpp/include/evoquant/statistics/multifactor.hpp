#pragma once
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>
namespace evoquant {
// Same return units in all six legs. No cash, financing, or execution model.
inline std::pair<double,double> six_portfolio_factors(
        const std::array<double,6>& r) {
    for (double x : r)
        if (!std::isfinite(x)) throw std::invalid_argument("nonfinite leg");
    return {(r[0]+r[1]+r[2]-r[3]-r[4]-r[5])/3.,
            (r[2]+r[5]-r[0]-r[3])/2.};
}
}
