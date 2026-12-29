#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace evoquant {
inline double binary_stake(double probability, double net_odds, double cap = 0.95) {
    if (!(probability >= 0 && probability <= 1 && std::isfinite(net_odds) &&
          net_odds > 0 && cap >= 0 && cap < 1))
        throw std::invalid_argument("invalid probability, odds or capital limit");
    return std::clamp(probability - (1 - probability) / net_odds, 0.0, cap);
}
}
