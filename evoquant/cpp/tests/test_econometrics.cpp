#include "evoquant/statistics/econometrics.hpp"
#include <cassert>
#include <cmath>

int main() {
    const auto state = evoquant::filter_step({1, .25}, 3, .8, .2, .09, .75);
    assert(std::abs(state.mean - 1.5) < 1e-14);
    assert(std::abs(state.variance - .1875) < 1e-14);
    assert(std::abs(evoquant::ar1_forecast(state.mean, .2, .8) - 1.4) < 1e-14);
    try {
        evoquant::filter_step(state, 1, 1, 0, 0, 0);
        return 1;
    } catch (const std::invalid_argument&) {
        return 0;
    }
}
