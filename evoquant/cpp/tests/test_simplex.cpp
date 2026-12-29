#include "evoquant/statistics/simplex.hpp"
#include <cassert>
#include <limits>

int main() {
    auto w = evoquant::simplex_projection({.8, .7, -.1});
    assert(std::abs(w[0]-.55) < 1e-14 && std::abs(w[1]-.45) < 1e-14 && w[2]==0);
    assert(evoquant::simplex_projection({1e20, 1e20}) == std::vector<double>({.5,.5}));
    try {
        evoquant::simplex_projection({std::numeric_limits<double>::infinity()});
        return 1;
    } catch (const std::invalid_argument&) {
        return 0;
    }
}
