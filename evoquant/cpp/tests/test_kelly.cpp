#include "evoquant/statistics/kelly.hpp"
#include <cassert>
int main() {
    using evoquant::binary_stake;
    assert(std::abs(binary_stake(.4, 2)-.1)<1e-14);
    assert(binary_stake(.2, 1)==0);
    assert(binary_stake(1, 2)==.95);
    try { binary_stake(.4, 0); } catch(const std::invalid_argument&) { return 0; }
    return 1;
}
