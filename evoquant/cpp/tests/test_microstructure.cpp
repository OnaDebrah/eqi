#include "evoquant/strategies/microstructure.hpp"

#include <cassert>
#include <cmath>
#include <string>

int main() {
    using namespace evoquant;
    OrderBook ob;
    ob.add("bid", 99, 100);
    ob.add("bid", 98, 200);
    ob.add("ask", 101, 150);
    ob.add("ask", 102, 250);
    assert(ob.best_bid() == 99 && ob.best_ask() == 101);
    assert(std::abs(ob.mid() - 100.0) < 1e-12);
    assert(std::abs(ob.spread() - 2.0) < 1e-12);
    assert(std::abs(ob.obi(1) - (100.0 - 150.0) / 250.0) < 1e-12);
    const auto fills = ob.market("buy", 200);
    assert(fills.size() == 2);
    assert(fills[0].first == 101 && fills[0].second == 150);
    assert(fills[1].first == 102 && fills[1].second == 50);
    assert(ob.best_ask() == 102);

    bool threw = false;
    try { ob.market("sell", 100000); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    return 0;
}
