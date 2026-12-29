#include "evoquant/operations/gateway.hpp"

#include <cassert>
#include <string>

using evoquant::operations::Gateway;
using evoquant::operations::Limits;
using evoquant::operations::Order;
using evoquant::operations::Verdict;

int main() {
    Limits lim;
    lim.max_notional = 500000.0;
    lim.max_position = 50000.0;
    lim.collar = 0.02;
    Gateway gw(lim);

    Order o{"c1", 1, 1, 100.0, 100.0};
    assert(gw.check(o, 100.0, 0.0) == Verdict::Ok);
    // A retry with the same identifier is a no-op, not a second order.
    assert(gw.check(o, 100.0, 0.0) == Verdict::Duplicate);
    assert(gw.applied() == 1);

    // Notional: 6,000 shares at 100 is 600,000.
    assert(gw.check({"c2", 1, 1, 6000.0, 100.0}, 100.0, 0.0) == Verdict::Notional);
    // Position: 49,000 held plus 2,000 breaches 50,000.
    assert(gw.check({"c3", 1, 1, 2000.0, 100.0}, 100.0, 49000.0) == Verdict::Position);
    // A reducing order is allowed even near the limit.
    assert(gw.check({"c4", 1, -1, 2000.0, 100.0}, 100.0, 49000.0) == Verdict::Ok);
    // Collar: a limit price 5% away is a fat finger.
    assert(gw.check({"c5", 1, 1, 10.0, 105.0}, 100.0, 0.0) == Verdict::Collar);
    assert(gw.check({"c6", 1, 1, 10.0, 101.0}, 100.0, 0.0) == Verdict::Ok);
    // Halt blocks everything, including reducing orders.
    gw.set_halted(true);
    assert(gw.check({"c7", 1, -1, 10.0, 100.0}, 100.0, 49000.0) == Verdict::Halted);
    return 0;
}
