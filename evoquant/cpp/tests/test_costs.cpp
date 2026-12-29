#include "evoquant/execution/costs.hpp"

#include <cassert>
#include <cmath>
#include <stdexcept>

namespace {
constexpr double kTol = 1e-9;
bool near(double a, double b, double tol = kTol) {
    return std::abs(a - b) <= tol * std::max(1.0, std::abs(b));
}
}  // namespace

int main() {
    using namespace evoquant::execution;

    // --- power-law cost model: cross-language fixtures from Python ---------- //
    const PowerLawCost model(5.0, 0.5, 0.5);
    assert(near(model.cost_bp(0.0, 150.0), 5.0));
    assert(near(model.cost_bp(0.05, 150.0), 21.77050983124842));
    assert(near(model.cost_currency(1e5, 100.0, 5e6, 150.0),
                15606.601717798214));
    // Square-root scaling: quadrupling participation doubles the impact.
    const double base = model.cost_bp(0.04, 200.0) - model.c_bp;
    const double quad = model.cost_bp(0.16, 200.0) - model.c_bp;
    assert(near(quad / base, 2.0));

    // --- implementation shortfall: hand-computed case ---------------------- //
    const Shortfall s("buy", 100.0, 100.1, 100.6, 10000.0, {{100.2, 6000.0}},
                      25.0);
    assert(near(s.delay_cost(), 1000.0));
    assert(near(s.execution_cost(), 600.0));
    assert(near(s.opportunity_cost(), 2000.0));
    assert(near(s.fixed_cost(), 25.0));
    assert(near(s.total(), 3625.0));
    assert(near(s.reconcile(), 0.0));
    assert(near(s.total_bp(), 36.25));
    assert(near(s.average_price(), 100.2));
    assert(near(s.executed(), 6000.0) && near(s.unfilled(), 4000.0));

    // A sell is costly when prices fall.
    const Shortfall t("sell", 100.0, 99.9, 99.4, 10000.0, {{99.8, 10000.0}},
                      10.0);
    assert(near(t.total(), 2010.0));
    assert(near(t.reconcile(), 0.0));

    // The identity closes on a partially filled order with several fills.
    const Shortfall multi("buy", 50.0, 50.25, 50.75, 3000.0,
                          {{50.3, 1000.0}, {50.4, 900.0}}, 7.5);
    assert(near(multi.reconcile(), 0.0));

    // --- capacity ---------------------------------------------------------- //
    const PowerLawCost cap_model(10.0, 0.5, 0.5);
    const CapacityResult r =
        capacity_aum(cap_model, 400.0, 10.0, 252.0, 1.0, 5e8, 150.0);
    assert(r.binding == "alpha");
    assert(near(r.capacity, 2.016e9));
    assert(near(r.participation, 0.16));
    // Net alpha is zero at the capacity.
    const double net =
        400.0 - cap_model.annual_cost_bp(r.capacity, 10.0, 252.0, 1.0, 5e8, 150.0);
    assert(std::abs(net) < 1e-6);

    // Low turnover: the participation cap binds and net alpha stays positive.
    const CapacityResult r2 =
        capacity_aum(cap_model, 400.0, 1.0, 252.0, 1.0, 5e8, 150.0, 0.25);
    assert(r2.binding == "participation_cap");
    assert(near(r2.capacity, 3.15e10));
    assert(r2.participation == 0.25);

    // --- failure behaviour ------------------------------------------------- //
    bool threw = false;
    try { PowerLawCost bad(-1.0, 0.5); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    threw = false;
    try { Shortfall bad("hold", 1.0, 1.0, 1.0, 1.0); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    threw = false;
    try { capacity_aum(cap_model, 400.0, 0.0, 252.0, 1.0, 5e8, 150.0); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    threw = false;
    try { model.cost_bp(-0.1, 100.0); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    return 0;
}
