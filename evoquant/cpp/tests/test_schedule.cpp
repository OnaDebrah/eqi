#include "evoquant/execution/schedule.hpp"

#include <cassert>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace {
bool near(double a, double b, double tol = 1e-9) {
    return std::abs(a - b) <= tol * std::max(1.0, std::abs(b));
}
}  // namespace

int main() {
    using namespace evoquant::execution;

    // --- fixtures taken from the Python reference ------------------------- //
    const AlmgrenChriss p(1e6, 5.0, 20, 2.0, 1e-6, 1e-7, 1e-6);
    assert(near(p.tau(), 0.25));
    assert(near(p.eta_effective(), 1e-6 - 0.5 * 1e-7 * 0.25));
    assert(near(p.kappa(), 1.9919710840, 1e-8));

    const auto x = p.optimal();
    assert(near(p.expected_cost(x), 1013701.4156801387, 1e-10));
    assert(near(p.variance(x), 585688746666.270386, 1e-10));
    assert(near(p.objective(x), 1599390.1623464092, 1e-10));
    assert(near(x[1], 607749.325988, 1e-9));
    assert(near(x[10], 6874.234628, 1e-8));
    assert(near(x[19], 49.039643, 1e-6));

    const auto tw = p.twap();
    assert(near(p.expected_cost(tw), 247500.0, 1e-12));
    assert(near(p.variance(tw), 6175000000000.0, 1e-12));

    // The analytic hyperbolic schedule reproduces the numeric solution.
    const auto ana = p.optimal_analytic();
    double worst = 0.0;
    for (std::size_t k = 0; k < x.size(); ++k)
        worst = std::max(worst, std::abs(x[k] - ana[k]));
    assert(worst < 1e-6 * p.quantity());

    // Monotone inventory, complete liquidation, and the cost/risk trade-off.
    for (std::size_t k = 1; k < x.size(); ++k) assert(x[k] <= x[k - 1]);
    assert(near(x.front(), 1e6) && near(x.back(), 0.0, 1e-6));
    assert(p.expected_cost(tw) < p.expected_cost(x));   // front-loading costs
    assert(p.variance(tw) > p.variance(x));             // but lowers risk

    // Risk-neutral degenerate cases.
    const AlmgrenChriss neutral(1e6, 5.0, 20, 2.0, 1e-6, 1e-7, 0.0);
    const auto nt = neutral.optimal();
    const auto ntw = neutral.twap();
    worst = 0.0;
    for (std::size_t k = 0; k < nt.size(); ++k)
        worst = std::max(worst, std::abs(nt[k] - ntw[k]));
    assert(worst < 1e-6 * neutral.quantity());

    // A one-interval problem is a block trade.
    const AlmgrenChriss block(1e6, 5.0, 1, 2.0, 1e-6);
    const auto b = block.optimal();
    assert(b.size() == 2 && near(b[0], 1e6) && near(b[1], 0.0));

    // Urgency front-loads and raises the expected cost.
    const auto calm = p.optimal(0.0);
    const auto urgent = p.optimal(0.002);
    assert(urgent[1] < calm[1]);

    // --- failure behaviour ------------------------------------------------ //
    bool threw = false;
    try { AlmgrenChriss bad(0.0, 5.0, 10, 2.0, 1e-6); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    threw = false;
    try { AlmgrenChriss bad(1e6, 5.0, 10, 2.0, 1e-6, 2.5e-5); }  // eta_eff <= 0
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    threw = false;
    try { p.optimal(-1.0); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    threw = false;
    try { std::vector<double> short_path{1.0, 0.0}; p.variance(short_path); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    return 0;
}
