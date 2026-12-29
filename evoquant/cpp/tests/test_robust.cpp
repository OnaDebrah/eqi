#include "evoquant/strategies/robust.hpp"

#include <cassert>
#include <cmath>
#include <vector>

int main() {
    using namespace evoquant;
    const auto p = project_simplex(std::vector<double>{-1.0, 0.2, 3.0, 0.5});
    assert(std::abs(p[0]) < 1e-15);
    assert(std::abs(p[1]) < 1e-15);
    assert(std::abs(p[2] - 1.0) < 1e-15);
    assert(std::abs(p[3]) < 1e-15);

    const std::vector<double> mu{0.06, 0.03, 0.08};
    const std::vector<double> cov{0.04, 0.006, 0.004,
                                  0.006, 0.01, 0.002,
                                  0.004, 0.002, 0.09};
    const auto w = nominal_weights(mu, cov, 2.0);
    assert(std::abs(w[0] - 0.2013769363166948) < 1e-12);
    assert(std::abs(w[1] - 0.7478485370051644) < 1e-12);
    assert(std::abs(w[2] - 0.05077452667814086) < 1e-12);

    double total = 0.0;
    for (double value : w) total += value;
    assert(std::abs(total - 1.0) < 1e-12);
    assert(std::abs(worst_case_return(w, mu, 0.0) -
                    (w[0] * mu[0] + w[1] * mu[1] + w[2] * mu[2])) < 1e-15);
    assert(worst_case_return(w, mu, 0.1) < worst_case_return(w, mu, 0.0));

    bool threw = false;
    try { project_simplex(std::vector<double>{}); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    return 0;
}
