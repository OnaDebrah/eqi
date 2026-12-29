#include "evoquant/statistics/multifactor.hpp"
#include <limits>
#include <iostream>
int main() {
    auto x = evoquant::six_portfolio_factors({1,2,4,0,1,2});
    auto y = evoquant::six_portfolio_factors({8,9,11,7,8,9});
    if (std::abs(x.first-4./3)>1e-12 || std::abs(x.second-2.5)>1e-12 ||
        std::abs(y.first-x.first)>1e-12 || std::abs(y.second-x.second)>1e-12)
        return 1;
    try {
        evoquant::six_portfolio_factors({1,2,3,4,5,std::numeric_limits<double>::quiet_NaN()});
        return 2;
    } catch (const std::invalid_argument&) {}
    std::cout << "multifactor fixtures pass\n";
}
