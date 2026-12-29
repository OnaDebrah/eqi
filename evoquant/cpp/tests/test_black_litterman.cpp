#include "evoquant/statistics/black_litterman.hpp"
#include <iostream>
int main() {
    auto m=evoquant::diagonal_one_view({.04,.06},{.0004,.0009},{1,-1},.01,.0013);
    if (std::abs(m[0]-.0446153846153846)>1e-14 ||
        std::abs(m[1]-.0496153846153846)>1e-14) return 1;
    auto scaled=evoquant::diagonal_one_view({.04,.06},{.0004,.0009},{2,-2},.02,.0052);
    for (int i=0;i<2;++i) if(std::abs(m[i]-scaled[i])>1e-14) return 2;
    try {
        evoquant::diagonal_one_view({.04},{.0004},{1},.01,0);
        return 3;
    } catch (const std::invalid_argument&) {}
    std::cout << "Black-Litterman fixtures pass\n";
}
