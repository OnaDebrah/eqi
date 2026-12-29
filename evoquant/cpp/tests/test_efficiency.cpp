#include "evoquant/statistics/efficiency.hpp"
#include <cassert>
int main(){assert(std::abs(evoquant::variance_ratio({1,-1,1,-1,1,-1},2))<1e-12); assert(std::abs(evoquant::variance_ratio({1,2,3,4,5},2)-1.6666666666666667)<1e-12);}
