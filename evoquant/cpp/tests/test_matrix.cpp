#include "evoquant/statistics/matrix.hpp"
#include <cassert>
int main(){auto l=evoquant::cholesky({4,2,2,3},2);assert(l[0]==2 && l[1]==0 && l[2]==1 && std::abs(l[3]-std::sqrt(2.))<1e-14); bool rejected=false;try{evoquant::cholesky({1,2,2,1},2);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);}
