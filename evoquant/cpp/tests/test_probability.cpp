#include "evoquant/statistics/probability.hpp"
#include <cassert>
int main(){assert(evoquant::normal_tail(10)>0);assert(std::abs(evoquant::normal_tail(0)-.5)<1e-14);assert(std::abs(evoquant::gpd_quantile(.9,2,0)-2*std::log(10.))<1e-12);}
