#include "evoquant/portfolio/markowitz.hpp"
#include <cassert>
int main(){auto w=evoquant::minimum_variance({.04,.01,.01,.09},2);assert(std::abs(w[0]-8./11)<1e-12);auto t=evoquant::tangency({.04,.01,.01,.09},{.06,.12},.02);assert(std::abs(t[0]+t[1]-1)<1e-12);try{evoquant::minimum_variance({1,2,2,1},2);return 1;}catch(const std::invalid_argument&){} }
