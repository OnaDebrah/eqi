#include "evoquant/core.hpp"
#include <array>
#include <cmath>
#include <stdexcept>
int main(){
 std::array<double,2> w{.5,.5}; std::array<double,4> c{.04,.01,.01,.09};
 if(std::abs(evoquant::portfolio_variance(w,c)-.0375)>1e-12) return 1;
 auto [m,v]=evoquant::abm_moments(100,2,3,4); if(m!=108||v!=36) return 2;
 try {evoquant::abm_moments(100,2,-3,4); return 3;} catch(const std::invalid_argument&){}
 return 0;
}
