#include "evoquant/pricing/normal_numerics.hpp"
#include <cassert>
int main(){using namespace evoquant; assert(std::abs(normal_implied_vol(100,105,normal_price(100,105,20,1),1)-20)<1e-10); assert(std::abs(normal_bridge_crossing(0,0,1,1,1)-std::exp(-2))<1e-14);}
