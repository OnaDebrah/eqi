#include "evoquant/strategies/pairs.hpp"
#include <cassert>
int main(){using namespace evoquant; assert(pairs_signal(2.5,0)==-1); assert(pairs_signal(-2.5,0)==1); assert(pairs_signal(.2,-1)==0); assert(pairs_signal(4,-1)==0); assert(std::abs(ou_half_life(.5)-1)<1e-12);}
