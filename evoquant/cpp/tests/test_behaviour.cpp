#include "evoquant/strategies/behaviour.hpp"
#include <cassert>
int main(){assert(evoquant::prospect_value(-4,.5,.5,2)==-4); assert(evoquant::prospect_value(4,.5,.5,2)==2); assert(std::abs(evoquant::probability_weight(.2,1)-.2)<1e-14); assert(evoquant::probability_weight(0)==0); assert(evoquant::probability_weight(1)==1);}
