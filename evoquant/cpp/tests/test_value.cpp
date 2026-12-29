#include "evoquant/strategies/value.hpp"
#include <cassert>
int main(){assert(std::abs(evoquant::residual_income(100,{12},{5},.1)-112/1.1)<1e-10); assert(std::abs(evoquant::reverse_growth(100,6,.09)-.03)<1e-10);assert(std::abs(evoquant::dcf({5,5},.1,0)-50)<1e-10); bool rejected=false;try{evoquant::dcf({5},.03,.03);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);}
