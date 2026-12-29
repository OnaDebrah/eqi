#include "evoquant/pricing/bachelier.hpp"
#include "evoquant/stochastic/brownian_motion.hpp"
int main(){std::mt19937_64 rng(42); auto p=evoquant::brownian_path(1,2,0,2,2,rng); if(p.back()!=5) return 1; if(std::abs(evoquant::normal_price(100,100,20,1)-7.978845608)<1e-8 && std::abs(evoquant::normal_price(105,100,20,2,.03)-evoquant::normal_price(105,100,20,2,.03,true)-5*std::exp(-.06))<1e-10) return 0; return 2;}
