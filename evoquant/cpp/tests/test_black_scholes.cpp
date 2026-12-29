#include "evoquant/statistics/black_scholes.hpp"
#include <iostream>
int main() {
    double c=evoquant::bsm_price(100,100,.2,1,.05);
    double p=evoquant::bsm_price(100,100,.2,1,.05,0,true);
    if(std::abs(c-10.450583572185565)>1e-11) return 1;
    if(std::abs(c-p-100+100*std::exp(-.05))>1e-11) return 2;
    if(evoquant::bsm_price(90,100,.2,0,0,0,true)!=10.) return 3;
    try{evoquant::bsm_price(-1,100,.2,1);return 4;}
    catch(const std::invalid_argument&){}
    std::cout<<"BSM analytic and parity fixtures pass\n";
}
