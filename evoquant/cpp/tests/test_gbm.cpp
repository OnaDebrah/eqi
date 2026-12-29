#include "evoquant/statistics/gbm.hpp"
#include <iostream>
int main() {
    if(std::abs(evoquant::gbm_log_step(0,.08,.2,.25,-1)-(-.085))>1e-14) return 1;
    if(std::abs(evoquant::gbm_lower_bridge(.1,.2,0,.2,1)-std::exp(-1.))>1e-14) return 2;
    if(evoquant::gbm_lower_bridge(.1,-.1,0,.2,1)!=1.) return 3;
    if(evoquant::gbm_lower_bridge(.1,.2,0,0,1)!=0.) return 4;
    try { evoquant::gbm_log_step(0,.08,-.2,1,0); return 5; }
    catch (const std::invalid_argument&) {}
    std::cout << "GBM log and bridge fixtures pass\n";
}
