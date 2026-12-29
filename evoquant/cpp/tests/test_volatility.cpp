#include "evoquant/volatility.hpp"
#include <cassert>
#include <iomanip>
#include <iostream>
int main() {
    std::vector<double> e{.02,-.01,0.};
    auto h=evoquant::garch_filter(e,.000002,.08,.90,.0001);
    assert(std::abs(h[1]-.000124)<1e-15);
    assert(std::abs(h[2]-.0001216)<1e-15);
    assert(std::abs(h[3]-.00011144)<1e-15);
    bool rejected=false;
    try { evoquant::garch_filter(e,1.,.5,.5,1.); }
    catch (const std::invalid_argument&) { rejected=true; }
    assert(rejected);
    const double c=evoquant::merton_call_partial(100,100,1,.05,0,.2,0,0,0,0);
    assert(std::abs(c-10.450583572185565)<1e-11);
    std::cout<<std::setprecision(17);
    for (double t : {.25,1.,2.}) for (double k : {70.,80.,90.,100.,110.,120.,130.})
        std::cout<<t<<","<<k<<","<<evoquant::merton_call_partial(100,k,t,.03,.01,.15,.6,-.1,.2,80)<<"\n";
}
