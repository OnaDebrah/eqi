#include "evoquant/strategies/carry_event.hpp"
#include <cassert>
#include <iostream>
#include <iomanip>
int main(){
 assert(std::abs(evoquant::fx_excess(1.1,1.1,.02,.06)-.04)<1e-14);
 const double f=1.1*1.02/1.06;
 assert(std::abs(evoquant::fx_excess(1.1,f,.02,.06))<1e-14);
 std::vector<double> r{.01,-.02,.03,.04,-.01}; std::vector<int> e{1,3};
 auto c=evoquant::event_car(r,e,1,1); assert(std::abs(c[0]-.02)<1e-14);assert(std::abs(c[1]-.06)<1e-14);
 bool bad=false;try{std::vector<int> a{0};evoquant::event_car(r,a,1,1);}catch(const std::invalid_argument&){bad=true;}assert(bad);
 std::cout<<std::setprecision(17);for(double s:{1.1,1.05,1.})std::cout<<s<<","<<evoquant::fx_excess(1.1,s,.02,.06)<<"\n";
}
