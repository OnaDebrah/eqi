#include "evoquant/portfolio/multiperiod.hpp"
#include <cassert>
#include <iostream>
#include <iomanip>
int main(){
 assert(std::abs(evoquant::threshold_trade(.001,.002,.2,.0002)-.4)<1e-14);
 std::vector<double> grid;for(int i=0;i<=20;++i)grid.push_back(-1.+i*.1);
 for(double terminal:{0.,.003}){auto p=evoquant::grid_plan({.004,.003,-.002},0,grid,.00144,.0005,.0002,.4,terminal);std::cout<<std::setprecision(17)<<terminal<<","<<p.objective;double prev=0;for(double w:p.path){assert(std::abs(w-prev)<=.4+1e-12);prev=w;std::cout<<","<<w;}std::cout<<"\n";}
 bool bad=false;try{evoquant::grid_plan({0.},3,grid);}catch(const std::invalid_argument&){bad=true;}assert(bad);
}
