#include "evoquant/statistics/numerical.hpp"
#include <cassert>
int main(){double y=1;for(int i=0;i<100;++i)y=evoquant::rk4([](double,double y){return -y;},y,i*.01,.01);assert(std::abs(y-std::exp(-1.))<1e-9);}
