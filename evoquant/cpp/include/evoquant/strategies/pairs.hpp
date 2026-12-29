#pragma once
#include <cmath>
#include <stdexcept>
namespace evoquant {
inline int pairs_signal(double z,int p,double entry=2,double exit=.5,double stop=4){
 if(!std::isfinite(z)||p<-1||p>1||!(0<=exit&&exit<entry&&entry<stop)) throw std::invalid_argument("signal");
 if(p) return std::abs(z)>=stop||p*z>=-exit?0:p;
 return z>=entry&&z<stop?-1:z<=-entry&&z>-stop?1:0;
}
inline double ou_half_life(double phi,double dt=1){
 if(!(phi>0&&phi<1&&dt>0)) throw std::invalid_argument("OU");
 return -dt*std::log(2.)/std::log(phi);
}
}
