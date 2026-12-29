#pragma once
#include <cmath>
#include <numbers>
#include <algorithm>
#include <stdexcept>
namespace evoquant {
inline double normal_price(double f,double k,double v,double t,double r=0,bool put=false){
 if(!std::isfinite(f)||!std::isfinite(k)||!std::isfinite(v)||!std::isfinite(t)||!std::isfinite(r)||v<0||t<0) throw std::invalid_argument("normal parameters");
 double m=put?k-f:f-k,a=v*std::sqrt(t); if(a==0) return std::exp(-r*t)*std::max(m,0.0);
 double d=m/a; return std::exp(-r*t)*std::max(0.0,m*0.5*std::erfc(-d/std::sqrt(2.0))+a*std::exp(-d*d/2)/std::sqrt(2*std::numbers::pi));
}
}
