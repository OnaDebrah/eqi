#pragma once
#include <cmath>
#include <stdexcept>
namespace evoquant {
template<class F> double rk4(F f,double y,double t,double h){
 if(!(h>0)) throw std::invalid_argument("step");
 double a=f(t,y),b=f(t+h/2,y+h*a/2),c=f(t+h/2,y+h*b/2),d=f(t+h,y+h*c);
 return y+h*(a+2*b+2*c+d)/6;
}
}
