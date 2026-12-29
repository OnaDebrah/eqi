#pragma once
#include "bachelier.hpp"
namespace evoquant {
inline double normal_implied_vol(double f,double k,double p,double t,double r=0,bool put=false){
 if(!std::isfinite(p)||!std::isfinite(t)||t<=0) throw std::invalid_argument("premium or maturity");
 double floor=normal_price(f,k,0,t,r,put);
 if(p<floor) throw std::invalid_argument("below intrinsic");
 if(p==floor) return 0;
 double lo=0,hi=std::max(1.,std::abs(f-k)/std::sqrt(t));
 while(normal_price(f,k,hi,t,r,put)<p){hi*=2;if(!std::isfinite(hi))throw std::invalid_argument("bracket");}
 for(int i=0;i<100;++i){double m=lo+(hi-lo)/2;if(normal_price(f,k,m,t,r,put)<p)lo=m;else hi=m;}
 return lo+(hi-lo)/2;
}
inline double normal_bridge_crossing(double x,double y,double b,double v,double dt){
 if(!std::isfinite(x)||!std::isfinite(y)||!std::isfinite(b)||!std::isfinite(v)||!std::isfinite(dt)||v<0||dt<=0)throw std::invalid_argument("bridge");
 if(std::max(x,y)>=b)return 1;
 if(v==0)return 0;
 return std::exp(-2*(b-x)*(b-y)/(v*v*dt));
}
}
