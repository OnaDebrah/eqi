#pragma once
#include <cmath>
#include <stdexcept>
namespace evoquant {
inline double bsm_cdf(double x) { return .5*std::erfc(-x/std::sqrt(2.)); }
inline double bsm_price(double s,double k,double vol,double t,double r=0.,double q=0.,bool put=false) {
    if(!std::isfinite(s)||!std::isfinite(k)||!std::isfinite(vol)||!std::isfinite(t)||
       !std::isfinite(r)||!std::isfinite(q)||s<=0||k<=0||vol<0||t<0)
        throw std::invalid_argument("invalid BSM input");
    double a=s*std::exp(-q*t),b=k*std::exp(-r*t);
    if(t==0||vol==0) return std::fmax(put?b-a:a-b,0.);
    double v=vol*std::sqrt(t),d1=(std::log(s/k)+(r-q)*t)/v+v/2,d2=d1-v;
    double call=std::fmax(a*bsm_cdf(d1)-b*bsm_cdf(d2),0.);
    double p=std::fmax(b*bsm_cdf(-d2)-a*bsm_cdf(-d1),0.);
    return put?(a<=b?call+b-a:p):(a<=b?call:p+a-b);
}
}
