#pragma once
#include <cmath>
#include <stdexcept>
namespace evoquant {
inline double normal_tail(double z){return 0.5*std::erfc(z/std::sqrt(2.0));}
inline double gpd_quantile(double p,double scale,double shape){
 if(!std::isfinite(p)||!std::isfinite(scale)||!std::isfinite(shape)||p<=0||p>=1||scale<=0) throw std::invalid_argument("invalid inputs");
 double z=-std::log1p(-p); return shape==0?scale*z:scale*std::expm1(shape*z)/shape;
}
}
