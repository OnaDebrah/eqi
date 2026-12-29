#pragma once
#include <cmath>
#include <stdexcept>
#include <span>
#include <vector>
namespace evoquant {
inline double fx_excess(double s0,double s1,double ih,double iff,double h=1.) {
 for(double x:{s0,s1,ih,iff,h}) if(!std::isfinite(x)) throw std::invalid_argument("nonfinite");
 if(s0<=0 || s1<=0 || h<=0 || 1+ih*h<=0 || 1+iff*h<=0) throw std::invalid_argument("domain");
 return s1/s0*(1+iff*h)-(1+ih*h);
}
inline std::vector<double> event_car(std::span<const double> r,std::span<const int> events,int pre,int post) {
 if(pre<0 || post<0) throw std::invalid_argument("window");
 for(double x:r) if(!std::isfinite(x)) throw std::invalid_argument("nonfinite");
 std::vector<double> out;
 for(int e:events) {
  if(e<pre || e<0 || static_cast<std::size_t>(e)>=r.size() || static_cast<std::size_t>(post)>=r.size()-static_cast<std::size_t>(e)) throw std::invalid_argument("incomplete");
  double sum=0; for(int j=e-pre;j<=e+post;++j) sum+=r[j]; out.push_back(sum);
 }
 return out;
}
}
