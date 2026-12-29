#include "evoquant/core.hpp"
#include <cmath>
#include <stdexcept>
#include <algorithm>
namespace evoquant {
double portfolio_variance(std::span<const double> w, std::span<const double> c) {
 auto n=w.size(); if (!n || c.size()/n!=n || c.size()%n) throw std::invalid_argument("shape mismatch");
 double result=0;
 for(auto x:w) if(!std::isfinite(x)) throw std::invalid_argument("nonfinite weight");
 for(size_t i=0;i<n;++i) for(size_t j=0;j<n;++j){
  auto a=c[i*n+j], b=c[j*n+i];
  if(!std::isfinite(a)||!std::isfinite(b)||std::abs(a-b)>1e-12*std::max({1.0,std::abs(a),std::abs(b)})) throw std::invalid_argument("invalid covariance");
  result+=w[i]*a*w[j];
 } return result;
}
std::pair<double,double> abm_moments(double s0,double mu,double sigma,double t){
 if(!std::isfinite(s0)||!std::isfinite(mu)||!std::isfinite(sigma)||!std::isfinite(t)||sigma<0||t<0) throw std::invalid_argument("invalid ABM parameters");
 return {s0+mu*t,sigma*sigma*t};
}
}
