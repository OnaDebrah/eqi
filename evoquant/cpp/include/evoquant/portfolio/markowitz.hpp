#pragma once
#include <vector>
#include <cmath>
#include <stdexcept>
#include <numeric>
namespace evoquant {
// Small dense SPD reference solver, row-major covariance.
inline std::vector<double> spd_solve(const std::vector<double>& s, std::vector<double> b) {
 const auto n=b.size(); if(!n || s.size()!=n*n) throw std::invalid_argument("shape");
 std::vector<double> l(n*n);
 for(size_t i=0;i<n;++i){
  if(!std::isfinite(b[i])) throw std::invalid_argument("rhs");
  for(size_t j=0;j<=i;++j){
   double v=s[i*n+j]; if(!std::isfinite(v)||!std::isfinite(s[j*n+i])||std::abs(v-s[j*n+i])>1e-12+1e-10*std::abs(v)) throw std::invalid_argument("symmetry");
   for(size_t k=0;k<j;++k) v-=l[i*n+k]*l[j*n+k];
   if(i==j){if(!(v>0)) throw std::invalid_argument("not SPD"); l[i*n+j]=std::sqrt(v);} else l[i*n+j]=v/l[j*n+j];
  }
 }
 for(size_t i=0;i<n;++i){for(size_t j=0;j<i;++j)b[i]-=l[i*n+j]*b[j];b[i]/=l[i*n+i];}
 for(size_t i=n;i-->0;){for(size_t j=i+1;j<n;++j)b[i]-=l[j*n+i]*b[j];b[i]/=l[i*n+i];}
 return b;
}
inline std::vector<double> minimum_variance(const std::vector<double>& s, size_t n){
 auto w=spd_solve(s,std::vector<double>(n,1)); double z=std::accumulate(w.begin(),w.end(),0.); for(auto& x:w)x/=z; return w;
}
inline std::vector<double> tangency(const std::vector<double>& s,std::vector<double> mu,double rf=0){
 for(auto& x:mu)x-=rf; auto w=spd_solve(s,mu); double z=std::accumulate(w.begin(),w.end(),0.); if(!(z>1e-12))throw std::invalid_argument("normalization"); for(auto& x:w)x/=z; return w;
}
}
