#pragma once
#include <vector>
#include <cmath>
#include <stdexcept>
namespace evoquant {
inline std::vector<double> cholesky(const std::vector<double>& a, std::size_t n) {
 if (!n || a.size()/n!=n || a.size()%n) throw std::invalid_argument("shape");
 std::vector<double> l(a.size(),0.0);
 for(std::size_t i=0;i<n;++i) for(std::size_t j=0;j<n;++j)
  if(!std::isfinite(a[i*n+j]) || a[i*n+j]!=a[j*n+i]) throw std::invalid_argument("symmetry");
 for(std::size_t i=0;i<n;++i) for(std::size_t j=0;j<=i;++j){
  double v=a[i*n+j]; for(std::size_t k=0;k<j;++k) v-=l[i*n+k]*l[j*n+k];
  if(i==j){if(!(v>0) || !std::isfinite(v)) throw std::invalid_argument("pivot"); l[i*n+j]=std::sqrt(v);}
  else l[i*n+j]=v/l[j*n+j];
 }
 return l;
}
}
