#pragma once
#include <vector>
#include <cmath>
#include <numeric>
#include <stdexcept>
namespace evoquant {
inline double variance_ratio(const std::vector<double>& x, std::size_t q) {
 const auto n=x.size(); if(q<2 || q>=n) throw std::invalid_argument("horizon");
 for(double v:x) if(!std::isfinite(v)) throw std::invalid_argument("nonfinite");
 double mean=std::accumulate(x.begin(),x.end(),0.0)/n, ss=0, sum=0, agg=0;
 for(std::size_t i=0;i<n;++i){double u=x[i]-mean; ss+=u*u; sum+=u; if(i>=q) sum-=x[i-q]-mean; if(i+1>=q) agg+=sum*sum;}
 if(ss<=0) throw std::invalid_argument("constant");
 return (agg/(q*(n-q+1)*(1.0-double(q)/n)))/(ss/(n-1));
}
}
