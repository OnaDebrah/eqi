#pragma once
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>
namespace evoquant {
inline std::vector<double> brownian_path(double s,double mu,double sigma,double t,int n,std::mt19937_64& rng){
 if(!std::isfinite(s)||!std::isfinite(mu)||!std::isfinite(sigma)||!std::isfinite(t)||sigma<0||t<0||n<1) throw std::invalid_argument("ABM parameters");
 std::normal_distribution<double> z; std::vector<double> p{s}; double dt=t/n;
 for(int i=0;i<n;++i) p.push_back(p.back()+mu*dt+sigma*std::sqrt(dt)*z(rng));
 return p;
}
}
