#pragma once
#include <vector>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <limits>
namespace evoquant {
struct GridPlan {std::vector<double> path; double objective;};
inline double threshold_trade(double mu,double a,double previous,double cost){
 if(!std::isfinite(mu)||!std::isfinite(a)||!std::isfinite(previous)||!std::isfinite(cost)||a<=0||cost<0)throw std::invalid_argument("invalid threshold inputs");
 const double g=mu-a*previous;return previous+std::copysign(std::max(std::abs(g)-cost,0.)/a,g);
}
inline GridPlan grid_plan(const std::vector<double>& f,double previous,const std::vector<double>& g,double a=.00144,double cost=.0005,double impact=.0002,double limit=.4,double terminal=0.){
 if(f.empty()||g.empty()||!std::isfinite(previous))throw std::invalid_argument("empty or invalid inputs");
 for(double x:{a,cost,impact,limit,terminal})if(!std::isfinite(x)||x<0)throw std::invalid_argument("invalid controls");
 for(double x:f)if(!std::isfinite(x))throw std::invalid_argument("invalid forecasts");
 for(std::size_t i=0;i<g.size();++i)if(!std::isfinite(g[i])||(i&&g[i]<=g[i-1]))throw std::invalid_argument("invalid grid");
 const std::size_t m=g.size();std::vector<double> v(m),next(m);std::vector<std::vector<std::size_t>> choices(f.size(),std::vector<std::size_t>(m));
 for(std::size_t i=0;i<m;++i)v[i]=-terminal*std::abs(g[i]);
 for(std::size_t k=f.size()-1;k>0;--k){
  for(std::size_t i=0;i<m;++i){double best=-std::numeric_limits<double>::infinity();std::size_t at=0;
   for(std::size_t j=0;j<m;++j){double d=g[j]-g[i];if(std::abs(d)>limit+1e-12)continue;double value=f[k]*g[j]-.5*a*g[j]*g[j]-cost*std::abs(d)-impact*d*d+v[j];if(value>best){best=value;at=j;}}
   next[i]=best;choices[k][i]=at;
  }v.swap(next);
 }
 double best=-std::numeric_limits<double>::infinity();std::size_t at=0;
 for(std::size_t j=0;j<m;++j){double d=g[j]-previous;if(std::abs(d)>limit+1e-12)continue;double value=f[0]*g[j]-.5*a*g[j]*g[j]-cost*std::abs(d)-impact*d*d+v[j];if(value>best){best=value;at=j;}}
 if(!std::isfinite(best))throw std::invalid_argument("infeasible initial trade");
 std::vector<double> path{g[at]};for(std::size_t k=1;k<f.size();++k){at=choices[k][at];path.push_back(g[at]);}return {path,best};
}
}
