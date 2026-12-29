#pragma once
#include <vector>
#include <cmath>
#include <stdexcept>
namespace evoquant {
inline double dcf(const std::vector<double>& flows,double k,double g) {
 if(flows.empty() || !std::isfinite(k) || !std::isfinite(g) || k<=g || g<=-1) throw std::invalid_argument("invalid DCF");
 double v=0, discount=1;
 for(double f:flows){if(!std::isfinite(f)) throw std::invalid_argument("invalid flow"); discount/=1+k; v+=f*discount;}
 return v+flows.back()*(1+g)/(k-g)*discount;
}
inline double residual_income(double book,const std::vector<double>& earnings,const std::vector<double>& dividends,double rate,double terminal_residual=0) {
 if(earnings.empty() || earnings.size()!=dividends.size() || !std::isfinite(book) || !std::isfinite(rate) || rate<=-1 || !std::isfinite(terminal_residual)) throw std::invalid_argument("invalid inputs");
 double v=book, discount=1;
 for(size_t i=0;i<earnings.size();++i){
  if(!std::isfinite(earnings[i]) || !std::isfinite(dividends[i])) throw std::invalid_argument("invalid flows");
  discount/=1+rate; v+=(earnings[i]-rate*book)*discount; book+=earnings[i]-dividends[i];
 }
 return v+terminal_residual*discount;
}
inline double reverse_growth(double price,double flow,double rate){
 if(!std::isfinite(price)||!std::isfinite(flow)||!std::isfinite(rate)||price<=0||flow<=0||rate<=-1) throw std::invalid_argument("invalid inputs");
 double g=rate-flow/price; if(g<=-1) throw std::invalid_argument("inadmissible growth"); return g;
}
}
