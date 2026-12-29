#pragma once
#include <cmath>
#include <stdexcept>
namespace evoquant {
inline double prospect_value(double x,double alpha=.88,double beta=.88,double loss=2.25){
 if(!std::isfinite(x)||!(alpha>0&&alpha<=1&&beta>0&&beta<=1&&loss>0&&std::isfinite(loss))) throw std::invalid_argument("invalid prospect parameters");
 return x>=0?std::pow(x,alpha):-loss*std::pow(-x,beta);
}
inline double probability_weight(double p,double gamma=.7){
 if(!(p>=0&&p<=1&&gamma>0&&std::isfinite(gamma))) throw std::invalid_argument("invalid probability parameters");
 return p==0?0:std::exp(-std::pow(-std::log(p),gamma));
}
}
