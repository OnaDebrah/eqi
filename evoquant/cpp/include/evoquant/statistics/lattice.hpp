#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
namespace evoquant {
// Scalar vanilla CRR/grouped-half-step trinomial; continuous yield, annual time.
// O(N^2) time, O(N) working memory. American exercises on all grid dates.
inline double lattice_price(double s,double k,double vol,double t,double r=0.,
 double q=0.,int n=200,bool put=false,bool american=false,bool trinomial=false) {
 if(!std::isfinite(s)||!std::isfinite(k)||!std::isfinite(vol)||!std::isfinite(t)||
    !std::isfinite(r)||!std::isfinite(q)||s<=0||k<=0||vol<0||t<0||n<1)
  throw std::invalid_argument("invalid lattice contract");
 auto payoff=[=](double x){return std::max(put?k-x:x-k,0.);};
 if(t==0)return payoff(s);
 double dt=t/n;
 if(vol==0){
  double best=std::exp(-r*t)*payoff(s*std::exp((r-q)*t));
  if(american)for(int i=0;i<n;++i)
   best=std::max(best,std::exp(-r*i*dt)*payoff(s*std::exp((r-q)*i*dt)));
  if(!std::isfinite(best))throw std::overflow_error("deterministic price overflow");
  return best;
 }
 double h=trinomial?dt/2:dt,x=vol*std::sqrt(h),carry=(r-q)*h;
 if(!(carry>-x&&carry<x))throw std::invalid_argument("refine no-arbitrage grid");
 double p=std::expm1(carry+x)/std::expm1(2*x);
 if(!std::isfinite(p)||p<=0||p>=1)throw std::invalid_argument("unrepresentable probability");
 double dx=vol*std::sqrt(trinomial?2*dt:dt),disc=std::exp(-r*dt);
 if(std::abs(std::log(s))+n*dx>700||std::abs(r*t)>700)
  throw std::invalid_argument("exponential grid range");
 int width=trinomial?2*n+1:n+1;
 std::vector<double> v(width);
 for(int j=0;j<width;++j)v[j]=payoff(s*std::exp((trinomial?j-n:2*j-n)*dx));
 for(int i=n-1;i>=0;--i){
  int size=trinomial?2*i+1:i+1;
  for(int j=0;j<size;++j){
   double cont=disc*(trinomial?((1-p)*(1-p)*v[j]+2*p*(1-p)*v[j+1]+p*p*v[j+2]):
                               ((1-p)*v[j]+p*v[j+1]));
   double intrinsic=payoff(s*std::exp((trinomial?j-i:2*j-i)*dx));
   v[j]=american?std::max(cont,intrinsic):cont;
  }
 }
 if(!std::isfinite(v[0]))throw std::overflow_error("nonfinite lattice price");
 return v[0];
}
}
