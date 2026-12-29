#pragma once
#include <cmath>
#include <span>
#include <stdexcept>
#include <vector>
namespace evoquant {
// h[t] forecasts residual[t]; the final element forecasts the next period.
inline std::vector<double> garch_filter(std::span<const double> e,
    double omega, double alpha, double beta, double h0) {
    for (double x : {omega,alpha,beta,h0})
        if (!std::isfinite(x)) throw std::invalid_argument("nonfinite parameter");
    if (omega<=0 || alpha<0 || beta<0 || alpha+beta>=1 || h0<=0)
        throw std::invalid_argument("invalid stationary variance model");
    std::vector<double> h(e.size()+1); h[0]=h0;
    for (std::size_t t=0;t<e.size();++t) {
        if (!std::isfinite(e[t])) throw std::invalid_argument("nonfinite residual");
        h[t+1]=omega+alpha*e[t]*e[t]+beta*h[t];
        if (!std::isfinite(h[t+1])) throw std::overflow_error("variance overflow");
    }
    return h;
}
inline double normal_cdf(double x) { return .5*std::erfc(-x/std::sqrt(2.)); }
// Fixed finite Poisson sum: caller must establish truncation accuracy.
inline double merton_call_partial(double s,double k,double t,double r,double q,
    double sigma,double intensity,double m,double delta,int nmax) {
    for (double x : {s,k,t,r,q,sigma,intensity,m,delta})
        if (!std::isfinite(x)) throw std::invalid_argument("nonfinite input");
    if (s<=0 || k<=0 || t<=0 || sigma<0 || intensity<0 || delta<0 || nmax<0)
        throw std::invalid_argument("invalid contract or jump specification");
    const double a=std::exp(m+delta*delta/2), mean=intensity*t;
    // Recurrence from p0 is an educational domain restriction, not a large-lambda engine.
    if (mean>100) throw std::invalid_argument("Poisson mean exceeds teaching domain");
    double p=std::exp(-mean), sum=0;
    for (int n=0;n<=nmax;++n) {
        const double v=sigma*sigma*t+n*delta*delta;
        const double mu=std::log(s)+(r-q-intensity*(a-1)-sigma*sigma/2)*t+n*m;
        const double expected=std::exp(mu+v/2);
        double conditional=std::fmax(expected-k,0.);
        if (v>0) {
            const double root=std::sqrt(v), d2=(mu-std::log(k))/root;
            conditional=expected*normal_cdf(d2+root)-k*normal_cdf(d2);
        }
        sum+=p*conditional;
        p*=mean/(n+1.);
    }
    const double result=std::exp(-r*t)*sum;
    if (!std::isfinite(result)) throw std::overflow_error("price overflow");
    return result;
}
}
