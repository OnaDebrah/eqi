#pragma once
#include <cmath>
#include <stdexcept>
namespace evoquant {
inline double gbm_exact_step(double x,double mu,double sigma,double h,double dw) {
 if(h<0 || sigma<0) throw std::invalid_argument("invalid diffusion parameters");
 return x*std::exp((mu-sigma*sigma/2)*h+sigma*dw);
}
inline double gbm_milstein_step(double x,double mu,double sigma,double h,double dw) {
 if(h<0 || sigma<0) throw std::invalid_argument("invalid diffusion parameters");
 return x*(1+mu*h+sigma*dw+sigma*sigma*(dw*dw-h)/2);
}

inline double gbm_euler_step(double x, double mu, double sigma, double h, double dw) {
    if (h < 0 || sigma < 0) throw std::invalid_argument("invalid diffusion parameters");
    return x * (1 + mu*h + sigma*dw);
}

// z is a standard normal innovation in the exact conditional law.
inline double ou_exact_step(double x, double kappa, double mean, double sigma,
                            double h, double z) {
    if (kappa <= 0 || sigma < 0 || h < 0) throw std::invalid_argument("invalid OU parameters");
    const double variance_factor = -std::expm1(-2*kappa*h) / (2*kappa);
    return x + (mean-x)*(-std::expm1(-kappa*h)) + sigma*std::sqrt(variance_factor)*z;
}
}
