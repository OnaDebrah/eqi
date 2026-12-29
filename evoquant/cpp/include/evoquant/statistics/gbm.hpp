#pragma once
#include <cmath>
#include <stdexcept>
namespace evoquant {
inline double gbm_log_step(double log_price,double mu,double sigma,double dt,double z) {
    if (!std::isfinite(log_price)||!std::isfinite(mu)||!std::isfinite(sigma)||
        !std::isfinite(dt)||!std::isfinite(z)||sigma<0||dt<0)
        throw std::invalid_argument("invalid GBM step");
    return log_price+(mu-.5*sigma*sigma)*dt+sigma*std::sqrt(dt)*z;
}
inline double gbm_lower_bridge(double x,double y,double barrier,double sigma,double dt) {
    if (!std::isfinite(x)||!std::isfinite(y)||!std::isfinite(barrier)||
        !std::isfinite(sigma)||!std::isfinite(dt)||sigma<0||dt<=0)
        throw std::invalid_argument("invalid bridge");
    if (x<=barrier || y<=barrier) return 1.;
    if (sigma==0) return 0.;
    return std::exp(-2*(x-barrier)*(y-barrier)/(sigma*sigma*dt));
}
}
