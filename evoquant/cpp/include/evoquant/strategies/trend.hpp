#pragma once
#include <vector>
#include <deque>
#include <cmath>
#include <stdexcept>
#include <limits>
namespace evoquant {
inline std::vector<int> breakout_stream(const std::vector<double>& p, std::size_t n) {
 if (!n || p.empty()) throw std::invalid_argument("window/prices");
 std::deque<std::size_t> hi,lo; std::vector<int> s(p.size());
 for(std::size_t i=0;i<p.size();++i){
  if(!std::isfinite(p[i]) || p[i]<=0) throw std::invalid_argument("price");
  if(i>=n){while(!hi.empty() && hi.front()<i-n) hi.pop_front(); while(!lo.empty() && lo.front()<i-n) lo.pop_front(); s[i]=p[i]>p[hi.front()]?1:p[i]<p[lo.front()]?0:s[i-1];}
  while(!hi.empty() && p[hi.back()]<=p[i]) hi.pop_back();
  while(!lo.empty() && p[lo.back()]>=p[i]) lo.pop_back();
  hi.push_back(i);lo.push_back(i);
 } return s;
}

inline std::vector<double> regression_signal(const std::vector<double>& p,
                                             std::size_t n) {
    if (n < 3) throw std::invalid_argument("regression window >= 3");
    std::vector<double> out(p.size(), std::numeric_limits<double>::quiet_NaN());
    if (p.size() < n) return out;
    const double mean_x = (static_cast<double>(n) - 1.0) / 2.0;
    double sxx = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double dx = static_cast<double>(i) - mean_x;
        sxx += dx * dx;
    }
    for (std::size_t end = n - 1; end < p.size(); ++end) {
        double mean_y = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            if (!(p[end - n + 1 + i] > 0.0) || !std::isfinite(p[end - n + 1 + i]))
                throw std::invalid_argument("positive finite prices required");
            mean_y += std::log(p[end - n + 1 + i]);
        }
        mean_y /= static_cast<double>(n);
        double sxy = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double dx = static_cast<double>(i) - mean_x;
            sxy += dx * (std::log(p[end - n + 1 + i]) - mean_y);
        }
        out[end] = (sxy > 0.0) ? 1.0 : -1.0;
    }
    return out;
}

inline std::vector<double> vol_target_weights(const std::vector<double>& signal,
                                              const std::vector<double>& sigma,
                                              double target = 0.10,
                                              double max_leverage = 3.0) {
    if (signal.size() != sigma.size() || signal.empty())
        throw std::invalid_argument("matching non-empty signal and volatility");
    if (!(target > 0.0) || !(max_leverage > 0.0))
        throw std::invalid_argument("positive target and leverage cap");
    std::vector<double> out(signal.size(), 0.0);
    for (std::size_t i = 0; i < signal.size(); ++i) {
        const double s = signal[i], v = sigma[i];
        if (!std::isfinite(s) || !std::isfinite(v) || !(v > 0.0)) continue;
        double w = s * target / v;
        if (w > max_leverage) w = max_leverage;
        if (w < -max_leverage) w = -max_leverage;
        out[i] = w;
    }
    return out;
}
}
