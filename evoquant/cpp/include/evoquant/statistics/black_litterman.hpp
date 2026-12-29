#pragma once
#include <vector>
#include <cmath>
#include <stdexcept>
#include <utility>
namespace evoquant {
// One noisy view and diagonal prior uncertainty; returns posterior mean only.
// Inputs use matching return units. No allocation or predictive covariance.
inline std::vector<double> diagonal_one_view(
    const std::vector<double>& pi, const std::vector<double>& variance,
    const std::vector<double>& p, double q, double omega) {
    if (pi.empty() || variance.size()!=pi.size() || p.size()!=pi.size() ||
        !std::isfinite(q) || !std::isfinite(omega) || omega<=0)
        throw std::invalid_argument("invalid view dimensions or uncertainty");
    double innovation=q, denominator=omega;
    for (std::size_t i=0;i<pi.size();++i) {
        if (!std::isfinite(pi[i]) || !std::isfinite(p[i]) ||
            !std::isfinite(variance[i]) || variance[i]<=0)
            throw std::invalid_argument("invalid prior or view");
        innovation-=p[i]*pi[i];
        denominator+=p[i]*p[i]*variance[i];
    }
    auto mean=pi;
    for (std::size_t i=0;i<pi.size();++i)
        mean[i]+=variance[i]*p[i]*innovation/denominator;
    return mean;
}
}
