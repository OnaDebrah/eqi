#pragma once
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace evoquant {
// Inputs are diagonal factor and residual variances in squared return units.
inline std::pair<double,double> diagonal_factor_risk(
    const std::vector<double>& weights,
    const std::vector<std::vector<double>>& loadings,
    const std::vector<double>& factor_variance,
    const std::vector<double>& residual_variance) {
    if (weights.empty() || factor_variance.empty() ||
        weights.size()!=loadings.size() || weights.size()!=residual_variance.size())
        throw std::invalid_argument("incompatible dimensions");
    std::vector<double> exposure(factor_variance.size(),0);
    double residual=0, common=0;
    for (std::size_t i=0;i<weights.size();++i) {
        if (loadings[i].size()!=exposure.size() || !std::isfinite(weights[i]) ||
            !std::isfinite(residual_variance[i]) || residual_variance[i]<0)
            throw std::invalid_argument("invalid asset inputs");
        residual+=weights[i]*weights[i]*residual_variance[i];
        for (std::size_t j=0;j<exposure.size();++j) {
            if (!std::isfinite(loadings[i][j])) throw std::invalid_argument("invalid loading");
            exposure[j]+=weights[i]*loadings[i][j];
        }
    }
    for (std::size_t j=0;j<exposure.size();++j) {
        if (!std::isfinite(factor_variance[j]) || factor_variance[j]<0)
            throw std::invalid_argument("invalid factor variance");
        common+=exposure[j]*exposure[j]*factor_variance[j];
    }
    return {common,residual};
}
}
