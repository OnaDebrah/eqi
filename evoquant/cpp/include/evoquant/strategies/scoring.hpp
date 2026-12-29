#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace evoquant {
// Cross-sectional factor scoring (header-only, deterministic). Every function
// operates on one cross-section at a time; callers loop over months.

inline std::vector<double> winsorize(std::span<const double> x, double lower = 0.01,
                                     double upper = 0.99) {
    if (!(0.0 <= lower && lower < upper && upper <= 1.0))
        throw std::invalid_argument("winsorize: 0 <= lower < upper <= 1");
    if (x.empty()) throw std::invalid_argument("winsorize: empty cross-section");
    std::vector<double> sorted(x.begin(), x.end());
    std::sort(sorted.begin(), sorted.end());
    auto quantile = [&](double p) {
        const double pos = p * static_cast<double>(sorted.size() - 1);
        const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
        const std::size_t hi = std::min(lo + 1, sorted.size() - 1);
        const double w = pos - static_cast<double>(lo);
        return sorted[lo] * (1.0 - w) + sorted[hi] * w;
    };
    const double lo = quantile(lower), hi = quantile(upper);
    std::vector<double> out(x.begin(), x.end());
    for (double& value : out) value = std::min(std::max(value, lo), hi);
    return out;
}

inline std::vector<double> zscore(std::span<const double> x, double clip = 3.0) {
    if (!(clip > 0.0)) throw std::invalid_argument("zscore: positive clip");
    if (x.empty()) throw std::invalid_argument("zscore: empty cross-section");
    double mean = 0.0;
    for (double value : x) mean += value;
    mean /= static_cast<double>(x.size());
    double var = 0.0;
    for (double value : x) var += (value - mean) * (value - mean);
    var /= static_cast<double>(x.size());
    if (var <= 0.0) throw std::invalid_argument("zscore: zero variance");
    const double sd = std::sqrt(var);
    std::vector<double> out(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        double z = (x[i] - mean) / sd;
        out[i] = std::min(std::max(z, -clip), clip);
    }
    return out;
}

inline std::vector<double> sector_neutral(std::span<const double> scores,
                                          std::span<const int> sectors) {
    if (scores.size() != sectors.size() || scores.empty())
        throw std::invalid_argument("sector_neutral: matching non-empty inputs");
    std::vector<double> out(scores.begin(), scores.end());
    std::vector<int> groups(sectors.begin(), sectors.end());
    std::sort(groups.begin(), groups.end());
    groups.erase(std::unique(groups.begin(), groups.end()), groups.end());
    for (int group : groups) {
        double mean = 0.0;
        std::size_t count = 0;
        for (std::size_t i = 0; i < sectors.size(); ++i)
            if (sectors[i] == group) { mean += scores[i]; ++count; }
        mean /= static_cast<double>(count);
        for (std::size_t i = 0; i < sectors.size(); ++i)
            if (sectors[i] == group) out[i] = scores[i] - mean;
    }
    return out;
}
}  // namespace evoquant
