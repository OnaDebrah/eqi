#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <vector>

namespace evoquant {
inline std::vector<double> simplex_projection(std::vector<double> values) {
    if (values.empty()) throw std::invalid_argument("empty vector");
    for (double value : values)
        if (!std::isfinite(value)) throw std::invalid_argument("nonfinite coordinate");
    const double maximum = *std::max_element(values.begin(), values.end());
    for (double& value : values) value = std::max(-1.0, value - maximum);
    auto ordered = values;
    std::sort(ordered.begin(), ordered.end(), std::greater<double>());
    double sum = 0, threshold = -1;
    for (std::size_t i = 0; i < ordered.size(); ++i) {
        sum += ordered[i];
        double candidate = (sum - 1) / (i + 1);
        if (ordered[i] <= candidate) break;
        threshold = candidate;
    }
    for (double& value : values) value = std::max(0.0, value - threshold);
    return values;
}
}
