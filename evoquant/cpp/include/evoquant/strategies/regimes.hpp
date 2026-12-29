#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace evoquant {
// Gaussian HMM with diagonal emissions: forward filter and Viterbi path.
// Observations are row-major steps x dimensions.

inline double log_gauss(double x, double mean, double var) {
    return -0.5 * (std::log(2.0 * 3.14159265358979323846 * var)
                   + (x - mean) * (x - mean) / var);
}

inline std::vector<double> forward_filter(std::span<const double> obs,
                                          std::size_t n, std::size_t d,
                                          std::span<const double> means,
                                          std::span<const double> vars,
                                          std::span<const double> P,
                                          std::span<const double> pi,
                                          std::size_t k) {
    if (means.size() != k * d || vars.size() != k * d || P.size() != k * k
        || pi.size() != k || obs.size() != n * d)
        throw std::invalid_argument("forward_filter: dimension mismatch");
    std::vector<double> filt(n * k, 0.0);
    std::vector<double> alpha(k, 0.0), previous(k, 0.0);
    for (std::size_t s = 0; s < k; ++s) {
        double lp = std::log(pi[s]);
        for (std::size_t j = 0; j < d; ++j)
            lp += log_gauss(obs[j], means[s * d + j], vars[s * d + j]);
        alpha[s] = lp;
    }
    auto normalise = [&](std::vector<double>& a, std::size_t t) {
        double m = *std::max_element(a.begin(), a.end());
        double sum = 0.0;
        for (double& value : a) { value = std::exp(value - m); sum += value; }
        for (std::size_t s = 0; s < k; ++s) filt[t * k + s] = a[s] / sum;
        for (double& value : a) value = std::log(value / sum) + m;
    };
    normalise(alpha, 0);
    for (std::size_t t = 1; t < n; ++t) {
        previous = alpha;
        for (std::size_t s = 0; s < k; ++s) {
            double best = -1e300;
            for (std::size_t r = 0; r < k; ++r)
                best = std::max(best, previous[r] + std::log(P[r * k + s]));
            double acc = 0.0;
            for (std::size_t r = 0; r < k; ++r)
                acc += std::exp(previous[r] + std::log(P[r * k + s]) - best);
            double lp = best + std::log(acc);
            for (std::size_t j = 0; j < d; ++j)
                lp += log_gauss(obs[t * d + j], means[s * d + j], vars[s * d + j]);
            alpha[s] = lp;
        }
        normalise(alpha, t);
    }
    return filt;
}

inline std::vector<int> viterbi_path(std::span<const double> obs,
                                     std::size_t n, std::size_t d,
                                     std::span<const double> means,
                                     std::span<const double> vars,
                                     std::span<const double> P,
                                     std::span<const double> pi,
                                     std::size_t k) {
    if (means.size() != k * d || vars.size() != k * d || P.size() != k * k
        || pi.size() != k || obs.size() != n * d)
        throw std::invalid_argument("viterbi_path: dimension mismatch");
    std::vector<std::vector<double>> delta(n, std::vector<double>(k, 0.0));
    std::vector<std::vector<int>> back(n, std::vector<int>(k, 0));
    for (std::size_t s = 0; s < k; ++s) {
        double lp = std::log(pi[s]);
        for (std::size_t j = 0; j < d; ++j)
            lp += log_gauss(obs[j], means[s * d + j], vars[s * d + j]);
        delta[0][s] = lp;
    }
    for (std::size_t t = 1; t < n; ++t) {
        for (std::size_t s = 0; s < k; ++s) {
            double best = -1e300;
            int arg = 0;
            for (std::size_t r = 0; r < k; ++r) {
                const double value = delta[t - 1][r] + std::log(P[r * k + s]);
                if (value > best) { best = value; arg = static_cast<int>(r); }
            }
            double lp = best;
            for (std::size_t j = 0; j < d; ++j)
                lp += log_gauss(obs[t * d + j], means[s * d + j], vars[s * d + j]);
            delta[t][s] = lp;
            back[t][s] = arg;
        }
    }
    std::vector<int> path(n, 0);
    path[n - 1] = static_cast<int>(
        std::max_element(delta[n - 1].begin(), delta[n - 1].end()) - delta[n - 1].begin());
    for (std::size_t t = n - 1; t > 0; --t)
        path[t - 1] = back[t][path[t]];
    return path;
}
}  // namespace evoquant
