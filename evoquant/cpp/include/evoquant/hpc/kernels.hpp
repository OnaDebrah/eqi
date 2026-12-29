#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>

namespace evoquant {
namespace hpc {

// Reference kernels for the high-performance chapter: the same quantity
// computed with different memory orders, precision strategies and levels of
// parallelism, so that the benchmark can attribute a speed-up to the right
// cause. Header-only and dependency-free; the benchmark harness in
// research/experiments/ch42 links against these.

// w' S w for one weight vector, symmetric matrix stored row-major.
inline double quadratic_form(const double* w, const double* S, std::size_t n) {
    double total = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (w[i] == 0.0) continue;
        double row = 0.0;
        const double* Si = S + i * n;
        for (std::size_t j = 0; j < n; ++j) row += Si[j] * w[j];
        total += w[i] * row;
    }
    return total;
}

// Sample covariance of a row-major panel X (T observations, N assets).
//
// covariance_strided walks the panel with stride N inside the inner loop: for
// a fixed pair (i, j) it touches X[t*N + i] and X[t*N + j] for successive t,
// which is one cache line per element once N is larger than the line. It does
// half the arithmetic because it exploits symmetry.
inline std::vector<double> covariance_strided(const double* X, std::size_t T,
                                              std::size_t N) {
    if (T < 2 || N == 0) throw std::invalid_argument("panel must have T >= 2");
    std::vector<double> mean(N, 0.0);
    for (std::size_t t = 0; t < T; ++t)
        for (std::size_t j = 0; j < N; ++j) mean[j] += X[t * N + j];
    for (double& m : mean) m /= static_cast<double>(T);
    std::vector<double> out(N * N, 0.0);
    const double denom = static_cast<double>(T - 1);
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = i; j < N; ++j) {
            double s = 0.0;
            for (std::size_t t = 0; t < T; ++t)
                s += (X[t * N + i] - mean[i]) * (X[t * N + j] - mean[j]);
            s /= denom;
            out[i * N + j] = s;
            out[j * N + i] = s;
        }
    }
    return out;
}

// covariance_rank1 accumulates a rank-one outer product per observation. It
// does twice the arithmetic because it fills both triangles, but its inner
// loops are contiguous, independent, and therefore vectorisable: the trade is
// arithmetic for memory traffic.
inline std::vector<double> covariance_rank1(const double* X, std::size_t T,
                                            std::size_t N) {
    if (T < 2 || N == 0) throw std::invalid_argument("panel must have T >= 2");
    std::vector<double> mean(N, 0.0);
    for (std::size_t t = 0; t < T; ++t)
        for (std::size_t j = 0; j < N; ++j) mean[j] += X[t * N + j];
    for (double& m : mean) m /= static_cast<double>(T);
    std::vector<double> Z(T * N);
    for (std::size_t t = 0; t < T; ++t)
        for (std::size_t j = 0; j < N; ++j)
            Z[t * N + j] = X[t * N + j] - mean[j];
    std::vector<double> C(N * N, 0.0);
    for (std::size_t t = 0; t < T; ++t) {
        const double* z = Z.data() + t * N;
        for (std::size_t i = 0; i < N; ++i) {
            const double zi = z[i];
            double* Ci = C.data() + i * N;
            for (std::size_t j = 0; j < N; ++j) Ci[j] += zi * z[j];
        }
    }
    const double denom = static_cast<double>(T - 1);
    for (double& v : C) v /= denom;
    return C;
}

inline double sum_naive(const std::vector<double>& x) {
    double total = 0.0;
    for (double v : x) total += v;
    return total;
}

inline double sum_kahan(const std::vector<double>& x) {
    double total = 0.0;
    double comp = 0.0;
    for (double v : x) {
        const double y = v - comp;
        const double t = total + y;
        comp = (t - total) - y;
        total = t;
    }
    return total;
}

inline double variance_welford(const std::vector<double>& x) {
    if (x.size() < 2) throw std::invalid_argument("at least two observations");
    double mean = 0.0;
    double m2 = 0.0;
    std::size_t n = 0;
    for (double v : x) {
        ++n;
        const double delta = v - mean;
        mean += delta / static_cast<double>(n);
        m2 += delta * (v - mean);
    }
    return m2 / static_cast<double>(x.size() - 1);
}

// ---------------------------------------------------------------------------
// Parallel reductions. The partition is contiguous and the per-thread partials
// are combined in thread order, so a run is deterministic for a fixed thread
// count but not necessarily across thread counts.
// ---------------------------------------------------------------------------
namespace detail {
inline std::vector<std::pair<std::size_t, std::size_t>> blocks(
        std::size_t n, unsigned threads) {
    if (threads == 0) throw std::invalid_argument("threads must be positive");
    if (threads > n) threads = static_cast<unsigned>(std::max<std::size_t>(1, n));
    std::vector<std::pair<std::size_t, std::size_t>> out;
    const std::size_t base = n / threads;
    const std::size_t extra = n % threads;
    std::size_t start = 0;
    for (unsigned t = 0; t < threads; ++t) {
        const std::size_t len = base + (t < extra ? 1 : 0);
        out.emplace_back(start, start + len);
        start += len;
    }
    return out;
}

template <typename Fn>
double parallel_reduce(std::size_t n, unsigned threads, Fn fn) {
    const auto parts = blocks(n, threads);
    std::vector<double> partial(parts.size(), 0.0);
    std::vector<std::thread> pool;
    for (std::size_t k = 0; k < parts.size(); ++k)
        pool.emplace_back([&, k] { partial[k] = fn(parts[k].first, parts[k].second); });
    for (auto& th : pool) th.join();
    double total = 0.0;
    for (double v : partial) total += v;
    return total;
}
}  // namespace detail

// Memory-bound kernel: sum of squares, one load and one multiply-add per byte.
inline double parallel_sum_squares(const std::vector<double>& x, unsigned threads) {
    return detail::parallel_reduce(x.size(), threads, [&](std::size_t a, std::size_t b) {
        double s = 0.0;
        for (std::size_t i = a; i < b; ++i) s += x[i] * x[i];
        return s;
    });
}

// Compute-bound kernel: a transcendental per element, so the arithmetic
// intensity is high enough that the cores, not the memory bus, are the limit.
inline double parallel_heavy(const std::vector<double>& x, unsigned threads) {
    return detail::parallel_reduce(x.size(), threads, [&](std::size_t a, std::size_t b) {
        double s = 0.0;
        for (std::size_t i = a; i < b; ++i) {
            const double v = x[i] * 0.001;
            s += std::sqrt(v * v + 1.0) * std::sin(v) + std::cos(v) * std::exp(-v);
        }
        return s;
    });
}

}  // namespace hpc
}  // namespace evoquant
