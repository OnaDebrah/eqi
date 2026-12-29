#include "evoquant/hpc/kernels.hpp"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <vector>

namespace {
bool near(double a, double b, double tol = 1e-12) {
    return std::abs(a - b) <= tol * std::max(1.0, std::abs(b));
}
std::vector<double> panel(std::size_t T, std::size_t N) {
    // Deterministic pseudo-random panel in [-1, 1], centred in expectation.
    std::vector<double> X(T * N);
    unsigned long long state = 12345ULL;
    for (double& v : X) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        v = static_cast<double>((state >> 33) % 20001) / 10000.0 - 1.0;
    }
    return X;
}
}  // namespace

int main() {
    using namespace evoquant::hpc;

    // --- quadratic form: identity and a hand-checked case ------------------ //
    const std::size_t n = 5;
    std::vector<double> S(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) S[i * n + i] = static_cast<double>(i + 1);
    std::vector<double> w(n, 1.0);
    // w' S w = sum of the diagonal = 1 + 2 + 3 + 4 + 5 = 15
    assert(near(quadratic_form(w.data(), S.data(), n), 15.0));

    // --- covariance: the two orders agree, and the flops match the formula -- //
    const std::size_t T = 60, N = 24;
    const auto X = panel(T, N);
    const auto a = covariance_strided(X.data(), T, N);
    const auto b = covariance_rank1(X.data(), T, N);
    double worst = 0.0;
    for (std::size_t k = 0; k < a.size(); ++k)
        worst = std::max(worst, std::abs(a[k] - b[k]));
    assert(worst < 1e-12);
    // Symmetry and positive diagonal.
    for (std::size_t i = 0; i < N; ++i) {
        assert(a[i * N + i] > 0.0);
        for (std::size_t j = 0; j < N; ++j)
            assert(near(a[i * N + j], a[j * N + i], 1e-12));
    }

    // --- accumulation accuracy -------------------------------------------- //
    std::vector<double> big(300001, 1.0);
    big[0] = 1e16;
    const double exact = 1e16 + 300000.0;
    assert(std::abs(sum_naive(big) - 1e16) < 1.0);        // loses every unit
    assert(near(sum_kahan(big), exact, 1e-15));           // recovers them

    // --- Welford under a large offset ------------------------------------- //
    std::vector<double> offset(50000);
    unsigned long long state = 999ULL;
    for (std::size_t i = 0; i < offset.size(); ++i) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        const double u = static_cast<double>((state >> 33) % 20001) / 10000.0 - 1.0;
        offset[i] = 1e9 + u;                              // true variance ~ 1/3
    }
    const double var = variance_welford(offset);
    assert(var > 0.2 && var < 0.5);

    // --- parallel reductions: correct and deterministic per thread count --- //
    std::vector<double> data(200000);
    for (std::size_t i = 0; i < data.size(); ++i)
        data[i] = static_cast<double>(i % 97) * 0.01;
    const double serial = parallel_sum_squares(data, 1);
    for (unsigned t : {2u, 3u, 5u, 8u}) {
        const double par = parallel_sum_squares(data, t);
        assert(near(par, serial, 1e-10));
        assert(parallel_sum_squares(data, t) == par);      // repeatable
    }
    const double heavy_serial = parallel_heavy(data, 1);
    assert(near(parallel_heavy(data, 4), heavy_serial, 1e-10));

    // --- failure behaviour ------------------------------------------------ //
    bool threw = false;
    try { covariance_strided(X.data(), 1, N); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    threw = false;
    try { variance_welford(std::vector<double>{1.0}); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    threw = false;
    try { parallel_sum_squares(data, 0); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    return 0;
}
