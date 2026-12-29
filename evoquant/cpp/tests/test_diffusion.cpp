#include "evoquant/statistics/diffusion.hpp"
#include <cassert>
int main(){assert(std::abs(evoquant::gbm_exact_step(1,.05,.3,1,0)-std::exp(.005))<1e-14);assert(std::abs(evoquant::gbm_milstein_step(1,.05,.3,1,0)-1.005)<1e-14);
    assert(std::abs(evoquant::gbm_euler_step(2, 0.05, 0.3, 0.25, -0.75) - 1.575) < 1e-13);
    assert(std::abs(evoquant::gbm_milstein_step(2, 0.05, 0.3, 0.25, -0.75) - 1.603125) < 1e-13);
    assert(std::abs(evoquant::ou_exact_step(2, 1.2, 1, 0.3, 0.25, -1.5) - 1.5457053861357388) < 1e-13);
    assert(std::abs(evoquant::gbm_exact_step(2, 0.05, 0.3, 0.25, -0.75) - 1.5990299762672742) < 1e-13);
    assert(std::abs(evoquant::gbm_euler_step(2, 0.05, 0.3, 0.25, 0.375) - 2.25) < 1e-13);
    assert(std::abs(evoquant::gbm_milstein_step(2, 0.05, 0.3, 0.25, 0.375) - 2.24015625) < 1e-13);
    assert(std::abs(evoquant::ou_exact_step(2, 1.2, 1, 0.3, 0.25, 0.75) - 1.8383746379547072) < 1e-13);
    assert(std::abs(evoquant::gbm_exact_step(2, 0.05, 0.3, 0.25, 0.375) - 2.240943943747035) < 1e-13);
    assert(std::abs(evoquant::gbm_euler_step(2, 0.05, 0, 0.25, 0.375) - 2.025) < 1e-13);
    assert(std::abs(evoquant::gbm_milstein_step(2, 0.05, 0, 0.25, 0.375) - 2.025) < 1e-13);
    assert(std::abs(evoquant::ou_exact_step(2, 1.2, 1, 0, 0.25, 0.75) - 1.7408182206817178) < 1e-13);
    assert(std::abs(evoquant::gbm_exact_step(2, 0.05, 0, 0.25, 0.375) - 2.025156903081269) < 1e-13);
}
