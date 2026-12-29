#pragma once
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace evoquant {
inline std::pair<double,double> market_fit(const std::vector<double>& x,
                                           const std::vector<double>& y) {
    if (x.size() != y.size() || x.size() < 2) throw std::invalid_argument("unaligned returns");
    double mx=0, my=0, xx=0, xy=0;
    for (std::size_t i=0; i<x.size(); ++i) {
        if (!std::isfinite(x[i]) || !std::isfinite(y[i])) throw std::invalid_argument("nonfinite return");
        const double dx=x[i]-mx;
        mx+=dx/(i+1);
        my+=(y[i]-my)/(i+1);
        xx+=dx*(x[i]-mx);
        xy+=dx*(y[i]-my);
    }
    if (!(xx>0)) throw std::invalid_argument("constant market");
    const double beta=xy/xx;
    return {my-beta*mx,beta};
}
}
