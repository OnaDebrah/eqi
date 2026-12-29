#pragma once
#include <span>
#include <utility>
namespace evoquant {
// Covariance is row-major, symmetric and assumed positive semidefinite.
double portfolio_variance(std::span<const double> weights, std::span<const double> covariance);
std::pair<double,double> abm_moments(double s0,double mu,double sigma,double t);
}
