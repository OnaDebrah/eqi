"""High-performance kernels and accuracy primitives (chapter 42)."""

from .kernels import (black_scholes_call, covariance_loops, covariance_numpy,
                      mc_antithetic, mc_terminal_loop, mc_terminal_vectorised,
                      quadratic_form_blas, quadratic_form_lists, quadratic_form_loops,
                      quadratic_form_rows, relative_error, sum_kahan,
                      sum_naive, variance_naive, variance_two_pass,
                      variance_welford)

__all__ = ["black_scholes_call", "covariance_loops", "covariance_numpy",
           "mc_antithetic", "mc_terminal_loop", "mc_terminal_vectorised",
           "quadratic_form_blas", "quadratic_form_lists", "quadratic_form_loops",
           "quadratic_form_rows",
           "relative_error", "sum_kahan", "sum_naive", "variance_naive",
           "variance_two_pass", "variance_welford"]
