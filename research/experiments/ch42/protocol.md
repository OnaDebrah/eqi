# C42-LADDER-01, C42-SCALING-01, C42-THREADS-01, C42-OPENMP-01, C42-PRECISION-01, C42-MC-01 — protocol v1

Registered 2026-12-11, before the reported runs. All data are synthetic. Nothing
here is a claim about any particular production system's speed; the object is
the attribution of a difference in runtime to a cause.

**Disclosure.** An exploratory run preceded this protocol. It fixed the problem
sizes and exposed two measurement problems that the design below corrects: the
optimiser deleted the ladder computation because its result was unused, and the
first measurement of every kernel was depressed by the machine's clock ramp.
Both are recorded in the review file. The hypotheses and the final sizes were
fixed before the runs that produced the reported tables.

## Environment

Apple clang 21, `-std=c++20 -O3 -march=native`, OpenMP 5 through
`libomp` (`-Xpreprocessor -fopenmp -I/usr/local/opt/libomp/include
-L/usr/local/opt/libomp/lib -lomp`). The host is a shared 4-physical-core,
8-logical-core laptop (Intel Core i7-1068NG7, 2.3 GHz nominal, 32 GiB, 64-byte
cache line). NumPy 2.5.5 linked against Apple Accelerate for BLAS. The exact
CPU, core count, cache line, compiler version and flags are written to
`manifest.json` by the runner.

## Measurement rules

* A 2-second compute warm-up precedes every measured run, so that the first
  variant is not penalised for the clock ramp.
* Variants are interleaved inside each repetition: every variant runs once per
  repetition, in the same order, so that drift between repetitions affects them
  all.
* The reported time is the **median** of the repetitions (11 for the ladder, 5
  for covariance, 9 for threads and OpenMP, 5–7 for the Python kernels).
* Headline speed-ups are **paired ratios**: the ratio of two variants inside the
  same repetition, aggregated by the median of the ratios. Absolute times on a
  shared machine varied by up to a factor of three between runs of the same
  binary; the paired ratios did not.
* The C++ harness is run three times and the median across the three runs is
  reported, together with the interquartile range divided by the median as a
  stability diagnostic.
* Every result is accumulated into a `volatile` sink so that the optimiser
  cannot delete the computation.

## Studies

**C42-LADDER-01.** One quadratic form, `w' S w`, for `B` portfolios of `N = 256`
assets, computed five ways: pure Python loops (`B = 4`), NumPy with one call per
portfolio (`B = 256`), one BLAS product over the batch, C++ scalar `-O3`, and
C++ scalar `-O0`. Reported: nanoseconds per quadratic form and speed-up against
the Python loop.

**C42-SCALING-01.** The sample covariance of a `192 x N` panel for
`N in {64, 128, 256, 384}`, computed by a strided inner loop (half the flops) and
by a rank-one update (twice the flops, contiguous). Reported: median time,
paired ratio, and GFLOP/s computed from `T N^2`. The fitted log-log slopes are
reported with the figure.

**C42-THREADS-01.** A memory-bound kernel (sum of squares of 4,000,000 doubles)
and a compute-bound kernel (six transcendentals per element over 1,000,000
doubles), each with a hand-written contiguous partition and `std::thread`, for
`p in {1, 2, 3, 4, 6, 8}`. Reported: median time, speed-up against `p = 1`,
efficiency, and whether the parallel sum is bitwise equal to the serial sum.
Amdahl's serial fraction is fitted by least squares on `1/S(p)` against `1/p`
for `p <= 4`.

**C42-OPENMP-01.** The same two kernels written with `#pragma omp parallel for
reduction(+:s)` and `schedule(static)`, measured inside the same repetitions as
the `std::thread` versions. Reported: median time of each and the paired ratio.

**C42-PRECISION-01.** Deterministic, no timing. (a) The variance of 200,000
observations drawn from `1e9 + N(0,1)`, whose true variance is 1, by the one-pass
formula, the two-pass formula, Welford's recurrence, and two-pass in float32.
(b) The sum of a sequence of 300,000 unit increments added to a base of `1e16`,
by naive accumulation, Kahan compensation, NumPy's pairwise sum, and float32.
Reported: the estimate and its error against the exact value.

**C42-MC-01.** The price of a European call by simulation (`S0 = K = 100`,
`r = 2%`, `sigma = 20%`, `T = 1`), with the closed form as the oracle.
Reported: paths per second for a Python loop over paths (20,000 paths) and for a
vectorised evaluation (2,000,000 paths); the relative standard error of each
estimator; the same for antithetic sampling; and the wall time needed to reach a
0.1% relative standard error at the measured throughput.

## Hypotheses

* **H1.** The implementation ladder spans at least two orders of magnitude
  between pure Python and compiled scalar code for the same kernel and the same
  answer.
* **H2.** The rank-one covariance is faster than the strided form at every size,
  and the advantage is a memory effect rather than an arithmetic one: the rank-
  one version performs twice the flops.
* **H3.** Both thread kernels reach a speed-up of at least 3 at four threads and
  do not exceed the physical core count by much at eight, because the machine
  has four physical cores.
* **H4.** The parallel sum is not bitwise reproducible across thread counts,
  because floating-point addition is not associative.
* **H5.** The one-pass variance is destroyed by a large offset while two-pass and
  Welford are accurate to the sampling error, and float32 two-pass is destroyed
  as well.
* **H6.** The vectorised simulation is at least two orders of magnitude faster
  than the loop, and antithetic sampling reduces the standard error of the price
  for the same number of normal draws.

## Reporting rules

Every table and figure is generated by `run.py`, which compiles the harness,
runs it, merges the runs, and writes `metrics.json` and `manifest.json` with the
hashes of the inputs and outputs. Reproduce with

    PYTHONPATH=evoquant/python MPLCONFIGDIR=/tmp/qie-mpl \
      .venv/bin/python research/experiments/ch42/run.py

Limitations declared in advance: one machine, one compiler, one BLAS; no GPU,
no MPI cluster and no NUMA hardware, so the GPU and distributed sections are
analytical rather than measured; the OpenMP comparison is sensitive to the loop
form and the runtime's wait policy, and the result should be read as a
portability warning rather than as a verdict on OpenMP; absolute times are not
portable and are reported only as context for the ratios.
