# C10-WEAK-02, prospective synthetic follow-up

The original GBM run reports signed paired differences, although its protocol describes their absolute values. Retain the five original studies. Fix S0=1, drift=.05, volatility=.3, T=1. For 4, 16, 64 and 256 steps use 32 independent batches of 1024 paths each, PCG64 seed 1002027, fresh increments per grid. Prespecified observables are terminal level and squared level. For each observable compute Euler minus exact on common noise, analytic finite-grid bias, batch standard error and a pointwise 95% Student interval (31 degrees of freedom). Expect first-order analytic bias; report unresolved sampling signs without estimating rates from them. No selection, early stopping, historical data or performance claim. Run from the repository root with PYTHONPATH=evoquant/python python research/experiments/ch10/weak.py.

## Execution and claim record

The recorded run used Python 3.15.2, NumPy 2.5.5 and SciPy 1.18.1 on x86_64. Inputs are generated normals. The eight reported intervals are pointwise. The level interval excludes zero only at four steps, and the squared-level interval excludes zero at four and sixteen steps. Both estimates at 256 steps are positive although both analytic biases are negative.

| Chapter claim | Class | Trace |
|---|---|---|
| Maximal bound, optional sampling, integral construction and Lipschitz existence | E1 | Conditions and proofs in the corresponding manuscript sections |
| Exact GBM and OU moments, CIR boundary classification | E1 | Explicit solution, conditional law and scale calculation in the chapter |
| Gain identity and pricing equation | E1 | Discrete cash ledger, continuous-time integrability assumptions and replication derivation |
| Original five synthetic comparisons | E3 | protocol.md, run.py and results/results.json |
| Finite-step bias for two smooth payoffs | E1 | Independent Euler factor moments, section C10-WEAK-02 |
| Resolution of the bias at the registered grids | E3 | weak.py and results/weak_v2.json |
| Digital smoothing efficiency for a given implementation | E4 | Research problem 37 specifies the variance and cost comparison |

Independent derivation review, empirical market validation and editorial sign-off are pending.

## Constitution chapter contract, draft assessment

| Contract items | Evidence in the draft |
|---|---|
| 1–2. Abstract, objectives, origins | Opening abstract and learning objectives; Historical and computational context; Itô, Higham and Giles bibliography records |
| 3–4. Economic question and assumptions | Trading with available information; filtered probability space, physical and pricing measures, boundary and integrability conditions |
| 5–6. Derivations and worked examples | Maximal inequality through Picard estimates; two-sided exit, CIR Euler proposal and call replication examples |
| 7–8. Algorithms, complexity and limitations | Dyadic midpoint procedure; multilevel allocation; batch algorithm, inputs, outputs, work and memory in C10-WEAK-02 |
| 9–10. Python and native software | stochastic/diffusion.py, statistics/diffusion.hpp, and their language-specific tests |
| 11–12. Provenance and design | Generated normals, fixed synthetic model, original protocol and prospective follow-up protocol |
| 13–14. Results, uncertainty and applicability | Original comparisons, batch intervals, analytic moments and smooth terminal-payoff assumptions |
| 15–16. Failure modes and alternatives | Endpoint monitoring, unbounded stopping, CIR negativity, implicit versus explicit stability, multilevel versus single-grid estimation |
| 17–18. Applications and open questions | Cash ledger, discrete hedge risk, model calibration and proposed conditional digital variance–cost study |
| 19–20. Exercises, sources and reproduction | 37 problems with accompanying solutions, bibliography, experiment commands and recorded results |
