# C21-CONV-01 and C21-STOP-01 — protocol v1
Declared before execution, 2026-12-04. Synthetic contracts only. Deterministic
numerical errors are not sampling uncertainty or historical pricing evidence.

C21-CONV-01: K=100,T=1,sigma=.20,r=.05,q=0 unless varied. Eight contracts:
call S=80; call S=100; call S=120; put S=100; call S=100,q=.04;
call S=100,r=-.01; call S=100,T=1/12; call S=100,sigma=.05,r=.08.
For N=16,17,32,33,64,65,128,129,256,257,512,513 report CRR, grouped
half-step trinomial, and adjacent CRR average (N,N+1), versus BSM. Retain all
96 contract/grid rows and signed errors. Graph absolute errors; exact zeros
use a 1e-14 plotting floor only. No fitted convergence order or universal
ranking claim. The trinomial is exactly two half-step CRR transitions grouped,
so its European value equals CRR with 2N steps up to floating-point rounding.

C21-STOP-01: S=K=100,T=1,sigma=.20. Three cases: put r=.05,q=0;
put r=.01,q=0; call r=.03,q=.08. N=32,64,128,256,512,1024.
For each CRR and grouped trinomial engine, compare European, quarterly
Bermudan (indices 0,N/4,N/2,3N/4,N) and every-grid-date American.
36 rows. Report American premium over same-grid European, Bermudan value,
and both differences from fine-grid CRR 4096 and grouped-trinomial 2048
American references. These share half-step dynamics but have different
exercise opportunities, and neither is an exact continuous-time oracle.
Retain exercise-node summaries from N=256: count and min/max exercised
spot at each pre-expiry layer. Report only strictly positive payoff nodes
with exercise advantage >1e-12*max(1,K); ties continue in the diagnostic.
The price recursion always takes the exact floating-point maximum.
No confidence intervals: report mesh sensitivity and reference disagreement.

Hypotheses: convergence can oscillate with strike placement; averaging may
help but need not dominate; exercise rights have nonnegative value on the
same tree; dividend carry can make call exercise valuable; a third branch
does not by itself imply market completeness or greater accuracy.

No runtime speed claim. Work counts and O(N^2) time/O(N) working storage
are analytical. Historical quote validation, discrete cash dividends, local
volatility, stochastic rates and independent review are outside this run.
