# C44-SEARCH-01 — equal-budget research-search workflow

Status: preregistered before execution; synthetic objective only.

## Question and hypotheses

How do three parameter-search designs behave under an equal evaluation budget when the objective has unequal coordinate sensitivity and noisy validation scores?

H1: Uniform random search has lower mean true regret than a regular grid when one parameter dimension matters more than another and grid resolution is limited.

H2: The staged adaptive search can reduce regret relative to random search when early evaluations identify a useful neighborhood, but can also over-concentrate after a noisy early winner.

H3: A one-shot holdout score for the selected configuration is less optimistic than its maximum validation score on average. No holdout result may influence the selected configuration.

## Design and estimands

Use 500 independent repetitions, seeds `440000 + repetition`, on a two-dimensional domain `[0,1]^2`. The known synthetic quality surface is

`q(x,y) = 1 - (x - 0.73)^2 - 1.5 (y - 0.27)^2`.

Each objective evaluation returns validation score `q(x,y) + Normal(0, 0.08)`. The terminal holdout score is evaluated once for the selected configuration as `q(x*,y*) + Normal(0, 0.02)`. Its value is never used for search. Strategies: (A) 6-by-4 midpoint grid, (B) 24 uniform random candidates, and (C) eight uniform initial candidates followed by 16 adaptive local candidates around the best validation candidate with geometrically shrinking Gaussian proposal scale, clipped to the domain. All use exactly 24 validation evaluations per repetition; tie breaks use first evaluation order.

Primary estimand: mean true regret `q(oracle)-q(selected)` by method across repetitions. Secondary estimands: mean selected validation score, mean one-shot holdout score, and the difference between selected validation and holdout scores. Report normal-approximation 95% intervals using repetition-level standard errors; these describe the seeded Monte Carlo experiment and are not finance-market inference. Also report total objective calls and wall-clock/runtime environment as implementation metadata, but do not compare runtimes across unlike machines.

## Reproducibility and safeguards

Code uses only the Python standard library. The fixed master seed, algorithm definitions, evaluation budget, objective, and estimands are locked here. No tuning based on the holdout output is allowed. Run twice from clean processes; compare output hashes. If a second Python interpreter is available, repeat there and record version/platform and any floating-point differences. No external data or financial strategy returns are used.

## Scope limits

This smooth synthetic surface is not a realistic backtest and cannot establish that a search method finds profitable strategies. It does not model nonstationarity, leakage, transaction costs, correlated trials, conditional compute, or human adaptation. In financial research, a time-ordered split, nested validation, realistic execution, and explicit multiple-testing correction remain necessary regardless of optimizer.
