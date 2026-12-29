# C66-MKT-FED-01 execution record

The immutable design is in `market_manifest.json`. Its SHA-256 is recorded in `market_metrics.json`.

## Registered execution

The registered FedAvg learning rate was 0.05 for 100 synchronous rounds. This diverged on the training data and produced holdout MSE of approximately `2.048e32`; the result is retained in `market_metrics.json` under `failed_registered_fixed_step_run`. It is not discarded or presented as a valid fitted forecast.

## Exploratory stability follow-up

After the divergence was observed, a separate exploratory run computed a single step size from the training feature design only: `0.9 / (2 * mean(||x_i||^2))`. The factor of two is from the Hessian of mean squared error; the trace upper bound avoids computing its largest eigenvalue. No validation or holdout outcome was used to select the step. The follow-up is not confirmatory and is explicitly labeled as post-execution. It yields FedAvg holdout MSE `0.00248059`, close to pooled OLS MSE `0.00248102`; the paired moving-block bootstrap interval for their difference includes zero.

The follow-up demonstrates an optimization lesson: choosing an optimizer's step scale is part of the method specification, and numerical divergence invalidates a prediction comparison. It does not repair the preregistered result retroactively. A future confirmatory test would need a new frozen protocol and untouched data.
