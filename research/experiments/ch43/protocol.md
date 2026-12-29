# C43-DATA-01 — controlled point-in-time data failure study

Status: preregistered before simulation; synthetic only.

## Question and hypotheses

Can event-time joins, survivor-only universes, and latest-vintage values introduce measurable distortions even when all records are internally well-formed?

H1: Joining disclosures by fiscal-period end rather than availability time yields a strictly positive fraction of unavailable facts in the decision panel; an as-of join yields zero by construction.

H2: Conditioning the sample on firms that survive the full observation horizon raises the measured mean return when terminal failure returns are negative.

H3: Substituting revised values for the first available vintage changes the decision-time feature for at least one observation.

## Design

Generate a fixed, deterministic synthetic panel of 1,000 entities over 20 quarterly decision dates. Generate annual accounting facts with fiscal-period end, initial publication availability, and later revision availability. Independently define a fixed security master and delisting event table. Simulated returns have a common small positive component, idiosyncratic shocks, and a negative terminal event for delisted names. Seed: 430043. No external market or company data are used.

Primary estimands: (a) unavailable-fact share in naive event-date panels versus valid as-of panels; (b) average cumulative return across the original cohort including terminal returns versus survivor-only mean; (c) count and absolute difference of revised values visible under latest-vintage versus first-vintage history.

No-trade analogue is a zero-leakage as-of feature panel and the full inception cohort. No strategy P&L or investment alpha is estimated. Report descriptive values only; no inferential claim about real securities. Unit checks and data invariants are assertions in the analysis script. The simulation parameters, outcomes, and code are retained in the experiment directory.

## Limitations

The data-generating process is intentionally transparent and stylized. The results only demonstrate mechanical failure modes, not their empirical prevalence, magnitude, or profitability in any market. The delisting return is synthetic. A historical replication requires licensed point-in-time security membership and delisting returns, publication timestamps, corporate-action histories, and rights review.
