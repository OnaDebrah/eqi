# Chapter 72: autonomy capstone experiment

**Chapter:** Building an Autonomous Quantitative Investment System  
**Experiment:** C72-AUTONOMY-01  
**Evidence class:** Preregistered synthetic allocation study  
**Execution date:** December 12, 2026

## Question and design

The study asks whether a bounded policy-selection layer improves a narrow allocation task under a known synthetic process. It compares static equal weights, constrained mean-variance optimization, EWMA adaptation and a selector choosing among three fixed approved playbooks. Across 100 replications, each panel contains 180 monthly returns for four strategy sleeves; the first 60 months initialize the policies and the next 120 are evaluated. Every policy shares the same information clock, long-only fully invested constraints, 60% sleeve cap, 25% monthly one-way turnover limit and 5 bp cost per unit of one-way turnover. The full registered protocol, code, replications and outputs are in `research/experiments/ch72/`.

## Results

Mean annualized certainty equivalent was 4.37% for static equal weights, 4.11% for constrained mean-variance, 4.35% for EWMA adaptation and 4.17% for bounded selection. EWMA minus static was -0.024 percentage points (paired 95% bootstrap interval: -0.172 to +0.123); the selector minus EWMA was -0.181 points (interval: -0.328 to -0.044). All generated portfolios satisfied the registered feasibility checks. The adaptive methods had higher turnover than static equal weights.

## Interpretation and boundaries

This result is conditional on one synthetic return generator, one candidate set, one cost model and the registered code. It shows that the added selector did not recover its switching costs in this experiment. It does not estimate investable performance, prove static weights generally superior, or assess human or organizational autonomy. Bootstrap intervals measure variation across the generated replications, not uncertainty over real markets. No market, personal, proprietary or vendor data are used.

## System scope

The chapter provides an integrated Python allocation-gate example and explains how a C++ production port should use shared test vectors and cross-language parity checks. It does not claim to deliver a complete integrated Python/C++ trading system or production deployment. The chapter's control-plane architecture, human approvals and acceptance ladder are design requirements, not deployed-system evidence.
