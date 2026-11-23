# T1.2.5 Independent CRPS Scoring Equivalence Audit

Release: t1-2-5-consolidation-crps-audit-v1  
Audit date: 2026-11-14  
Frozen raw Validation predictions: 812 files, 19,099,828 rows.

## Common mathematical definition

For every predictive CDF F and observation y, CRPS is the integral of (F(z)-1[z >= y])² over the real line. Both Gaussian and GMM predictions are evaluated with this same definition. Independent code uses raw physical parameters in N and does not call the production scoring methods.

The Gaussian reference uses standard deviation sigma, and the GMM expression includes every ordered component pair with its product weight. GMM weights are checked nonnegative and normalized; component scales must be strictly positive. The separate CDF reference integrates on both sides of y, uses stable upper-tail survival probabilities and adaptive infinite-domain integration in binary64. There is no finite truncation boundary.

For a Gaussian, with a=(y-mu)/sigma, the independent closed form is:

`CRPS_Gaussian = sigma * [a * (2 Phi(a) - 1) + 2 phi(a) - 1/sqrt(pi)]`.

For a mixture, the independent absolute-expectation form includes every ordered component pair:

`CRPS_GMM = sum_k w_k A(y-mu_k, sigma_k) - 0.5 * sum_i sum_j w_i w_j A(mu_i-mu_j, sqrt(sigma_i^2+sigma_j^2))`,

where `A(d,s) = 2 s phi(d/s) + d * (2 Phi(d/s) - 1)`. It is mathematically equivalent to the common CDF-integral definition; deterministic infinite-domain quadrature is the independent numerical check.

## Tolerances fixed before the full discrepancy pass

- Target labels stored through the documented FP32 path: absolute difference at most 1e-5 N.
- Frozen CRPS versus independent analytic form: max(2e-6 N, 2e-7 times score magnitude).
- Adaptive quadrature versus independent analytic form: max(2e-7 N, 2e-8 times score magnitude), with internal adaptive absolute/relative targets 1e-10.
- A participant-macro change of 1e-4 N or any model ranking inversion is material.

The complete record is preregistered_tolerances.json.

## Synthetic equivalence tests

Tests cover centered and extreme Gaussian cases, K=1, identical components, equal and unequal scales, unbalanced weights, distant modes, very small positive scales, nonnegativity, component order, translation and positive unit scaling. Zero scale is rejected as an invalid Gaussian parameterization. Automated test source is tests/evaluation/test_t1_2_5_crps.py; the audit-time synthetic comparisons are in crps_analytic_validation.json.

## Full-row analytic recalculation

| Model | Task | Rows | Max abs error (N) | P99 abs error (N) | Mismatches |
|---|---|---:|---:|---:|---:|
| Diagonal Kalman-inspired Visual RKN Gaussian | ref_h09_w09 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Diagonal Kalman-inspired Visual RKN Gaussian | ref_h09_w09 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Diagonal Kalman-inspired Visual RKN Gaussian | ref_h09_w09 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Diagonal Kalman-inspired Visual RKN Gaussian | ref_h09_w09 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Diagonal Kalman-inspired Visual RKN Gaussian | ref_h09_w09 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Diagonal Kalman-inspired Visual RKN Gaussian | ref_h09_w09 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Diagonal Kalman-inspired Visual RKN Gaussian | ref_h09_w09 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Diagonal Kalman-inspired Visual RKN Gaussian | ref_h09_w09 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Diagonal Kalman-inspired Visual RKN Gaussian | ref_h09_w09 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Diagonal Kalman-inspired Visual RKN Gaussian | ref_h09_w09 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Diagonal Kalman-inspired Visual RKN Gaussian | ref_h09_w09 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Diagonal Kalman-inspired Visual RKN Gaussian | ref_h09_w09 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Diagonal Kalman-inspired Visual RKN Gaussian | ref_h09_w09 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Diagonal Kalman-inspired Visual RKN Gaussian | ref_h09_w09 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Diagonal Kalman-inspired Visual RKN Gaussian | ref_h09_w09 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Diagonal Kalman-inspired Visual RKN Gaussian | ref_h09_w09 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Diagonal Kalman-inspired Visual RKN Gaussian | ref_h09_w09 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Diagonal Kalman-inspired Visual RKN Gaussian | ref_h09_w09 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Diagonal Kalman-inspired Visual RKN Gaussian | ref_h09_w09 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Diagonal Kalman-inspired Visual RKN Gaussian | ref_h09_w09 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Diagonal Kalman-inspired Visual RKN Gaussian | ref_h09_w09 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w01 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w01 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w01 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w01 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w01 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w01 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w01 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w01 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w01 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w01 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w01 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w01 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w01 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w01 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w01 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w01 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w01 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w01 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w01 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w01 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w01 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w03 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w03 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w03 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w03 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w03 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w03 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w03 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w03 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w03 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w03 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w03 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w03 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w03 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w03 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w03 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w03 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w03 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w03 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w03 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w03 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h09_w03 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h18_w09 | 19667 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h18_w09 | 19667 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h18_w09 | 19667 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h18_w09 | 23256 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h18_w09 | 23256 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h18_w09 | 23256 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h18_w09 | 19638 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h18_w09 | 19638 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h18_w09 | 19638 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h18_w09 | 23574 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h18_w09 | 23574 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h18_w09 | 23574 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h18_w09 | 26835 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h18_w09 | 26835 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h18_w09 | 26835 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h18_w09 | 23351 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h18_w09 | 23351 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h18_w09 | 23351 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h18_w09 | 26896 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h18_w09 | 26896 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h18_w09 | 26896 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h30_w09 | 18923 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h30_w09 | 18923 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h30_w09 | 18923 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h30_w09 | 22512 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h30_w09 | 22512 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h30_w09 | 22512 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h30_w09 | 18894 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h30_w09 | 18894 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h30_w09 | 18894 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h30_w09 | 22830 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h30_w09 | 22830 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h30_w09 | 22830 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h30_w09 | 26091 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h30_w09 | 26091 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h30_w09 | 26091 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h30_w09 | 22607 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h30_w09 | 22607 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h30_w09 | 22607 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h30_w09 | 26152 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h30_w09 | 26152 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | h30_w09 | 26152 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Adapted DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 27454 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w01 | 20225 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w01 | 20225 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w01 | 20225 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w01 | 23814 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w01 | 23814 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w01 | 23814 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w01 | 20196 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w01 | 20196 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w01 | 20196 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w01 | 24132 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w01 | 24132 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w01 | 24132 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w01 | 27393 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w01 | 27393 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w01 | 27393 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w01 | 23909 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w01 | 23909 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w01 | 23909 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w01 | 27454 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w01 | 27454 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w01 | 27454 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w03 | 20225 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w03 | 20225 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w03 | 20225 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w03 | 23814 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w03 | 23814 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w03 | 23814 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w03 | 20196 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w03 | 20196 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w03 | 20196 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w03 | 24132 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w03 | 24132 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w03 | 24132 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w03 | 27393 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w03 | 27393 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w03 | 27393 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w03 | 23909 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w03 | 23909 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w03 | 23909 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w03 | 27454 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w03 | 27454 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h09_w03 | 27454 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h18_w09 | 19667 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h18_w09 | 19667 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h18_w09 | 19667 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h18_w09 | 23256 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h18_w09 | 23256 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h18_w09 | 23256 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h18_w09 | 19638 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h18_w09 | 19638 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h18_w09 | 19638 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h18_w09 | 23574 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h18_w09 | 23574 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h18_w09 | 23574 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h18_w09 | 26835 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h18_w09 | 26835 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h18_w09 | 26835 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h18_w09 | 23351 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h18_w09 | 23351 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h18_w09 | 23351 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h18_w09 | 26896 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h18_w09 | 26896 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h18_w09 | 26896 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h30_w09 | 18923 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h30_w09 | 18923 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h30_w09 | 18923 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h30_w09 | 22512 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h30_w09 | 22512 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h30_w09 | 22512 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h30_w09 | 18894 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h30_w09 | 18894 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h30_w09 | 18894 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h30_w09 | 22830 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h30_w09 | 22830 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h30_w09 | 22830 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h30_w09 | 26091 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h30_w09 | 26091 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h30_w09 | 26091 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h30_w09 | 22607 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h30_w09 | 22607 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h30_w09 | 22607 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h30_w09 | 26152 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h30_w09 | 26152 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | h30_w09 | 26152 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | ref_h09_w09 | 20225 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | ref_h09_w09 | 20225 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | ref_h09_w09 | 20225 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | ref_h09_w09 | 23814 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | ref_h09_w09 | 23814 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | ref_h09_w09 | 23814 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | ref_h09_w09 | 20196 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | ref_h09_w09 | 20196 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | ref_h09_w09 | 20196 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | ref_h09_w09 | 24132 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | ref_h09_w09 | 24132 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | ref_h09_w09 | 24132 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | ref_h09_w09 | 27393 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | ref_h09_w09 | 27393 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | ref_h09_w09 | 27393 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | ref_h09_w09 | 23909 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | ref_h09_w09 | 23909 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | ref_h09_w09 | 23909 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | ref_h09_w09 | 27454 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | ref_h09_w09 | 27454 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Static RGB Gaussian | ref_h09_w09 | 27454 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w01 | 20225 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w01 | 20225 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w01 | 20225 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w01 | 23814 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w01 | 23814 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w01 | 23814 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w01 | 20196 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w01 | 20196 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w01 | 20196 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w01 | 24132 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w01 | 24132 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w01 | 24132 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w01 | 27393 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w01 | 27393 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w01 | 27393 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w01 | 23909 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w01 | 23909 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w01 | 23909 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w01 | 27454 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w01 | 27454 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w01 | 27454 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w03 | 20225 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w03 | 20225 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w03 | 20225 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w03 | 23814 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w03 | 23814 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w03 | 23814 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w03 | 20196 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w03 | 20196 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w03 | 20196 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w03 | 24132 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w03 | 24132 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w03 | 24132 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w03 | 27393 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w03 | 27393 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w03 | 27393 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w03 | 23909 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w03 | 23909 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w03 | 23909 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w03 | 27454 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w03 | 27454 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h09_w03 | 27454 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h18_w09 | 19667 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h18_w09 | 19667 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h18_w09 | 19667 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h18_w09 | 23256 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h18_w09 | 23256 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h18_w09 | 23256 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h18_w09 | 19638 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h18_w09 | 19638 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h18_w09 | 19638 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h18_w09 | 23574 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h18_w09 | 23574 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h18_w09 | 23574 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h18_w09 | 26835 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h18_w09 | 26835 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h18_w09 | 26835 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h18_w09 | 23351 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h18_w09 | 23351 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h18_w09 | 23351 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h18_w09 | 26896 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h18_w09 | 26896 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h18_w09 | 26896 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h30_w09 | 18923 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h30_w09 | 18923 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h30_w09 | 18923 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h30_w09 | 22512 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h30_w09 | 22512 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h30_w09 | 22512 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h30_w09 | 18894 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h30_w09 | 18894 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h30_w09 | 18894 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h30_w09 | 22830 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h30_w09 | 22830 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h30_w09 | 22830 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h30_w09 | 26091 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h30_w09 | 26091 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h30_w09 | 26091 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h30_w09 | 22607 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h30_w09 | 22607 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h30_w09 | 22607 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h30_w09 | 26152 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h30_w09 | 26152 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | h30_w09 | 26152 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 20225 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 20225 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 20225 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 23814 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 23814 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 23814 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 20196 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 20196 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 20196 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 24132 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 24132 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 24132 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 27393 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 27393 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 27393 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 23909 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 23909 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 23909 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 27454 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 27454 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU Gaussian | ref_h09_w09 | 27454 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w01 | 20225 | 0.000001667 | 0.000001275 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w01 | 20225 | 0.000002125 | 0.000001205 | 3 |
| DINOv2 Temporal GRU GMM K=3 | h09_w01 | 20225 | 0.000001538 | 0.000000862 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w01 | 23814 | 0.000001737 | 0.000001447 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w01 | 23814 | 0.000003343 | 0.000001810 | 5 |
| DINOv2 Temporal GRU GMM K=3 | h09_w01 | 23814 | 0.000000955 | 0.000000795 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w01 | 20196 | 0.000001623 | 0.000000860 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w01 | 20196 | 0.000001655 | 0.000000894 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w01 | 20196 | 0.000002148 | 0.000001178 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w01 | 24132 | 0.000001566 | 0.000001042 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w01 | 24132 | 0.000001210 | 0.000000786 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w01 | 24132 | 0.000001276 | 0.000000541 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w01 | 27393 | 0.000001817 | 0.000001312 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w01 | 27393 | 0.000001481 | 0.000001122 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w01 | 27393 | 0.000001434 | 0.000000844 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w01 | 23909 | 0.000001354 | 0.000000757 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w01 | 23909 | 0.000001067 | 0.000000697 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w01 | 23909 | 0.000002390 | 0.000001041 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w01 | 27454 | 0.000003112 | 0.000001115 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w01 | 27454 | 0.000002424 | 0.000001014 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w01 | 27454 | 0.000002264 | 0.000000987 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w03 | 20225 | 0.000002082 | 0.000001340 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w03 | 20225 | 0.000002142 | 0.000001159 | 5 |
| DINOv2 Temporal GRU GMM K=3 | h09_w03 | 20225 | 0.000002023 | 0.000001179 | 1 |
| DINOv2 Temporal GRU GMM K=3 | h09_w03 | 23814 | 0.000002589 | 0.000001977 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w03 | 23814 | 0.000001109 | 0.000000805 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w03 | 23814 | 0.000003511 | 0.000001978 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w03 | 20196 | 0.000001699 | 0.000000874 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w03 | 20196 | 0.000001947 | 0.000001297 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w03 | 20196 | 0.000002136 | 0.000001364 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w03 | 24132 | 0.000001581 | 0.000000702 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w03 | 24132 | 0.000001346 | 0.000000808 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w03 | 24132 | 0.000001160 | 0.000000666 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w03 | 27393 | 0.000002057 | 0.000001112 | 2 |
| DINOv2 Temporal GRU GMM K=3 | h09_w03 | 27393 | 0.000001724 | 0.000001099 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w03 | 27393 | 0.000002280 | 0.000001476 | 15 |
| DINOv2 Temporal GRU GMM K=3 | h09_w03 | 23909 | 0.000001172 | 0.000000516 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w03 | 23909 | 0.000002147 | 0.000000807 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w03 | 23909 | 0.000001559 | 0.000000778 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w03 | 27454 | 0.000002168 | 0.000000858 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w03 | 27454 | 0.000002447 | 0.000001011 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h09_w03 | 27454 | 0.000002504 | 0.000001026 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h18_w09 | 19667 | 0.000001328 | 0.000000713 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h18_w09 | 19667 | 0.000000954 | 0.000000670 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h18_w09 | 19667 | 0.000001008 | 0.000000546 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h18_w09 | 23256 | 0.000002255 | 0.000001497 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h18_w09 | 23256 | 0.000002941 | 0.000001602 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h18_w09 | 23256 | 0.000002102 | 0.000001377 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h18_w09 | 19638 | 0.000001749 | 0.000000855 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h18_w09 | 19638 | 0.000001267 | 0.000000848 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h18_w09 | 19638 | 0.000001547 | 0.000000821 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h18_w09 | 23574 | 0.000001623 | 0.000000721 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h18_w09 | 23574 | 0.000001300 | 0.000000862 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h18_w09 | 23574 | 0.000001369 | 0.000000658 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h18_w09 | 26835 | 0.000001804 | 0.000000963 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h18_w09 | 26835 | 0.000002032 | 0.000001175 | 1 |
| DINOv2 Temporal GRU GMM K=3 | h18_w09 | 26835 | 0.000002061 | 0.000001288 | 2 |
| DINOv2 Temporal GRU GMM K=3 | h18_w09 | 23351 | 0.000001971 | 0.000000693 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h18_w09 | 23351 | 0.000002265 | 0.000000872 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h18_w09 | 23351 | 0.000002091 | 0.000000846 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h18_w09 | 26896 | 0.000002124 | 0.000001003 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h18_w09 | 26896 | 0.000003237 | 0.000001463 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h18_w09 | 26896 | 0.000001484 | 0.000000808 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h30_w09 | 18923 | 0.000001367 | 0.000000710 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h30_w09 | 18923 | 0.000001132 | 0.000000650 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h30_w09 | 18923 | 0.000001339 | 0.000000959 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h30_w09 | 22512 | 0.000002175 | 0.000001402 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h30_w09 | 22512 | 0.000001900 | 0.000001262 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h30_w09 | 22512 | 0.000003154 | 0.000001743 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h30_w09 | 18894 | 0.000001422 | 0.000000761 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h30_w09 | 18894 | 0.000000963 | 0.000000775 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h30_w09 | 18894 | 0.000001548 | 0.000000646 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h30_w09 | 22830 | 0.000001210 | 0.000000741 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h30_w09 | 22830 | 0.000001160 | 0.000000765 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h30_w09 | 22830 | 0.000000843 | 0.000000562 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h30_w09 | 26091 | 0.000001332 | 0.000000693 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h30_w09 | 26091 | 0.000001209 | 0.000000725 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h30_w09 | 26091 | 0.000001305 | 0.000000776 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h30_w09 | 22607 | 0.000001633 | 0.000000662 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h30_w09 | 22607 | 0.000001709 | 0.000000593 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h30_w09 | 22607 | 0.000002533 | 0.000001053 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h30_w09 | 26152 | 0.000002396 | 0.000001089 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h30_w09 | 26152 | 0.000001154 | 0.000000534 | 0 |
| DINOv2 Temporal GRU GMM K=3 | h30_w09 | 26152 | 0.000001845 | 0.000000779 | 0 |
| DINOv2 Temporal GRU GMM K=3 | ref_h09_w09 | 20225 | 0.000001546 | 0.000000871 | 0 |
| DINOv2 Temporal GRU GMM K=3 | ref_h09_w09 | 20225 | 0.000001331 | 0.000000868 | 0 |
| DINOv2 Temporal GRU GMM K=3 | ref_h09_w09 | 20225 | 0.000001972 | 0.000001255 | 0 |
| DINOv2 Temporal GRU GMM K=3 | ref_h09_w09 | 23814 | 0.000002575 | 0.000001671 | 0 |
| DINOv2 Temporal GRU GMM K=3 | ref_h09_w09 | 23814 | 0.000000942 | 0.000000748 | 0 |
| DINOv2 Temporal GRU GMM K=3 | ref_h09_w09 | 23814 | 0.000001497 | 0.000001151 | 0 |
| DINOv2 Temporal GRU GMM K=3 | ref_h09_w09 | 20196 | 0.000001774 | 0.000000951 | 0 |
| DINOv2 Temporal GRU GMM K=3 | ref_h09_w09 | 20196 | 0.000001964 | 0.000001320 | 0 |
| DINOv2 Temporal GRU GMM K=3 | ref_h09_w09 | 20196 | 0.000001758 | 0.000001055 | 0 |
| DINOv2 Temporal GRU GMM K=3 | ref_h09_w09 | 24132 | 0.000001532 | 0.000000900 | 0 |
| DINOv2 Temporal GRU GMM K=3 | ref_h09_w09 | 24132 | 0.000001473 | 0.000001056 | 0 |
| DINOv2 Temporal GRU GMM K=3 | ref_h09_w09 | 24132 | 0.000001336 | 0.000000824 | 0 |
| DINOv2 Temporal GRU GMM K=3 | ref_h09_w09 | 27393 | 0.000001354 | 0.000000691 | 0 |
| DINOv2 Temporal GRU GMM K=3 | ref_h09_w09 | 27393 | 0.000002098 | 0.000001103 | 1 |
| DINOv2 Temporal GRU GMM K=3 | ref_h09_w09 | 27393 | 0.000001092 | 0.000000922 | 0 |
| DINOv2 Temporal GRU GMM K=3 | ref_h09_w09 | 23909 | 0.000003150 | 0.000001083 | 0 |
| DINOv2 Temporal GRU GMM K=3 | ref_h09_w09 | 23909 | 0.000003007 | 0.000001319 | 8 |
| DINOv2 Temporal GRU GMM K=3 | ref_h09_w09 | 23909 | 0.000002992 | 0.000001081 | 0 |
| DINOv2 Temporal GRU GMM K=3 | ref_h09_w09 | 27454 | 0.000003198 | 0.000001144 | 0 |
| DINOv2 Temporal GRU GMM K=3 | ref_h09_w09 | 27454 | 0.000002848 | 0.000000932 | 0 |
| DINOv2 Temporal GRU GMM K=3 | ref_h09_w09 | 27454 | 0.000001876 | 0.000000765 | 0 |
| DINOv2 Temporal Transformer Gaussian | ref_h09_w09 | 20225 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal Transformer Gaussian | ref_h09_w09 | 20225 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal Transformer Gaussian | ref_h09_w09 | 20225 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal Transformer Gaussian | ref_h09_w09 | 23814 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal Transformer Gaussian | ref_h09_w09 | 23814 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal Transformer Gaussian | ref_h09_w09 | 23814 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal Transformer Gaussian | ref_h09_w09 | 20196 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal Transformer Gaussian | ref_h09_w09 | 20196 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal Transformer Gaussian | ref_h09_w09 | 20196 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal Transformer Gaussian | ref_h09_w09 | 24132 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal Transformer Gaussian | ref_h09_w09 | 24132 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal Transformer Gaussian | ref_h09_w09 | 24132 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal Transformer Gaussian | ref_h09_w09 | 27393 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal Transformer Gaussian | ref_h09_w09 | 27393 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal Transformer Gaussian | ref_h09_w09 | 27393 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal Transformer Gaussian | ref_h09_w09 | 23909 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal Transformer Gaussian | ref_h09_w09 | 23909 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal Transformer Gaussian | ref_h09_w09 | 23909 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal Transformer Gaussian | ref_h09_w09 | 27454 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal Transformer Gaussian | ref_h09_w09 | 27454 | 0.000000000 | 0.000000000 | 0 |
| DINOv2 Temporal Transformer Gaussian | ref_h09_w09 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w01 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w01 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w01 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w01 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w01 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w01 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w01 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w01 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w01 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w01 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w01 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w01 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w01 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w01 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w01 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w01 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w01 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w01 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w01 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w01 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w01 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w03 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w03 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w03 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w03 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w03 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w03 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w03 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w03 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w03 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w03 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w03 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w03 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w03 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w03 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w03 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w03 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w03 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w03 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w03 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w03 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h09_w03 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h18_w09 | 19667 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h18_w09 | 19667 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h18_w09 | 19667 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h18_w09 | 23256 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h18_w09 | 23256 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h18_w09 | 23256 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h18_w09 | 19638 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h18_w09 | 19638 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h18_w09 | 19638 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h18_w09 | 23574 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h18_w09 | 23574 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h18_w09 | 23574 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h18_w09 | 26835 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h18_w09 | 26835 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h18_w09 | 26835 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h18_w09 | 23351 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h18_w09 | 23351 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h18_w09 | 23351 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h18_w09 | 26896 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h18_w09 | 26896 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h18_w09 | 26896 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h30_w09 | 18923 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h30_w09 | 18923 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h30_w09 | 18923 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h30_w09 | 22512 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h30_w09 | 22512 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h30_w09 | 22512 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h30_w09 | 18894 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h30_w09 | 18894 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h30_w09 | 18894 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h30_w09 | 22830 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h30_w09 | 22830 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h30_w09 | 22830 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h30_w09 | 26091 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h30_w09 | 26091 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h30_w09 | 26091 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h30_w09 | 22607 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h30_w09 | 22607 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h30_w09 | 22607 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h30_w09 | 26152 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h30_w09 | 26152 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | h30_w09 | 26152 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | ref_h09_w09 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | ref_h09_w09 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | ref_h09_w09 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | ref_h09_w09 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | ref_h09_w09 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | ref_h09_w09 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | ref_h09_w09 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | ref_h09_w09 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | ref_h09_w09 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | ref_h09_w09 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | ref_h09_w09 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | ref_h09_w09 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | ref_h09_w09 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | ref_h09_w09 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | ref_h09_w09 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | ref_h09_w09 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | ref_h09_w09 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | ref_h09_w09 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | ref_h09_w09 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | ref_h09_w09 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Frozen DINOv3 Temporal GRU Gaussian | ref_h09_w09 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h09_w01 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h09_w01 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h09_w01 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h09_w01 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h09_w01 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h09_w01 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h09_w01 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h09_w03 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h09_w03 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h09_w03 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h09_w03 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h09_w03 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h09_w03 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h09_w03 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h18_w09 | 19667 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h18_w09 | 23256 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h18_w09 | 19638 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h18_w09 | 23574 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h18_w09 | 26835 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h18_w09 | 23351 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h18_w09 | 26896 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h30_w09 | 18923 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h30_w09 | 22512 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h30_w09 | 18894 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h30_w09 | 22830 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h30_w09 | 26091 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h30_w09 | 22607 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | h30_w09 | 26152 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | ref_h09_w09 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | ref_h09_w09 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | ref_h09_w09 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | ref_h09_w09 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | ref_h09_w09 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | ref_h09_w09 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Gaussian Prior | ref_h09_w09 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w01 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w01 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w01 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w01 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w01 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w01 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w01 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w01 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w01 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w01 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w01 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w01 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w01 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w01 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w01 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w01 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w01 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w01 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w01 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w01 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w01 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w03 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w03 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w03 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w03 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w03 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w03 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w03 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w03 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w03 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w03 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w03 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w03 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w03 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w03 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w03 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w03 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w03 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w03 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w03 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w03 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h09_w03 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h18_w09 | 19667 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h18_w09 | 19667 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h18_w09 | 19667 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h18_w09 | 23256 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h18_w09 | 23256 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h18_w09 | 23256 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h18_w09 | 19638 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h18_w09 | 19638 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h18_w09 | 19638 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h18_w09 | 23574 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h18_w09 | 23574 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h18_w09 | 23574 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h18_w09 | 26835 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h18_w09 | 26835 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h18_w09 | 26835 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h18_w09 | 23351 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h18_w09 | 23351 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h18_w09 | 23351 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h18_w09 | 26896 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h18_w09 | 26896 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h18_w09 | 26896 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h30_w09 | 18923 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h30_w09 | 18923 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h30_w09 | 18923 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h30_w09 | 22512 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h30_w09 | 22512 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h30_w09 | 22512 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h30_w09 | 18894 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h30_w09 | 18894 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h30_w09 | 18894 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h30_w09 | 22830 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h30_w09 | 22830 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h30_w09 | 22830 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h30_w09 | 26091 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h30_w09 | 26091 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h30_w09 | 26091 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h30_w09 | 22607 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h30_w09 | 22607 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h30_w09 | 22607 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h30_w09 | 26152 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h30_w09 | 26152 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | h30_w09 | 26152 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | ref_h09_w09 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | ref_h09_w09 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | ref_h09_w09 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | ref_h09_w09 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | ref_h09_w09 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | ref_h09_w09 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | ref_h09_w09 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | ref_h09_w09 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | ref_h09_w09 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | ref_h09_w09 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | ref_h09_w09 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | ref_h09_w09 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | ref_h09_w09 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | ref_h09_w09 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | ref_h09_w09 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | ref_h09_w09 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | ref_h09_w09 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | ref_h09_w09 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | ref_h09_w09 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | ref_h09_w09 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Causal Time-only Gaussian | ref_h09_w09 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w01 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w01 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w01 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w01 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w01 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w01 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w01 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w01 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w01 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w01 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w01 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w01 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w01 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w01 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w01 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w01 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w01 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w01 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w01 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w01 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w01 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w03 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w03 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w03 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w03 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w03 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w03 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w03 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w03 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w03 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w03 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w03 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w03 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w03 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w03 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w03 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w03 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w03 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w03 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w03 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w03 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h09_w03 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h18_w09 | 19667 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h18_w09 | 19667 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h18_w09 | 19667 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h18_w09 | 23256 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h18_w09 | 23256 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h18_w09 | 23256 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h18_w09 | 19638 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h18_w09 | 19638 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h18_w09 | 19638 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h18_w09 | 23574 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h18_w09 | 23574 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h18_w09 | 23574 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h18_w09 | 26835 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h18_w09 | 26835 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h18_w09 | 26835 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h18_w09 | 23351 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h18_w09 | 23351 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h18_w09 | 23351 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h18_w09 | 26896 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h18_w09 | 26896 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h18_w09 | 26896 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h30_w09 | 18923 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h30_w09 | 18923 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h30_w09 | 18923 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h30_w09 | 22512 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h30_w09 | 22512 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h30_w09 | 22512 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h30_w09 | 18894 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h30_w09 | 18894 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h30_w09 | 18894 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h30_w09 | 22830 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h30_w09 | 22830 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h30_w09 | 22830 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h30_w09 | 26091 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h30_w09 | 26091 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h30_w09 | 26091 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h30_w09 | 22607 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h30_w09 | 22607 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h30_w09 | 22607 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h30_w09 | 26152 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h30_w09 | 26152 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | h30_w09 | 26152 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | ref_h09_w09 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | ref_h09_w09 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | ref_h09_w09 | 20225 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | ref_h09_w09 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | ref_h09_w09 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | ref_h09_w09 | 23814 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | ref_h09_w09 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | ref_h09_w09 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | ref_h09_w09 | 20196 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | ref_h09_w09 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | ref_h09_w09 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | ref_h09_w09 | 24132 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | ref_h09_w09 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | ref_h09_w09 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | ref_h09_w09 | 27393 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | ref_h09_w09 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | ref_h09_w09 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | ref_h09_w09 | 23909 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | ref_h09_w09 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | ref_h09_w09 | 27454 | 0.000000000 | 0.000000000 | 0 |
| Frozen V-JEPA 2.1 Video Gaussian | ref_h09_w09 | 27454 | 0.000000000 | 0.000000000 | 0 |

Every available raw Validation row with complete distribution parameters was recalculated. Per-file error quantiles and failures are in crps_full_row_recalculation.parquet. The audit preserves stored scores; no prediction or score file was rewritten. Participant-macro changes and any ranking inversions are listed separately.

**Detected discrepancy:** 43 rows across 10 GMM runs exceed the preregistered row-level threshold. The production score agrees exactly with the frozen stored score, but differs slightly from the independent analytic result; a second independent CDF quadrature agrees with the independent analytic result within 0.000000000000 N. The discrepancy is consistent with the production helper's fast central normal-CDF approximation. Full-row maximum absolute difference is 0.0000035109 N; among threshold exceedances median/P95/max are 0.0000020652 / 0.0000021956 / 0.0000022802 N. Participant-macro change peaks at 0.000000086917 N, with zero ranking inversions. The row-level gate remains **FAIL**; results are retained, not silently replaced.

## Stratified adaptive CDF reference

The 8,640 deterministic samples span model, task, fold/participant, seed, zero/low/high target values, predictive scale and residual/NLL extremes; GMM samples additionally span mixture-weight entropy. Absolute error median/P99/max is 0.0000000000 / 0.0000000000 / 0.0000000003 N. Registered tolerance failures: 0. Reference estimates flagged unreliable: 0. Runtime: 9.81 seconds.

Any unreliable integral remains in the output with its parameters and error estimate; it is not silently dropped.

## Physical-unit and ancillary checks

Gaussian location and standard deviation are in N; Gaussian variance is scale squared and in N². GMM component locations/scales use N and its total variance is N². Normalized evaluation NLL is independently recomputed in physical units. Training constant-free NLL is kept conceptually separate. Negative-support probability and predictive quantiles use the full distribution; there is no clipping, truncation or post-hoc calibration.

The adaptive GMM quantile correction is present in package 0.2.1; the T1.2.0-R remediation release contains extreme-tail tests. This audit checks mixture quantile CDF consistency per run and uses the mixture distribution for all interval endpoints.

## Gate statement

The status is recorded in audit_checks.json. Any critical scoring, target identity, physical-unit, predecessor integrity or output-hash failure blocks an all-PASS verdict.
