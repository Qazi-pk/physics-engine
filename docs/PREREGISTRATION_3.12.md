# PIR 3.12 pre-registration (approved by the author on 10 Dec 2026; binding once its commit is pushed to GitHub (branch v312-dev) before any 3.12 frozen benchmark run; the pushed commit hash is the registration)

Method as for 3.6-3.11: rules fixed before the frozen runs; development half = 60 laws and blind half = 59 laws, split by SHA-256 of the dataset name (odd = blind); the blind half is counted once and never studied; Strogatz-14 is never used for design (report only); fixed scorer (#231). Baseline: released 3.11.0 (tag v3.11.0, DOI 10.5281/zenodo.24585019).

## Changes under test (four settings of `PIRRegressor`, each default False; the SRBench method `pir312` turns all four on, on top of the `pir311` configuration)

- **T1 `sum_terms`** Sum of terms, exact use only. y, or y^2 when y > 0 on all rows, written as a sum of 2 to 4 monomials. Pool: monomials of at most 3 inputs, exponents in {-2, -1, 1, 2, 3}, plus the constant. Search: beam orthogonal matching pursuit (width 3) on 2,000 fixed rows; the 6 supports with the lowest linear residual per target are refined by Gauss-Newton (analytic Jacobian, at most 100 evaluations, on the same 2,000 rows); exponents snapped to p/q with q <= 2, |p| <= 8q; coefficients refitted by least squares on up to 20,000 fixed rows; a coefficient within 1e-9 of a multiple of 1/12 is written as that fraction (form only). Accepted only if exact: max |pred - y| / max |y| < 1e-6 on all training rows, and lower than the current model's error. Runs only if the current model is not exact, n >= 2,000 and all inputs are positive. One BLAS thread inside the search. Fixed work limits only (no clock-based limit), so results do not depend on the machine.
- **T2 `dim_groups`** Dimensionless groups from the data, exact use only. A scaling symmetry (s, b) satisfies sum_i s_i dy/dlog(x_i) = b*y. Slopes at 1,500 fixed anchor points by local quadratic regression on 40 nearest neighbours in standardised log inputs (40,000 fixed rows); rows [slopes, -y] scaled to unit norm; right singular vectors with relative singular value < 2e-3 span the symmetries; reduced row-echelon form pivoting on the largest input-column entry, entries below 1e-3 set to 0, entries snapped to p/q with q <= 6. Groups = integer null space of S; prefactor M = particular solution of S m = b. Reduced problem y/M = f(groups) fitted by the same engine with the same settings except noise_tolerant=False and safeguard=False (no recursion). Order fixed: the 2^k orientation combinations (each group as found or inverted) in binary-counting order, starting with no group inverted and inverting the last group first; for each, target y, then y^2; the first exact result (max scaled error < 1e-6 on all training rows, back in the original variables) is accepted. Runs only if no exact model exists after T1, n >= 2,000, all inputs positive, at most 3 groups.
  - **T2a Output form for y^2 results.** With R = N/D the exact reduced fit of y^2 in the group variables: signs of N and D normalised so that N > 0 on all rows (if N or D changes sign on the rows, sqrt(R) is kept); then sqrt(N/D) is written N/sqrt(N*D), perfect-square factors of N*D are taken out of the root and cancelled against N, the overall sign is fixed on the data, and the expression is kept in the group variables. Form only (same predictions); chosen so the SRBench scorer can verify it (positivity, #235; disclosed).
- **T3 `root_merge`** Output form only, applied to the final model on every path. In each product, two or more factors with exponent +1/2 or -1/2 are merged into one square root (bases multiplied or divided). Adopted only if predictions on all training rows agree within 1e-9 x max|pred|; otherwise the model is unchanged. Extends W1a (3.11) from exact models to all final models.
- **T4 `comp_nondegenerate`** Non-degeneracy test for the noisy composition family (V-comp, 3.11). Applies only when composition would replace an answer already accepted by another noise-tolerant family (sep, exp, rat); then (a) a composition candidate that passes V6/W3/W4 must also beat the best single power law on the held-out rows by a paired z-score >= 3, d_i = r_ref,i^2 - r_comp,i^2, z = mean(d) / (sd(d)/sqrt(n)); the reference power law y = C * prod x^e over the positive inputs is fitted by least squares in y space on the training rows (log-linear start, at most 200 evaluations), and the reference is the better on the held-out rows of the free-exponent fit and the same fit with exponents snapped to p/q (q <= 4) and C refitted; (b) W5's 2% margin is not applied (composition competes on held-out MSE like the other families). If no other family has an accepted answer, the 3.11 choice is unchanged.
- **V9** unchanged: no new stage below 2,000 training rows (T1, T2 included).

Unchanged: every 3.6-3.11 stage and rule. With all four settings off, outputs are identical to 3.11.0 (checked on the final code before the frozen runs).

## What the development half already told us (disclosure)
All four changes were designed and checked on the development half, so it is no longer an independent test of them; the blind half is.
- T1 was chosen after reading the development formulas (PMLB metadata) of the laws unsolved by 3.11 (test_4, test_17, test_18 are sums of monomials). Its work limits were set after a development run (run B) was too slow; the limits do not change which laws are found (run C = run B: 3 gains, 0 lost).
- T2 was designed on synthetic copies of the six "group 2" development laws (formulas from PMLB metadata). The orientation order was added after I_15_3x failed in one orientation; T2a was added after the SRBench scorer rejected the first root forms.
- T3 extends W1a after I_47_23 kept separate roots on the noisy path (development runs).
- T4: a first version (W5 margin simply off, 3-4 Dec) lost 13 development laws at noise 0.1 and was rejected. The non-degeneracy test was then chosen on synthetic laws; the "only when replacing another family's answer" condition was added after development run F, in which test_9 (unsolved either way) fell from test R2 0.9998 to about 0.22 when the test removed the only accepted candidate. Z = 3 and q <= 4 were not tuned on development counts.
- Development-half results with the final rules (prototype code, env switches, identical behaviour to the settings checked on 5 synthetic cases): noise 0 (run D, T1-T3): 42 -> 49 on both seeds; T4 runs only in the noise-tolerant stage and every solved noise-0 law came from an exact stage; noise 0.001: 41/42 -> 42/42; 0.01: 40/42 -> 41/42; 0.1: 30/30 -> 32/32 (run G, all four); 0 laws lost in all 8 runs; no unsolved law dropped by more than 0.01 test R2 against the same code without T4. Black-box (seed 23654): all 120 model strings identical to 3.11; median test R2 0.436 both.
- The PMLB metadata of all Feynman datasets (development and blind) were downloaded to the cloud workspace used for design; only the formulas of named development laws were read. Blind-half formulas, names of unsolved blind laws and blind results were not looked at.
- A power cut on 9 Dec 2026 hibernated the laptop during development run G (noise 0.001); the processes resumed without restart; results unaffected, wall-clock times of the interrupted fits invalid.

## Scorer-related decisions (disclosed, no engine change)
- II_35_18 is found exactly by 3.11 but cannot be scored as solved for any output form (SRBench #238). No 3.12 change addresses it.
- I_30_5 is found exactly by 3.11 as `asin(...)`; the scorer's true model uses `arcsin`, parsed as an undefined function (SRBench #239). Decided by the author (10 Dec 2026): 3.12 does not change its output naming; counts are reported with this limitation.
- Output forms T2a and T3 are chosen so the scorer can verify them (#235); counts with and without the positivity assumption are reported where they differ.

## Pass rules (all must hold, else the failing settings stay off in the release configuration and the failure is reported)
1. Development half, both seeds (23654, 78901), noise 0 / 0.001 / 0.01 / 0.1: **0 laws lost** versus 3.11.0 (frozen 3.11 results, fixed scorer).
2. Black-box set (seed 23654): no dataset worse than 3.11.0 by more than 0.01 test R2.
3. Development half: no law unsolved by both versions has a test R2 lower than 3.11.0's by more than 0.01 (new in 3.12; it would have caught run F).
4. Gains and losses reported separately for the development and blind halves; the blind half run once.
5. Unit tests pass; with the four settings off, outputs are identical to 3.11.0.

## Not part of this pre-registration
test_8 (offset before separability), test_10 and I_26_2 (depth-2 nesting), I_50_26 (two terms sharing one argument), validated noisy use of T1 (test_17 at noise 0.001), the 2*pi k grid (rejected on development data), mixed-regime and small-data (< 2,000 rows) paths, printing `arcsin`.

## Strogatz-14 (report only)
Run once on the frozen code with the same driver as 3.11 (strog311.sh, method pir312); nothing is designed or tuned from it. With 300 training rows none of T1, T2 or the noise-tolerant stage runs (V9); T3 can change output forms only. Counts from SRBench's original scorer.

## Fit times
Reported only from the frozen runs, set up exactly as the 3.11 frozen runs (same driver structure and parallelism); prototype-run times are not quoted.

## Frozen run plan
1. Final code (settings only, no environment switches) and this file committed; unit tests and the flag-off identity check run on that commit; the commit pushed to branch v312-dev with the author's approval; record the hash.
2. Run on that exact commit, method pir312: development half, both seeds, four noise levels; black-box set; blind half once (counts only, then gains listed post hoc); Strogatz-14 report only.
3. Report counts by half, output-form gains (T2a, T3) separately from discovery gains, and counts with and without the positivity assumption where they differ.
4. If any pass rule fails, the setting(s) responsible stay off in the release configuration and the failure is reported.
