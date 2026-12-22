# PIR 3.13 pre-registration (approved by the author on 22 Dec 2026; binding once its commit is pushed to GitHub (branch v313-dev) before any 3.13 frozen benchmark run; the pushed commit hash is the registration)

Method as for 3.6-3.12: rules fixed before the frozen runs; development half = 60 laws and blind half = 59 laws, split by SHA-256 of the dataset name (odd = blind); the blind half is counted once and never studied; Strogatz-14 is never used for design (report only); fixed scorer (#231). Baseline: released 3.12.0 (tag v3.12.0, DOI 10.5281/zenodo.25195430) with the 3.12 SRBench configuration (pir312).

## Changes under test (two settings of `PIRRegressor`, each default False; the SRBench method `pir313` turns both on, on top of the `pir312` configuration)

Both are noise-tolerant (stage V) families that run as **fallbacks**:
- **N0 Placement.** They are tried only when no other stage-V family (sep, exp, rat, comp) has accepted a form, after those families, in the order sums then groups. A candidate from them replaces the current model only if it is better on the stage-V held-out rows with a paired z-score >= 3 on squared errors (d_i = r_cur,i^2 - r_new,i^2, z = mean(d) / (sd(d)/sqrt(n))); among accepted fallback candidates the lower held-out MSE wins. Stage-V rows, split and V9 (at least 2,000 training rows) unchanged. All inputs must be positive.

- **N1 `noisy_sums` (sums of monomials on noisy data).** Target y, or y^2 when y > 0 on all rows, written as a sum of 2 to 4 monomials (pool and beam orthogonal matching pursuit as T1, beam width 5, on 10,000 fixed training rows; supports refined by Gauss-Newton as T1 on the same rows, the 12 with the lowest linear residual per target). Exponents snapped to p/q with q <= 2 and |exponent| <= 3; supports with fewer than 2 terms dropped. On the stage-V rows: coefficients fitted by least squares on the 75% rows; ratios to the largest coefficient snapped to p/q (q <= 6) if within 3 standard errors (delta method) plus 1% of the ratio, else the candidate is dropped; one overall scale refitted (for y^2 targets: sqrt(scale) fitted to y in y space), snapped to p/q (q <= 6) if within 3 standard errors; snapping may cost at most 2% of held-out MSE. Selection: the fewest terms among candidates within 2% of the best held-out MSE whose every term is significant (dropping it and refitting the rest raises the held-out squared error with a paired z >= 3). Accepted only if held-out MSE <= 1.05 x the flexible reference (vcomp._generic_ref, as V6).

- **N2 `noisy_groups` (dimensionless groups on noisy data).** Scaling symmetries from one smooth global fit: a polynomial of degree 5 (degree 4 if more than 4 inputs) in standardized log inputs, fitted by least squares on up to 40,000 fixed rows; its analytic gradients dy/dlog x_i at 1,500 fixed anchors; rows [gradients, -fitted y] scaled to unit norm; the number of symmetries r is set by the last gap of ratio >= 8 between successive singular values (none: stop). Reduced row-echelon form of the r null vectors pivoting on the largest entry, entries below 0.02 set to 0, entries snapped to p/q (q <= 6); groups and prefactor M as T2; at most 3 groups and fewer groups than inputs. Reduced problems y/M = f(groups) and (y/M)^2 fitted by the engine with the same settings, noise-tolerant stages on, safeguard off and no group search (no recursion). **Work limit (counted):** orientations tried are: no group inverted, then each group that is not a single input inverted on its own (a single-input group is never inverted; at most one group inverted at a time); for each, target y then y^2. A y^2 result is rewritten in the group variables in a sign-aware root form (perfect-square factors out of the root, sign matched to the data on more than 99% of rows; the candidate is dropped if this is not possible). Back-substituted; the candidate with the lowest stage-V held-out MSE is accepted only if <= 1.05 x the flexible reference.

Unchanged: every 3.6-3.12 stage and rule. With both settings off, outputs are identical to 3.12.0 (checked on the final code before the frozen runs).

## What the development half already told us (disclosure)
Both changes were designed and checked on the development half, so it is no longer an independent test of them; the blind half is.
- Target laws were chosen by reading the development results of 3.12: the seven laws solved at noise 0 only (I_15_3t, I_15_3x, I_16_6, I_34_14 by T2; test_4, test_17, test_18 by T1) and their PMLB formulas. Cloud prototypes used synthetic copies of these laws (formulas and ranges from PMLB metadata).
- Development version A (both as ordinary stage-V families) gained 5 / 4 laws at noise 0.01 but lost 2 / 3 laws (III_10_19, I_14_3, I_44_4, test_5) through output forms the scorer could not verify; this produced rule N0 (fallback only, z >= 3) and the 2-term minimum. Version B (with N0): 24 development law-runs gained, 0 lost, no unsolved test R2 drop > 0.01 in 8 of 8 runs; but 2.5x the fit time (two runs in parallel). The work limit in N2 was then designed from the costliest development laws (test_11, test_8 and others); with it (version C, one fit at a time, noise 0.01): 41 -> 46 and 42 -> 46, the same gains as B, 0 lost, total fit time +5% and +8% vs 3.12.
- Black-box pre-check of version C (commit d85f732, seed 23654, finished 22 Dec 00:21 PKT): 120 datasets compared, 0 worse by more than 0.01, 0 better; all 120 output models identical to 3.12; median R2 0.4361 -> 0.4361; fit time median 13 -> 13 s, max 960 -> 1054 s. The frozen black-box run (pass rule 2) therefore repeats a check already seen once.
- Exponent limit |a| <= 3 and the y-space scale fit were added after cloud checks on test_4 (a wrong 4-term form at 10% noise; a scale biased by squaring the noisy target). Z = 3, the 1.05 and 2% margins and the gap ratio 8 follow earlier V rules or were set on synthetic data, not tuned on development counts.
- The PMLB metadata of all Feynman datasets are in the cloud workspace; only formulas of named development laws were read. Blind formulas, names of unsolved blind laws and blind results were not looked at.

## Scorer-related decisions (disclosed, no engine change)
- II_35_18 (#238) and I_30_5 (#239, `asin`) as in 3.12; 3.13 does not change output naming.

## Pass rules (all must hold, else the failing settings stay off in the release configuration and the failure is reported)
1. Development half, both seeds (23654, 78901), noise 0 / 0.001 / 0.01 / 0.1: **0 laws lost** versus frozen 3.12 (fixed scorer).
2. Black-box set (seed 23654): no dataset worse than frozen 3.12 by more than 0.01 test R2.
3. Development half: no law unsolved by both versions has a test R2 lower than 3.12's by more than 0.01.
4. Gains and losses reported separately for the development and blind halves; the blind half run once.
5. Unit tests pass; with both settings off, outputs are identical to 3.12.0.

## Not part of this pre-registration
Transformed and implicit sums (test_8, I_26_2, test_10, test_14, test_16, test_20, I_50_26, Fermi-Dirac type), printing `arcsin`, the Planck demo-table issue, noise-0.1 robustness of other families, small-data paths.

## Strogatz-14 (report only)
Run once on the frozen code with the same driver as 3.12 (strog312.sh, method pir313); nothing designed or tuned from it. With 300 training rows the noise-tolerant stage does not run (V9).

## Fit times
Reported only from the frozen runs, set up exactly as the 3.12 frozen runs (one fit at a time for Feynman; black-box 2 jobs in parallel).

## Frozen run plan
1. Final code and this file committed; unit tests and the settings-off identity check run on that commit; the commit pushed to branch v313-dev with the author's approval; record the hash.
2. Run on that exact commit, method pir313: development half, both seeds, four noise levels; black-box set; blind half once (counts only, then gains listed post hoc); Strogatz-14 report only.
3. Report counts by half and gains by stage.
4. If any pass rule fails, the setting(s) responsible stay off in the release configuration and the failure is reported.
