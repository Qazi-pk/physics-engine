# Changelog

## 3.13.0 — 2026-12-31

### Added (two settings of `PIRRegressor`, each `False` by default)
- **`noisy_sums`** (N1): sums of 2 to 4 monomials on noisy data, in y or in y^2. Beam orthogonal
  matching pursuit on 10,000 fixed rows, Gauss-Newton refinement, exponents snapped to p/q with
  q <= 2 and |exponent| <= 3; coefficient ratios and the overall scale snapped only within 3 standard
  errors; every term must be significant (paired z-score >= 3 when dropped); accepted only if the
  held-out MSE is within 1.05 x a flexible reference.
- **`noisy_groups`** (N2): dimensionless groups found on noisy data from one smooth global fit
  (polynomial in log inputs, analytic slopes at 1,500 fixed points), then y / M = f(groups) fitted by
  the same engine with its noise-tolerant stages. Fixed work limit: at most one group inverted at a
  time, single-input groups never inverted. Root results written in a scorer-verifiable form.
- **Placement (N0):** both run only as fallbacks, when no other noise-tolerant family (sep, exp, rat,
  comp) has accepted a form, and replace the current model only if better on held-out rows by a
  paired z-score of at least 3. Both need at least 2,000 training rows and positive inputs (V9).
- Tests: `tests/test_v313.py`. Pre-registration: `docs/PREREGISTRATION_3.13.md`.

### Unchanged
- With both settings off (the default) the output is identical to 3.12.0 (checked on the registered
  commit before the frozen runs); 64 unit tests pass.

### Verification (pre-registered, engine commit 27d92d0; own runs with SRBench's tools and fixed scorer #231)
- Feynman development half (60 laws), noise 0 / 0.001 / 0.01 / 0.1, seeds 23654 and 78901:
  0 laws lost in 8 of 8 runs; 23 law-runs gained (I.15.3x, I.16.6, I.34.14, test_4, test_17,
  test_18, I.15.3t once); no unsolved law with test R^2 lower by more than 0.01.
- Feynman blind half (59 laws, held back during development, run once): 0 lost in 8 of 8 runs;
  gains 0, 0, 3, 4, 3, 4, 3, 2 per run (19 law-runs). Laws gained (listed after the result was final),
  each recovered exactly on noisy data: II.36.38 and I.11.19 (noise 0.001, 0.01 and 0.1, both seeds),
  test_6 (4 of 8 runs) and test_7 (3 of 8 runs).
- All 119 Feynman laws, seeds 23654 / 78901: noise 0: 94 / 95 (unchanged); 0.001: 82 / 83 -> 91 / 93;
  0.01: 80 / 83 -> 88 / 91; 0.1: 66 / 64 -> 70 / 67.
- SRBench black-box (120 datasets): no dataset worse or better than 3.12.0 by more than 0.01 R^2.
- Strogatz-14 (report only): unchanged (300 rows is below the 2,000-row minimum).
- The run driver stopped once after the first development run (an exit-code check in the driver,
  not in PIR) and was restarted with finished laws skipped; the blind output log was later
  overwritten by mistake and its counts re-printed from the unchanged result files. No fit was
  rerun and no result was affected.

### Known limitations
- Both changes were designed on the development half, so its gains are not an independent test;
  the blind half is.
- No change at noise 0; at noise 0.1 gains are small (1 to 3 laws per run).
- Not covered: transformed or implicit sums (for example 1/y or sin y as a sum), small tables (the
  noise-tolerant stage needs at least 2,000 training rows).
- II.35.18 and I.30.5 are found exactly but cannot be scored as solved (SRBench issues #238, #239).
- Results are self-run with SRBench's tools, not official leaderboard results.

## 3.12.0 — 2026-12-14

### Added (four settings of `PIRRegressor`, each `False` by default)
- **`sum_terms`** (T1): exact laws that are a sum of 2 to 4 monomials, in y or in y^2 (monomials of at
  most 3 inputs, exponents in {-2, -1, 1, 2, 3}, plus a constant). Beam orthogonal matching pursuit on
  2,000 fixed rows, Gauss-Newton refinement, exponents snapped to p/q with q <= 2. Accepted only if
  exact (max relative error < 1e-6 on all training rows). Fixed work limits, no clock-based limit.
- **`dim_groups`** (T2): finds dimensionless groups from the data (scaling symmetries estimated from
  local slopes), reduces the problem to y / M = f(groups) and fits that with the same engine. Exact use
  only; at most 3 groups. Root results are written in a form the SRBench scorer can verify (T2a).
- **`root_merge`** (T3): output form only; square-root factors in a product are merged into one root,
  on every path, if predictions agree within 1e-9. Extends W1a (3.11) from exact models to all models.
- **`comp_nondegenerate`** (T4): on noisy data, a composition form may replace another family's
  accepted answer only if it beats the best single power law on held-out rows by a paired z-score of
  at least 3; W5's 2% margin is then not applied. Unchanged when no other family has an answer.
- `sum_terms` and `dim_groups` need at least 2,000 training rows and positive inputs, like V9.
- Tests: `tests/test_v312.py`. Pre-registration: `docs/PREREGISTRATION_3.12.md`.

### Unchanged
- With all four settings off (the default) the output is identical to 3.11.0 (checked on the final
  code before the frozen runs: 10 of 10 test fits); 61 unit tests pass.

### Verification (pre-registered, engine commit 5414e95; own runs with SRBench's tools and fixed scorer #231)
- Feynman development half (60 laws), noise 0 / 0.001 / 0.01 / 0.1, seeds 23654 and 78901:
  0 laws lost in 8 of 8 runs; 42 -> 49 on both seeds at noise 0.
- Feynman blind half (59 laws, held back during development, run once): 0 lost in 8 of 8 runs;
  gains 3, 3, 0, 0, 0, 0, 3, 1 per run. Laws gained (listed after the result was final), all new
  discoveries: II.36.38, test_6, test_7 (noise 0, both seeds); I.10.7 (noise 0.1, both seeds);
  I.15.10 and I.32.17 (noise 0.1, one seed).
- All 119 Feynman laws, seeds 23654 / 78901: noise 0: 84 / 85 -> 94 / 95; 0.001: 81 / 83 -> 82 / 83;
  0.01: 79 / 83 -> 80 / 83; 0.1: 61 / 61 -> 66 / 64.
- SRBench black-box (120 datasets): all 120 final models identical to 3.11.0; median R^2 0.436.
- Strogatz-14 (report only): unchanged (300 rows is below the 2,000-row minimum).
- The blind run was stopped once by the author (laptop needed elsewhere) and resumed with the same
  command; finished laws were skipped and the law in progress was refitted from the start.

### Known limitations
- All four changes were designed on the development half, so its gains are not an independent test;
  the blind half is.
- Gains at noise 0.001 and 0.01 are small (one output-form gain, I.47.23).
- II.35.18 and I.30.5 are found exactly but cannot be scored as solved (SRBench issues #238, #239).
- Results are self-run with SRBench's tools, not official leaderboard results.

## 3.11.0 — 2026-11-27

### Added
- Optional **composition family** (`PIRRegressor(composition=False)` by default): laws of the form
  y = C * M(A) * g(k * u), with M a monomial and g from a fixed library: exp(+-u), 1/(exp(u)-1),
  1/(exp(u)+exp(-u)), sin(u), sin(u)^2, cos(u), arcsin(u), arccos(u), log(u), 1/(1+u), tanh(u),
  1/sqrt(1-u^2); exponents of u snapped to simple fractions.
  - Exact data (W2): tried only when no earlier stage is exact.
  - Noisy data: inside the noise-tolerant stage with its validated acceptance (W3: validation MSE
    <= 1.02 x unsnapped and <= 1.05 x best reference; W4: R^2 >= 0.5; W5: replaces another accepted
    family only if held-out MSE < 0.98 x theirs; V9: at least 2,000 training rows).
- **Readable output forms** for exact models (W1): merge square roots of monomials (W1a) and
  perfect squares under a root (W1b); a rewrite must evaluate identically and use no more operations.

### Unchanged
- With `composition=False` (the default) output is identical to 3.10.0: 24 of 24 test fits identical
  (12 development laws, noise 0 and 0.01); 54 unit tests pass.

### Verification (pre-registered, engine commit 97b1593; own runs with SRBench's tools and fixed scorer #231)
- Feynman development half (60 laws), noise 0 / 0.001 / 0.01 / 0.1, seeds 23654 and 78901:
  0 laws lost in 8 of 8 runs; +3 to +6 per run.
- Feynman blind half (59 laws, held back during development, run once): 0 lost in 8 of 8 runs;
  +2 to +5 per run. Laws gained (listed after the result was final): II.35.21 (8 of 8 runs),
  I.41.16 Planck's radiation law (6 of 8), III.4.33 (5), II.11.27 (4), III.15.12 (3), I.27.6 (2), I.34.1 (1).
- All 119 Feynman laws at noise 0: 75 (3.10.0) -> 84 / 85 (3.11, composition on).
- SRBench black-box (120 datasets): no dataset worse by more than 0.01 R^2; median R^2 unchanged (0.436).
- Strogatz-14 (report only): unchanged (300 rows is below the 2,000-row minimum of the noisy stage).

### Known limitations
- Most gains depend on noise level and seed (2 seeds); only II.35.21 is gained in every run.
  III.4.32 is not stable across noise levels.
- Two development-half gains (II.21.32, I.47.23) are clearer output forms of laws 3.10 already had,
  not new discoveries.
- No change on small datasets (fewer than 2,000 rows) at noise > 0, and no gain on black-box data.
- Results are self-run with SRBench's tools, not official leaderboard results.

## 3.10.0 — 2026-11-12

New opt-in **noise-tolerant stage**, `PIRRegressor(noise_tolerant=True)`
(default `False`). All earlier stages accept a law only if it reproduces the
training data exactly, which noisy data never does. Rules fixed before benchmarking (V1–V9 in
`physics_engine/discovery/noise_tolerant/stage.py`):

- **When** (V1): only if no model so far is exact; an exact model is never
  replaced. It runs after the late separability pass and before the safeguard.
- **Families** (V3): separable `C*M(A)*h(B)` (a monomial times a short sum of
  power or sin/cos terms, or its root, square or inverse); power law times
  `exp` of a short sum of monomials; and short rationals `P/Q` (up to 5 inputs).
- **Validated acceptance** (V2, V4–V6): coefficients fitted in y space on 75% of
  up to 20,000 training rows; exponents and coefficient ratios snapped to
  simple fractions within 3 standard errors; accepted only if snapping costs
  less than 2% held-out error and the form predicts the held-out 25% within 5%
  of a flexible reference model.
- **Replacement** (V7): the best accepted form replaces the current model only
  if it predicts the held-out rows better.
- **Minimum data** (V9, amendment): the stage needs at least 2,000 training
  rows. Added after the first black-box check failed on a 100-row dataset,
  where it judged on about 19 held-out rows.
- **Output forms** (V8): written so that SRBench's scorer can verify them
  without assuming positive variables (SRBench issue #235): exact roots as
  monomials, a dominant term pulled out of a root, common factors out of sums.
  Each rewritten form is checked numerically against the fitted model.
- Tests: `tests/test_noise_tolerant_v310.py`.

## 3.9.0 — 2026-11-03

Separability (still opt-in, `separability=True`) recovers more laws. Rules fixed
before benchmarking (R5–R8 in `physics_engine/discovery/separability/stage.py`):

- **Sign-changing targets** (R5): when y takes both signs, splits are detected
  with a log-free derivative test, y·∂²y/∂a∂b − (∂y/∂a)(∂y/∂b) = 0, instead of
  the log|y| cross-term test (new module `separability/signaware.py`).
- **Reciprocal terms** (R6): the additive extraction retries with a constant and
  1/x terms when the 3.8 terms are not exact (e.g. 1/r2 − 1/r1).
- **Late pass** (R7): if nothing is exact after the gates, separability runs again
  with two more solvers for a factor h: h^±2 as a short sum of power terms
  (relativistic roots such as 1/√(1 − v²/c²)), and a small sin/cos library.
  Exact acceptance is unchanged; it runs after the gates, so it never displaces
  an exact rational or exponential form.
- **Readable forms**: a dominant monomial is pulled out of a root and roots of
  positive factors are merged, only if the result re-verifies numerically
  (e.g. `c**2*m/sqrt(1 - v**2/c**2)`).
- **Fix** (R8): the final check evaluates the verified model string; before, a
  correct product could be rejected because its factors printed fewer digits
  than they hold.
- Tests: `tests/test_separability_v39.py`.

## 3.8.0 — 2026-10-30

- `PIRRegressor(separability=False)`: optional separability stage. If the
  engine's model is not exact, PIR tests whether `y = g(A) * h(B)` for a split
  of the inputs into groups A and B, solves g and h separately (recursively),
  and accepts the product only if it reproduces the training data **exactly**
  (max relative error < 1e-6) and beats the engine. Off by default, so 3.7
  behaviour is unchanged. Rules fixed before benchmarking:
  - detection by a deterministic cross-term test (quadratic fit of log|y| on
    the centred log-inputs; a split is multiplicative if its cross terms
    account for less than 0.5% of the spread of log|y|); at most 10 inputs;
  - inseparable variables are grouped into blocks, and the split "single
    variables | multi-variable blocks" is tried first;
  - at most 4 extraction attempts (a count, not a clock, so results do not
    depend on machine speed), each on a fixed 5,000-row subsample; the exact
    acceptance check uses all rows.
- New subpackage `physics_engine/discovery/separability/`.
- Order of stages: engine → separability → gates → safeguard.
- Tests: `tests/test_separability_crossterm.py`.

## 3.7.0 — 2026-10-25

- `PIRRegressor(safeguard=False)`: optional safeguard after the engine and the
  gates. If the formula's training R² is below 0.999 and a ridge-regression
  linear model is better by more than 0.05 (5-fold cross-validated, so scored
  honestly against an in-sample formula), the linear model is returned; if both
  are worse than predicting the mean, the mean is returned. Rule fixed before
  benchmarking; off by default, so 3.6 behaviour is unchanged.
- `exp` gate: skipped when its candidate pool would exceed 30,000 terms (about
  10 or more inputs). Previously it could exhaust memory on wide data. Every
  Feynman dataset (at most 9 inputs, 24,836 terms) is unaffected.
- Column names that are not valid Python identifiers (e.g. `inv-nodes`) get a
  safe name (`inv_nodes`) in the model string, so it can always be parsed.
- The engine no longer writes `debug_franka.log` into the working directory;
  set `PIR_DEBUG_LOG=<file>` to get that diagnostic log.
- Tests: `tests/test_v37.py`.

## 3.6.0 — 2026-10-19

- `PIRRegressor(gates=...)`: optional fallback gates after the main engine —
  exact rational (`P/Q`), exact exponential, and noise-tolerant power-law
  (exponents snapped to simple fractions). Off by default; with `gates=None`
  behaviour is unchanged from 3.5.
- New modules `physics_engine/discovery/rational_gate.py`, `exp_gate.py`,
  `noisy_gate.py` (numpy, sympy and the standard library only).
- Tests (`tests/test_gates.py`) and GitHub Actions CI.
- README rewritten for users; previous packaging notes moved to
  `docs/PACKAGING.md`. Added `CITATION.cff`, `CHANGELOG.md`, `CONTRIBUTING.md`.
- Package metadata: author, project URLs now point to this repository.

## 3.5.0

- Core dependencies (sympy, scikit-learn) made required; `.so` package data;
  version used by the SRBench `pir` method.
