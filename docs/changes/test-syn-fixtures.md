# Synthetic oracle fixtures, keyed baseline and distance-from-real guard

## Added

- `tests/core/fixtures/make_syn_fixtures.py` and `_synth_io.py`: a deterministic generator for
  seven synthetic QD-format fixtures (`syn_hall_fm`, `syn_hall_repeat`, `syn_hall_comp2`,
  `syn_film_hall`, `syn_mr_fm`, `syn_vsm_detach`, `syn_vsm_orient`). Models: Weiss mean-field
  magnetisation with hysteretic loop branches; longitudinal resistivity with a phonon term
  that plateaus at low T (so RRR is a physical ρ(300 K)/ρ0), spin-disorder, domain
  (butterfly), MR-peak and orbital terms and Hall pickup; Hall R0·B + ρ_AHE·m; per-loop drift
  (linear, and one quadratic loop), clipped Gaussian noise, thermal lag (one lag strong
  enough to show on the Hall channel), compliance that sets in inside the two named loops,
  mixed currents, a collapsed-current block, jumps, a sweep that starts at a finite field;
  VSM collapse well clear of the switching field, detached quadrature, dip, orientation
  change with a hard-axis part. Generic parameters in a role-tagged `PARAMS` table; `ROLES`
  exports every number (role "none" entries by name).
- One `*.truth.json` per fixture and `syn_fixtures.manifest.json`. Per loop: pattern, initial
  state, start field, branch point counts, the apparent paramagnetic Hall coefficient
  (`R_H_apparent`: R0 plus ρ_AHE·χ) and even MR, the high-field AHE fit (window, slope,
  intercept, model ρ_AHE), per-channel thermal-lag labels (`flag` only where the lag moves
  the noiseless signal by at least the margin in channel sigmas, `undetectable` otherwise),
  per-channel butterfly labels, drift and drift class against the butterfly gate, reversal
  labels on the offset-grid loops, the reference-channel pickup; for VSM loops the
  high-field slope with its model terms. Events and ramps carry their expected outcome. The
  Curie–Weiss truth is the Weiss model (C, θ = T_C, μ_eff, χ0), with the plain 1/χ refit kept
  for comparison; the RRR truth is ρ(300 K)/ρ0 with a tolerance derived from the endpoint
  span. Each states its method.
- Deterministic numerics: only correctly rounded operations (`+ − × ÷`, `math.sqrt/fsum/
  floor/ceil/ldexp/frexp/isfinite/copysign`); hand-written `exp`, `log`, `tanh`, `expm1`,
  real powers; an xorshift64* integer RNG with an exact Irwin–Hall Gaussian; an LF/latin-1
  writer that refuses NaN/inf and normalises −0.
- `tests/core/test_syn_fixtures.py`: byte regeneration of fixtures, truth and manifest; LF and
  size budgets; truth vocabularies and consistency; AST lints (no `**`, `pow` in any form,
  builtin `sum`, aliased or non-allow-listed `math`, numpy/`random`/`statistics`/`operator`/
  `importlib`/`cryosweep_core` imports, iteration over sets or set-typed names; no float
  constant outside `PARAMS`/`ROOT_CONSTS` in any generator function); the numerics against
  `math`; and the current analysis against the truth (Hall-wired channel excluded,
  paramagnetic R_H within k·σ, even MR at B_max, physical RRR within the derived tolerance,
  the modified Curie–Weiss fit against the model within k·σ, loop-instance counts).
- CI job `syn-regeneration`: standard library and pytest only, regenerates and compares on
  ubuntu with Python 3.13 and Python 3.14 and on macOS (ARM) with Python 3.12.
- `tests/core/conftest.py`: `real_oracle()`, `require_oracle_entry(request, key, entry)`
  (records the key, skips without the data file, fails on a missing or wrong-version oracle
  or a missing entry) and a `pytest_runtest_makereport` sanitiser that reduces a failure
  report of a `test_realdata_*` test to the assertion label or
  `"<ExceptionType> (details suppressed)"` and drops its captured output.
- `tests/core/_analysis_signature.py` and the keyed module `test_realdata_fm_baseline.py`
  (one test per local data key: source digest, then the analysis signature of every row
  window against the local baseline, compared by first differing path).
- `tests/core/_fm_guard.py` and the keyed module `test_realdata_fm_guard.py`: the
  distance-from-real guard — role proximity and completeness (every commit's `PARAMS`, read
  statically, and the tip's `ROLES`), a number net (glued, decimal-comma, e-notation and
  `×10^n` spellings, alternate-unit decades, context-gated short forms, integers with a unit
  or role context), copy detection in every text blob (exact and rounded cells), binary and
  oversize blobs blocked unless listed, sets, protocol fingerprints, identity text including
  the substitution series and dates in prose. Hits on lines the scrubbed base already carries
  are counted, not blocking; only new warnings are reported, within a small budget. All
  reference values, thresholds and the ref policy are in the local oracle; the same module,
  pinned locally, serves a pre-push hook that maintainers install by hand and that refuses
  superseded refs.

## Changed

- `tests/core/test_keyed_real_data_convention.py`: every test function starts with
  `require_real_keyed(` or `require_oracle_entry(`; keyed modules disable assertion rewriting
  (`PYTEST_DONT_REWRITE`); numeric literals only 0–3 or module-level `K_*`; no digit in a
  non-docstring string literal; the sanitiser is tested with `-l --tb=long`, a raising helper
  and captured output.
- `tests/core/test_suite_report.py`: the pre-F0 case ("zero keyed tests is a note") now builds
  its own checkout without a keyed module, since this one has keyed modules.
- Comments and docs that quoted measured numbers from measurement files now describe them in words
  (`docs/physics-reference.md`, `KNOWN-ISSUES.md`, `cryosweep_core/io/export.py`,
  `cryosweep_core/analyzers/hall.py` and a few test comments); no behaviour changes.
- CONTRIBUTING ("Synthetic fixtures and local real-data tests") and CLAUDE.md: real data
  stay local; how to regenerate, how keyed modules, the guard and the hook work, and the
  bypasses the hook cannot see.

## Known issues

- The segmenter's activity window trims the first readings of a temperature ramp that
  follows a field change; `syn_mr_fm` holds the field at zero before its ρ(T) ramp to keep
  the low-T end, and records the hold as a truth event. A fix belongs to the segmenter.
- The realism of messy measurement files (irregular protocols, operator interventions) is
  covered only by the local keyed tests; the synthetic set covers the cases its truth names.
- Truth labels for analyses that later PRs implement (thermal lag, butterfly, drift classes,
  reversal, AHE, high-field slope, event classifications) are in the truth files now; their
  assertions arrive with those PRs.
