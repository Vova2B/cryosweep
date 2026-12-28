# Keyed real-data gate (`--require-real-data-keys`)

## Added

- `tools/suite_report.py --require-real-data-keys PATTERNS` (comma-separated fnmatch
  patterns, e.g. `"fm_*"`). Fails on any keyed skip, and on a pattern with no keyed tests
  once the checkout has a keyed module (`tests/**/test_realdata_*.py`; before that, zero
  keyed tests is a note and the gates pass); the block's real-data line then reads
  `RAN (keyed fm_*) — N keyed ran, 0 keyed skipped; M other local-only skips` or
  `NOT RUN (keyed fm_*) — <reason>`. Without the flag the block is byte-identical to before.
- Keyed tests: `require_real_keyed(request, key)` in `tests/core/conftest.py` records the key
  as the junit property `real_data_key` before it can skip; `assert_within_sigma(actual,
  expected, sigma, k, label)` reports `label: Δ = +x.xx σ (limit k)` and never a value.
- `tools/real_data_required_keys.txt` lists this phase's key patterns (`fm_*`).
- `tests/core/test_keyed_real_data_convention.py` checks every `test_realdata_fm_*.py`
  statically in CI: it calls `require_real_keyed(`, uses no `approx(`, names no `.csv`/`.dat`.
- Foreign-import guard: both conftests stop the run with exit code 4 when `cryosweep_core`
  is imported from outside the checkout, naming both paths (override
  `CRYOSWEEP_ALLOW_FOREIGN_IMPORT=1`); the pytest header prints `cryosweep_core.__file__`.
- `.gitignore`: `real_data_fixture_keys.json`, `real_data_oracle.json`.

## Changed

- **Skip ceiling arithmetic (always, CI included).** A keyed test (a key matching
  `tools/real_data_required_keys.txt`) skipped because its own local-only file is absent no
  longer counts toward `--max-skipped`; the summary prints `keyed: N skipped (local-only; not
  counted toward --max-skipped), M ran`. The block's `suite` line still reports every skip.
  A keyed test skipped for any other reason, and a test in a `test_realdata_*` module without
  a key, now fail the gate.
- **Release rule** (`tools/check_pr_verification.py`): on a `release*` branch the real-data
  line must be `RAN — …` or `RAN (keyed <patterns>) — N keyed ran, 0 keyed skipped` with
  N > 0 and patterns covering `tools/real_data_required_keys.txt`. Any other text starting
  with `RAN` is no longer accepted. The heading, the required lines and the ceiling are
  unchanged.

## Known issues

- No keyed test exists yet: until the anonymised `fm_*` fixtures and their keyed module land,
  `--require-real-data-keys "fm_*"` reports `NOT RUN (keyed fm_*) — no keyed tests collected`
  as a note (gates PASS). The first keyed module switches that state to a failure by itself;
  a release needs a RAN in both states.
