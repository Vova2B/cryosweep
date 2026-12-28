# Hall (`hall`, `hall_tdep`)

Linked from [SKILL.md](../SKILL.md). Branch-resolved anomalous Hall: [hall-ahe.md](hall-ahe.md).

## Choosing --hall-channel on an unfamiliar file

The Hall bridge is the one whose resistance is odd in B (sign flips with field). The GUI
auto-detects it; the CLI does not — but `cryosweep analyze <file>` (as resistivity) runs
the same detector when the file contains field sweeps: `data.excluded_hall_channel` is the
detected Hall-wired bridge (`excluded_hall_source: "detected"`). On a pure
temperature-sweep file nothing can be detected — the channel must come from the
measurement notes; do not guess.

## Hall: one point per LOOP INSTANCE, not per temperature

A file can hold the same temperature measured more than once (a second series, another
excitation, a repeat after a pause). Each is a separate point — **several `points[]` can
share one `temperature`**. Tell them apart by `loop_index` (0, 1, … in time order),
`t_start_h` / `t_end_h` (hours after the file's first timed row) and
`n_loops_at_temperature`; `derived_flags` carries `repeat_loop_at_temperature` and the result
a warning listing the temperatures. Never key Hall points by temperature alone. A short
instance (e.g. a short block of rows before a long pause) is reported, flagged, not
dropped — it typically has `antisym_r_h_missing`. `--combine-repeat-loops` merges the
instances at a temperature into one point only when the reported excitation matches and
their even parts agree within noise (`repeat_loops_combined`); a refused merge leaves them
apart with `repeat_loops_excitation_mismatch` or `repeat_loops_offset_mismatch`. In `<stem>.points.csv` the appended columns are
`loop_index`, `n_loops_at_temperature`, `t_start_h`, `t_end_h`; `.hall_ladder.csv` has
`loop_index`. Plot series of a repeated temperature are keyed `<T>K#<loop_index + 1>`.

## exit codes and derived_flags

Hall has its own gate/decline vocabulary beyond the generic exit-code table in [envelope.md](envelope.md).

- **Missing `--thickness` gates** (`status: "gated"`, **exit 10**) rather than degrading
  silently — R_H = slope × thickness, so without it the analyzer has only a slope. The
  `gate[]` entry names `--thickness` as the remedy; slope-only points still ship in `data`.
- **Low resolved-fraction or fit-quality lowers `status` to `"low_confidence"` (exit 11)**
  where it used to read `"ok"`: `confidence = min(fit_quality, resolved_fraction)`, so a
  noise-dominated file that used to report a confidence of 1.0 by construction can now exit
  11. `confidence_parts = {fit, resolved}` names which ceiling binds; `fit: null` means no
  point had enough antisym pairs for r² to survive the zero-degrees-of-freedom rule (a
  meaningful `null`, not a missing number).
- **`carrier_n` / `carrier_type` / `mobility` reading `null` is not an error and not missing
  data** — read `derived_flags` on the point before concluding the tool failed:

  The first four flags and the four hall_tdep odd-part flags at the end say why something
  was WITHHELD; the ladder and loop-instance flags in between describe a reported R_H and
  withhold nothing. Both live in `derived_flags`, so check which kind you have
  before concluding a value is missing.

  | flag | withholds? | meaning | what to do |
  |---|---|---|---|
  | `antisym_r_h_missing` | yes | Stage B produced no R_H at all (Stage C has nothing to derive from) | check field coverage / `--hall-channel`; R_H_raw (Stage A) is still visible for transparency |
  | `r_h_unresolved` | yes | R_H exists but σ ≥ \|R_H\| — the decline rule in [declines.md](declines.md) | more/better field points, or accept the withheld quantities are not resolvable on this data |
  | `rho_xx_no_zero_field` | yes | a longitudinal source was supplied but has no \|H\| < 50 Oe row within `temp_interval` of this Hall setpoint | widen `--temp-interval`, or accept mobility is not available at this T |
  | `rho_xx_channel_missing` | yes | the longitudinal channel's resistivity column is absent from the file — a DIFFERENT problem from the row above, never conflated with it | check `--long-channel` / `--long-file` |
  | `window_sensitive` | no | the field-window ladder's spread exceeds max(3σ, 5% of the full-window \|R_H\|) — the fit window moves R_H | report the spread alongside R_H; do not average it away |
  | `ladder_incomplete` | no | fewer than TWO ladder rungs resolved — **no spread is reported at all** | treat R_H as unreplicated across windows; do not read a `null` spread as "stable" |
  | `ladder_thin` | no | exactly two rungs resolved — a spread IS reported, but only between the two widest windows, not the full ladder | read the spread as a lower bound: two windows cannot show a trend, so quote it without implying the ladder converged |
  | `repeat_loop_at_temperature` | no | this temperature was measured in more than one loop instance; this point is ONE of them | identify it by `loop_index` / `t_start_h`; do not average instances unless you know they are the same measurement |
  | `repeat_loops_combined` | no | `--combine-repeat-loops` merged `n_loops_at_temperature` instances whose even offsets agreed | say the point is a combination |
  | `one_sided_sweeps_joined` | no | two same-session pieces at one temperature, at least one reaching only one field sign, were joined so the loop could be antisymmetrised (never across a time gap) | normal for loops measured in halves; check `t_start_h`/`t_end_h` if the pieces were far apart |
  | `repeat_loops_offset_mismatch` | no | `--combine-repeat-loops` was asked for but the even parts differ beyond noise — instances kept apart | treat as separate measurements |
  | `repeat_loops_excitation_mismatch` | no | `--combine-repeat-loops` was asked for but the reported excitation differs by more than 10 % — instances kept apart | treat as separate measurements |
  | `odd_part_nonlinear` | yes (hall_tdep) | R_asym/B differs between the \|B\| values at this T beyond `hall.tdep_linearity_rel_tol` (or 3× the per-field instrument σ): anomalous Hall (ferromagnet) or several carrier types — R_H is not R₀ | do not quote n; report `rho_xy_odd_ohm_m` per \|B\| instead. Separating R₀ from the anomalous term needs M(B, T) and is not done |
  | `odd_part_nonlinear_in_file` | yes (hall_tdep) | this T is linear or untested, but the odd part is non-linear at another T of the file (a ferromagnet's paramagnetic odd part is linear with slope R₀ + R_s·χ) | only for a sample known to be non-magnetic: `--config` `{"hall": {"tdep_pointwise_linearity": true}}` |
  | `odd_linearity_untested` | yes, opt-in (hall_tdep) | single \|B\| here and `hall.tdep_require_linearity` is set | measure more fixed fields |
  | `pair_mixes_runs` | yes (hall_tdep) | a ±B pair at this T mixes warming and cooling, different drives, or several ramps merged into one field curve — see `point.pair_flags` / `pair_checks` | re-measure ±B in the same direction and drive, or accept explicitly with `--allow-mixed-pairs` (flags stay on the point) |

  **hall_tdep odd part.** Every point publishes the antisymmetric part per |B| whether or not
  n is derived: `odd_fields_T`, `odd_slopes_ohm_per_T` (R_asym/B), `rho_xy_odd_ohm_m`
  (`<stem>.odd_part.csv`, Ω·m and Ω·cm columns), plus `odd_linearity` (`linear` / `nonlinear` / `untested` — one
  |B| cannot test it, and an `untested` point publishes n only because nothing in the file
  says otherwise), `odd_slope_rel_spread`, `pair_flags` and `pair_checks` (per pair:
  `directions`, `excitation_uA`, `runs_pos`/`runs_neg`, `time_separation_h`). Result flags
  `odd_part_nonlinear` and `pair_mixes_runs` say either happened anywhere.

  `ladder_incomplete` and `ladder_thin` are mutually exclusive and say opposite things — "no
  answer" vs "a weakly-based answer" — never read one as the other.
