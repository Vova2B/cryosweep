# Changelog

## [Unreleased]

### Changed

- **Curie-Weiss fits are drawn as one line from 1/χ = 0 to the top of the data.** On
  `inverse_chi` each fit (Curie-Weiss, and the dashed grey modified Curie-Weiss) now starts
  where it reaches 1/χ = 0 — at its own θ, which may be negative — and runs to the highest data
  temperature as one solid line; the dotted continuation is gone. The y-axis is framed on the
  data and on 0, so the start point stays visible and an overshooting curve runs off the
  frame instead of squeezing the data (user limits still win). Every VSM `inverse_chi` figure
  changes accordingly. Results saved before this change keep the previous drawing.
- **The modified Curie-Weiss fit is unit-invariant.** It is now fitted on χ / median|χ| and
  rescaled. Before, in SI χ₀ stayed at its 0.0 starting value: on the multi-field example θ
  came out −67.0 K in SI against −173.3 K in CGS; both now give −173.3 K. CGS values move in
  the 5th–6th significant digit on well-conditioned fits, more on ill-conditioned ones (one
  real file whose modified fit has r² < 0 moved θ from −2.5×10⁵ to −2.8×10⁵ K — it is now
  declined, below). Windowed SI fits now fail where the CGS fit fails; they used to
  "succeed" with χ₀ stuck at 0.
- **Modified Curie-Weiss parameters that are not measurements are declined** (owner call): a
  parameter pinned at a fit bound or with σ ≥ |value| is `null` in JSON and blank in CSV, with
  `<param>_at_bound` / `<param>_unresolved` in `quality_flags`; μ_eff goes with C. With θ or C
  declined no modified curve is drawn or exported. On the public examples χ₀ is unresolved
  (the synthetic data have none), so χ₀ is blank there and the figure reads "χ₀ unresolved".
- **Unphysical plain Curie-Weiss fits are flagged**: C ≤ 0, θ inside the fit window, or θ below
  −T_max of it is a quality flag (`C_nonpositive`, `theta_in_window`, `theta_out_of_range`),
  the status is `low_confidence`, and the curve is drawn over the window only. μ_eff is null
  for C ≤ 0 (it used to be NaN). None of these fires on any example or real file without a
  window.
- **`FitResult.params` / `sigma` values are number-or-null in the JSON schema, for every
  probe.** Only the VSM modified Curie-Weiss fit produces null today (a declined parameter);
  anything that formats fit values must handle null.
- **A flagged plain Curie-Weiss fit carries its flags on every surface**: a `quality_flags`
  row (model `curie_weiss`) in `derived.csv`, a `flags` column in `fit_params.csv` when it has
  no ladder columns (an unflagged file keeps its four columns), and a "Curie-Weiss flags" row
  in the GUI table.
- **Flags reach the figure and the report**: the legend label and the annotation of a flagged
  Curie-Weiss or modified fit carry the flag (e.g. "modified CW (θ out of range)"); the VSM
  report adds the modified fit with its flags and lists the warnings. A modified fit declined
  for θ or C reads "modified CW declined (<flag>)" in the annotation.
- **Inside a user window the Curie-Weiss ladder skips rungs at or below the fitted T_min** —
  copies of the primary fit — and one surviving rung gives a spread. Without a user window
  the ladder is unchanged.
- **The `vsm` config section appears in every result's `provenance.config` and every
  `meta.json`**, whatever the probe.
- Pipeline steps that set `unit_system` now keep the rest of the base config; they used to
  rebuild it from scratch and drop every `--config` key.

- **Heat-capacity model curves no longer stop at the fit window.** The fit still runs only on
  the points inside the window; the curve that is drawn and exported now runs from 0 K to the
  highest data temperature for the Debye-Einstein fit, and from T² = 0 to the top of the
  window for each low-T model. It is one continuous line — the dotted continuation the Cp/T
  vs T² figure used to draw below the window is gone, because the line itself reaches the γ
  intercept. `full_fit.t_grid`/`cp_fit`, `lowt_fits[].t2_grid`/`cp_over_t_fit` and the per-field
  low-T fits in `field_groups[].fits[]` therefore cover the **drawn** span; `fit_range` and the new parallel `in_fit_window` list say which
  part was fitted. No fitted parameter changes. The Schottky and transition curves are
  unchanged and still cover their fit window.
- **`cp_vs_t` and `hc_full_cp_t` frame their y-axis on the data**, not on the fit curve. A fit
  to a narrow window carried out to the highest data temperature can overshoot the data (on
  the public example a 20–60 K fit reaches ~147 J/mol·K at 300 K against ~76 measured); the
  curve now runs off the top of the panel instead of squeezing the measurement into half of
  it. This holds on a log y-axis too, where the curve's approach to Cp = 0 at 0 K would
  otherwise add empty decades below the data. A y-limit set by the user still takes
  precedence; with only one set, the other end stays on the data.
- **`<stem>.model_curves.csv` gains an `in_fit_window` column** (appended; 1 on rows the fit
  was judged on, 0 on rows where the model is carried outside it) and its rows cover the
  wider span.
- **A fit-line continuation that leaves its cap is cut where it crosses it** (Curie-Weiss and
  resistivity figures). It used to drop the offending samples, which stopped the line a grid
  step short and could join samples from either side of a pole with a straight segment. No
  example or reference figure reaches the cap, so none changes.

### Fixed

- **Resistivity columns written in Ω·cm are read in Ω·cm** (KNOWN-ISSUES 43). MultiVu writes
  `Bridge N Resistivity` and `Bridge N Std. Dev.` in the sample's configured unit, and
  `(Ohm-cm)` files were read as Ω·m: ρ came out 100× too large, the Hall ρ_xx 100× too large
  and so **mobility 100× too small**, and the instrument σ (`r_h_sigma_instrument`, `rrr_std`)
  was never found. Each column's unit is now read from its own label (`Ohm-m`, `Ohm-cm`,
  `mOhm-cm`, `uOhm-cm`, including `Ω`, `·`, `µ` and case variants). **Numbers change** on any
  Ω·cm file: ρ, residual ρ₀, ρ_xx, σ_xx and mobility; RRR and MR% (ratios) do not. A label the
  reader does not recognise now declines (mobility flagged `rho_xx_unit_unrecognized`) instead
  of being taken as Ω·m. The thermal-transport `Resistivity (<unit>)` column is read the same
  way (it used to be bound only when spelled `(Ohm-m)`).
- **`hall-tdep` no longer derives a carrier density from an odd part that is not the ordinary
  Hall term, or from ±B pairs that mix runs** (KNOWN-ISSUES 47). n = 1/(e|R_H|) and the
  mobility are now withheld, kept under `point.withheld`, when R_asym/B differs between the
  |B| values beyond `hall.tdep_linearity_rel_tol` (default 0.2, or 3× the per-field instrument
  sigma) — `odd_part_nonlinear` — and, by default, at every other temperature of a file that
  shows such a non-linear odd part (`odd_part_nonlinear_in_file`: above T_C a ferromagnet's
  odd part is linear but its slope is R₀ + R_s·χ; opt out with
  `hall.tdep_pointwise_linearity`). They are also withheld when a ±B pair compares a warming
  with a cooling ramp, different drives, or a field curve merged from several ramps
  (`pair_mixes_runs`; opt in with `--allow-mixed-pairs` / `hall.tdep_allow_mixed_pairs`).
  Densities from a non-linear odd part or from mixed ±B pairs are no longer published. Each point
  now also
  publishes the antisymmetric part itself per |B| (`odd_fields_T`, `odd_slopes_ohm_per_T`,
  `rho_xy_odd_ohm_m`), its verdicts (`odd_linearity`, `odd_slope_rel_spread`, `pair_flags`,
  `pair_checks` with directions, drives and the time between the ±B readings), and the
  export gains `<stem>.odd_part.csv` (ρ_xy,odd in Ω·m and Ω·cm) and three points-CSV columns (appended). New capabilities
  `odd_part_linearity` and `anomalous_hall` (not applicable: needs M(B, T)); new result flags
  `odd_part_nonlinear` and `pair_mixes_runs`. `hall.tdep_require_linearity` withholds
  single-|B| points too. `dual_method.n_combined` is published only where every averaged
  source published its own density (it used to re-publish withheld ones). **The shipped
  `hall_mixed_sweeps.dat` now publishes no carrier density by default** (its ±9 T pair is
  cooled at +9 T and warmed at −9 T); `--allow-mixed-pairs` gives the 76 of 146 the
  time-gap guard above leaves (73 of 130 before it), with the same values and the pair flags
  kept. Status and confidence (exit 11, 0.52 = 76/146) do not depend on the flag. `examples/README.md` and the KNOWN-ISSUES 39/40 reproduction commands now say so.
- **Field loops measured on cooling no longer produce temperatures that were never measured.**
  The segmenter stitched consecutive same-direction sweeps whose held setpoints agreed within
  5 % *relative* (10 K at 200 K), so with loops a few K apart the return sweep of one temperature
  and the virgin sweep of the next became one segment at a temperature between the two. Setpoints
  must now also
  agree within the axis' hold drift (`stability.drift_max`, 0.25 K for temperature); a settle
  gap inside one physical ramp still merges. A same-direction run that holds two setpoints
  (no settle rows between loops) is split where the setpoint steps instead of being dropped.
- **Short coarse sweeps are kept.** A run shorter than `min_segment_len` is now a sweep when it
  has at least `stability.short_ramp_min_len` (4) readings covering at least
  `stability.short_ramp_span_frac` (0.25) of its block's swept span — a 0 → 5 T virgin sweep in
  1 T steps. Turnaround overshoots and jitter inside a ramp still drop.
- **Sweeps, VSM blocks and Hall loops are never joined across a time gap.** Rows separated by
  more than `stability.max_gap_s` (default **1800 s**, `--max-gap-s`, 0 = off; slow M(T) ramps can
  pause for several minutes inside one ramp) with no reading in
  between are segmented independently, read from the file's `Time Stamp (sec)` / `Time`
  column. Before, nothing looked at time: rows recorded hours apart (a second series, a re-mounted
  sample, rows logged before the contacts settled) could be stitched into one sweep or block, which
  can move R_H by orders of magnitude. A file without a time column, a constant one, or no
  gap segments exactly as before. VSM results carry one warning naming the gaps. Rows next to a
  pause are now classified with their own side of it, which can move a few rows between neighbouring
  blocks (and a Curie-Weiss θ slightly) and adds 16
  grid temperatures to the `hall-tdep` reconstruction of the decimated
  `examples/hall_mixed_sweeps.dat` (146 instead of 130; 76 publish instead of 73).
- **Hall field-sweep analysis gives one point per loop instance, not per temperature.**
  Loops repeated at one temperature (a second series, another excitation, a repeat after a
  pause) used to be one antisymmetrisation: merging loops measured under different conditions can
  move R_H by an order of magnitude. An instance starts
  when a field sweep at another temperature, a time gap, or a temperature excursion lies
  between two sweeps at one setpoint; a one-sided piece (e.g. the −B half of a loop) is still
  joined with its same-session partner (flag `one_sided_sweeps_joined`), never across a time
  gap. Points gain `loop_index`, `n_loops_at_temperature`,
  `t_start_h`, `t_end_h` (JSON and appended `.points.csv` columns; `loop_index` also in
  `.hall_ladder.csv`), the flag `repeat_loop_at_temperature`, and a result warning. Single-
  series files keep one point per temperature with unchanged numbers (`loop_index` 0). Plot
  series of a repeated temperature are keyed `<T>K#<n>`. The `hall-tdep` dual-method table no
  longer pairs a temperature that has several field-loop instances (warned).
- **`cryosweep export` on an M(H)-only VSM file no longer crashes.** It used to fail with
  `AttributeError` on the missing Curie-Weiss fit after writing an empty `points.csv`. The
  loops are now the points table (`loop_index`, `temperature (K)`, `field (Oe)`,
  `moment_per_fu (mu_B/f.u.)`); `fit_params.csv` and `derived.csv` are header-only.
- **The Curie-Weiss window ladder no longer reports a spread of 0.0 for a window that never
  moved.** A rung selecting the same points as the full fit or a lower rung is dropped. Data
  lying entirely above 200 K (e.g. 250–320 K) now gives an empty `cw_ladder`, `null`
  `theta_spread_k`/`mu_eff_spread` and a new `ladder_incomplete` flag on the fit — which is
  also set whenever fewer than two distinct rungs resolve.
- **GUI: a wrapped row in the result table is no longer one line short after a repopulate**
  (KNOWN-ISSUES #48). Row heights were recomputed while the header still reported the column's
  previous width, so when only the viewport narrowed (the vertical scrollbar appearing) the
  κ_ph row kept one line where it needed two and its "fit scatter only" caveat was clipped —
  seen on Windows at the default window size. Row heights are now refitted from the table's
  own geometry update, after the header has settled.
- **GUI: an OutputPanel is freed when nothing uses it.** The Focus-mode prev/next buttons were
  connected through lambdas closing over the panel, a reference cycle through Qt that Python's
  garbage collector cannot see, so every panel lived until interpreter exit and was destroyed
  during finalization. In the test suite that aborted the process (0xC0000409) after a fully
  passing run. The buttons now connect bound methods; a test pins that a dropped panel is
  collected and that a GUI test run exits with status 0.
- **`tools/suite_report.py --verify-block` finds git when it is not on PATH** (Git for Windows
  installed for Git Bash only; any other git through `$GIT`) and runs it in the checkout the tool belongs
  to. With no git at all the commit line now says `git not found` instead of the misleading
  `(not a git checkout)`.
- **`suite_report.py` and `check_pr_verification.py` write UTF-8 whatever the locale.** On
  Windows `--verify-block > block.md` wrote the heading's em dash in cp1252, so the block pasted
  into GitHub no longer matched and the gate reported no block; a skip reason outside cp1252
  crashed the report.
- **The test suite passes on Windows**, with or without `PYTHONUTF8=1` (it failed 34 tests
  without it, 13 with it). The failures were test-environment assumptions: `HOME` (Windows
  reads `USERPROFILE` for `~`), `str(Path("/tmp"))`, text-mode writes turning LF into CRLF, the
  CLI's UTF-8 stdout decoded in the cp1252 locale codepage, repository text files read in it,
  and table-layout tests that hard-coded the Linux font's column width. The CLI itself already
  writes UTF-8 on every platform; the tests now decode it as such.
- **CI runs the suite on Windows** (`pytest-windows`, Python 3.12, `PYTHONUTF8=0`), so none of
  this can come back unseen.

### Added

- **Keyed real-data gate** (`tools/suite_report.py --require-real-data-keys "fm_*"`): keyed
  tests record their key as a junit property (`require_real_keyed`), and a release block can
  read `RAN (keyed fm_*) — N keyed ran, 0 keyed skipped; …` without the legacy corpus. Keyed
  local-only skips never count toward `--max-skipped`; a keyed skip for another reason fails.
  `check_pr_verification.py` accepts on `release*` a full `RAN — …` or a keyed RAN covering
  `tools/real_data_required_keys.txt` (no longer any line starting with `RAN`). The test suite
  stops with exit code 4 when `cryosweep_core` is imported from outside the checkout
  (`CRYOSWEEP_ALLOW_FOREIGN_IMPORT=1` overrides). Details: `docs/changes/tools-keyed-real-data-gate.md`.
- **Curie-Weiss fit windows.** `vsm.cw_fit_min_k` / `cw_fit_max_k` (CLI `--cw-tmin` /
  `--cw-tmax`) bound the points the Curie-Weiss fit and its window ladder use;
  `vsm.cw_mod_fit_min_k` / `cw_mod_fit_max_k` (`--cw-mod-tmin` / `--cw-mod-tmax`) do the same,
  separately, for the modified fit; `vsm.cw_curve_max_k` (`--cw-curve-max`) sets the upper end
  of both drawn curves (a value below a fit window's top is raised to it, with a warning). The
  GUI's VSM panel has a box for each. The windows filter points of
  the chosen ramp; the exported arrays stay the whole ramp. A window that leaves fewer than 3
  points loses that fit but keeps the data (`status: low_confidence`, a warning naming the
  config key); an invalid window (not finite, or min ≥ max) is ignored with a warning.
- **`fit_curve` / `fit_modified_curve`** in the VSM result (appended last): each fit's 1/χ
  curve with `t_grid`, `inv_chi_fit`, `in_fit_window`, `fit_range`, `window_k`,
  `zero_crossing` and `reason`. Where carrying a curve beyond its window would draw negative
  1/χ or cross a pole (C ≤ 0, θ inside the window, a modified-CW pole inside the window) the
  curve is the window only, `zero_crossing: false`, with the reason.
- **`theta_out_of_range` flag on the modified fit** when θ lies below −T_max of its window —
  T ≫ |θ| is never reached, so there is no Curie-Weiss regime. The parameters are kept and
  flagged; the curve is drawn over the window only.
- **`<stem>.model_curves.csv` for VSM** (header `model,x,y,in_fit_window`, as heat capacity;
  `curie_weiss` and `curie_weiss_modified` rows; units in `meta.json`), and the modified fit's
  parameters as appended rows in `derived.csv` (plus a `quality_flags` row when flagged).
- The GUI output table gains a "Modified Curie-Weiss" row and a "Curie-Weiss window" row, and
  the window-sensitive θ headline names the window when one is set.
- **ρ = R·A/L from the resistance column and the sample geometry, for every resistive probe.**
  New `--area-mm2` (cross-section A; or `--width-mm` × `--thickness-mm`) with `--length-mm`
  (voltage-contact distance L), `RunConfig.geometry.cross_section_mm2`. When the resistivity
  column's unit is unrecognised, or there is no resistivity column, the resistivity probe and
  the Hall ρ_xx (mobility) now use R·A/L, flagged `rho_from_resistance_and_geometry` with the
  geometry echoed (`geometry` per bridge; Hall `rho_xx_source` / `rho_xx_geometry`). With no
  geometry the resistivity probe is **gated** (`need: sample_geometry`, naming the flags)
  instead of erroring with "no populated resistivity bridge". Complete geometry keeps its
  precedence over the instrument column — now also for the Hall ρ_xx, which used to ignore
  it — and where both exist `rho_column_consistency` = ρ_column/(R·A/L) is reported and
  flagged `rho_column_geometry_mismatch` (with a warning) beyond ±3 %. Contradictory
  `--area-mm2` and width × thickness are rejected.
- **`hall.combine_repeat_loops`** (`--combine-repeat-loops`, off by default): combine the loop
  instances at one temperature into one point only when the reported excitation is the same
  (medians within 10 %, where the file has the column) and their even parts
  [R(+B) + R(−B)]/2 differ by no more than 3 standard errors — flagged
  `repeat_loops_combined`; refused combinations stay separate and are flagged
  `repeat_loops_excitation_mismatch` or `repeat_loops_offset_mismatch`.
- `HallData.max_gap_s` and `HallData.time_gaps` (`{row, t_h, gap_h}`) report the guard and the
  gaps it acted on; VSM `loops[].t_start_h` says when each M(H) branch started.
- **Resistivity: branch-paired odd/even separation of field loops (MR without Hall pickup).**
  Voltage contacts that pick up part of the Hall voltage give a one-branch MR that contains an
  odd-in-(B, M) part; in a ferromagnet it is hysteretic and can reverse the sign of the one-branch
  MR (`rho_mr_fm_synth.dat` is built that way). Every ρ(H) loop now carries
  `symmetrization`: the even part E(B) = [R_main(B) + R_return(−B)]/2 after linear drift
  removal from repeated saturated readings, ρ(0) from the measured zero-field readings of
  opposite remanent state, MR(B) = E/ρ(0) − 1 and its value at the largest field reached on
  both signs, plus the odd part (`odd_max_abs`, `odd_fraction`, `noise_fraction`) as a
  diagnostic. Unipolar sweeps, loops without a return sweep and repeated loops back to back
  in one loop instance are declined with a reason; a missing 0 T reading falls back to a
  per-branch interpolation and is flagged. Where a setpoint was measured in several loop
  instances (the Hall rule: a time gap, a loop at another temperature or a temperature
  excursion between them), the separation runs on the instance holding the widest ramp —
  the loop the legacy MR is taken from — flagged `repeat_loop_at_temperature`, and the curve
  says which (`mr_loop_index`, `n_loops_at_temperature`; also appended to
  `<stem>.mr_percent.csv`).
  - New capability: `mr_field_symmetrization`.
  - Config `resistivity.mr_drift_bmin_oe` (1 T).
  - Config `resistivity.mr_zero_field_tol_oe`. Default: per loop, half the field step near 0 T, capped at 500 Oe. A number overrides it. The tolerance used is reported as `zero_field_tol_oe` / `zero_field_tol_source`.
  - On by default. `resistivity.mr_symmetrization = false` or the CLI flag `--no-mr-symmetrization` turns it off; the capability then says it was disabled by the user, and `mr_odd_contaminated` is null.

  Formulas in `docs/physics-reference.md`. Still to come (ROADMAP): a butterfly flag, dropping the first reading after a temperature change, and an MR-vs-T plot of the even value.
- **`mr_odd_contaminated` on the legacy MR.** `mr_percent_at_max_field` is unchanged, but is
  now flagged `true` when the loop's odd part is resolved above noise (`null` when the loop
  cannot be separated). `<stem>.mr_percent.csv` gains appended columns
  (`mr_odd_contaminated`, `mr_even_percent_at_max_field`, `mr_even_max_abs_field_oe`,
  `rho0_even`, `rho0_source`, `odd_fraction`, `noise_fraction`, `drift_per_hour`,
  `drift_sigma_per_hour`, `symmetrization_flags`, `rho0_zero_field_tol_oe`,
  `rho0_zero_field_tol_source`); a new `<stem>.mr_even.csv` holds the even
  and odd curves. The Markdown report and the GUI output panel show both values.
- **`heatcapacity.full_curve_max_k`** — upper end of the drawn and exported Debye-Einstein
  curve (default: the highest data temperature), with a "Curve to" box in the GUI's
  full-range fit group. It never cuts into the fitted window, and a value that is not a
  positive finite temperature is ignored with a warning.
- Every low-T fit, including the per-field ones, now reports its `fit_range`.

## 0.7.0 — 2026-09-25

Both Hall analyzers now ask whether a fit's own uncertainty makes its derived quantities
meaningless, instead of only whether the fit ran. A Hall coefficient whose ±1σ interval
contains zero still has an undetermined carrier sign — the thing a Hall measurement exists to
determine — so carrier density, carrier type and mobility are withheld in that case, R_H itself
never is, and the exit code changes for the two cases (missing thickness, noise-dominated data)
where the old behaviour degraded silently instead of saying so.

### Added

- **A second σ family, `r_h_sigma_instrument`, on the field-sweep analyzer** — the file's own
  repeat-noise propagated through the same slope estimator as the existing residual σ, matching
  what the temperature-dependent analyzer already reported. The two are never conflated: one
  measures fit quality, the other instrument noise, and every surface labels them apart.
- **A field-window ladder for R_H.** `hall`'s R_asym-vs-B fit is re-run at |B| ≤ f·B_max for
  f = 1.00/0.75/0.50/0.25; each point's `r_h_ladder` carries per-rung R_H/σ/r²/n_points, and
  `r_h_spread` is the max−min across the resolved rungs (`null`, never `0.0`, when fewer than
  two resolve). Three new flags: `window_sensitive` (the fit window moves R_H by more than
  max(3σ, 5% of the full-window value) — a real spread, not an error bar), `ladder_incomplete`
  (fewer than two rungs resolved — no spread is reported at all) and `ladder_thin` (exactly two
  rungs resolved — a spread IS reported, but only between the two widest windows). A new
  sibling `<stem>.hall_ladder.csv` carries the rungs themselves, one row per
  (temperature, rung).
- **`--skip-rows auto|N`** (`HallCfg.skip_rows`; CLI flag; GUI field; default **`auto`**)
  drops leading rows before either Hall analyzer runs, for PPMS runs whose first data row was
  written before the measurement bridge settled — a row that is not a noisy reading but not a
  reading at all. `auto` drops a row **only where it is provably corrupt**: more than 10⁶×
  the file's own median on `|R|` or on the instrument's reported σ, on any channel. An
  explicit integer drops exactly that many and turns detection off, because the operator has
  already decided; `0` drops none. `data.skipped_rows` always reports the count, `auto` names
  the evidence and the reversal when it acts, and an explicit count still warns when a row it
  dropped looked physical.
  The threshold acts rather than merely warning because the two populations do not overlap:
  across every resistivity-format file available to us, row 0 sits between 0.26× and 14.7× the
  file median — except on one corrupted file, where it sits at 1.16×10¹² and 1.32×10¹¹. Ten
  empty orders of magnitude separate them. `auto` scans at most 10 leading rows, so its reach
  is bounded, and a row it cannot judge at all (no usable R, no reported σ) is kept: absence
  of evidence is not evidence.
- **A default-off inspection series draws the points a decline rule withheld.** Every Hall
  panel carrying a carrier density or a mobility — on the field-sweep probe as well as the
  temperature-dependent one, the combined `R_H + carrier n` twin included — can plot the
  withheld points as a hollow, non-default series, reachable from the GUI curve checklist or
  `PlotSpec.curves`. Absent by default, so every existing figure renders byte-identically.
  On that twin panel the two curves are filtered independently, so a declined carrier density
  never removes a measured R_H point: its R_H curve is the same curve `hall_rh_t` draws from
  the same result, point for point.

### Changed

- **Mobility's ρ_xx is now taken at zero field, per temperature setpoint** — not averaged over
  the field loop, and not borrowed from a nearby temperature's zero-field row.
  **This changes reported mobility numbers on real data**: re-measured on the real Hall file,
  mobility rises 49% / 3% / 27% at 2 / 5 / 10 K. A setpoint with no zero-field row of its own
  within `temp_interval` now declines mobility (`rho_xx_no_zero_field`) rather than silently
  borrowing an unrelated temperature's value. A user comparing new output against old output on
  the same file should expect this — it is a fix, not a regression.
- **Missing `--thickness` now gates instead of degrading silently.** `status` moves from
  `low_confidence` to `gated`, and the CLI exit code for `hall`/`hall-tdep` moves **11 → 10**.
  R_H = slope × thickness, so without a thickness the analyzers have only a slope, and the
  `gate[]` entry now names `--thickness` as the remedy.
- **Confidence is `min(fit_quality, resolved_fraction)` on both Hall analyzers**, replacing a
  formula that could read 1.0 by construction regardless of how much of the result was actually
  resolved. A noise-dominated `hall-tdep` file that used to report `status: "ok"` can now report
  `status: "low_confidence"`, exit **0 → 11**. `--confidence-min` now moves both analyzers'
  status identically — it previously moved only `hall`'s.
  **Both shipped `hall-tdep` examples move**, together with the σ-floor change below:
  `hall_temperature_dependence.dat` goes from confidence 1.0 to **0.0** — it is noiseless, so no
  point resolves at all — and `hall_mixed_sweeps.dat` from 1.0 to 0.561538 (73 of 130 resolved).
  Both exit **0 → 11**, as does the real reference file at confidence 0.478261. The
  temperature-dependent example therefore now demonstrates the decline rule rather than a
  carrier density; `hall_mixed_sweeps.dat` is the one that publishes n(T) and mobility(T). **Field-sweep `hall` confidence moves too, but far less
  often:** across every shipped example on either channel, exactly one configuration changes —
  `hall_mixed_sweeps.dat` channel 2, 0.248483 → 0.111111, because its `resolved` term is
  0.111111. Every other shipped example is identical to the last digit on both channels. The
  `resolved` term is *not* 1.0 everywhere, though: on our reference measurement files it reads
  1.0, 0.888889, 0.555556 and 0.0 on different channels, and where it is the smaller of the two
  ceilings it sets the confidence. Separately, the `--skip-rows` default below moves two
  reference-file confidences by changing the fit itself (one by 4×10⁻⁵, one from 0.887969 to
  0.962119). **No field-sweep `hall` status or exit code changes in any of these cases** — only
  the confidence number.
- **`carrier_n`, `carrier_type` and `mobility` are `null` wherever R_H's own uncertainty does
  not resolve it** — σ ≥ |R_H|, checked against the instrument sigma where the file supports it
  and the residual sigma otherwise — under a machine-readable `r_h_unresolved` flag; the
  withheld values are kept, inspectable, under each point's `withheld` field. **R_H and its own
  σ are never withheld** — only what would have been *derived* from it. The
  `carrier_concentration` capability itself now reads `applicable: false` once every point in a
  result declines it, instead of staying `true` because R_H happens to be present.
  On the shipped `hall-tdep` examples this withholds 57 of 130 points (`hall_mixed_sweeps.dat`)
  and all 38 of `hall_temperature_dependence.dat` — 15 by this rule on its own, the other 23
  through the σ-floor change below; on the real file, 72 of 138. A withheld value is not
  missing data and not an error, and seeing it on real, noisy measurements — including two of
  the shipped examples — is the tool working, not breaking.
- **The >50 % noise warning no longer contradicts the value printed beside it.** It fired above
  50 % relative σ while the decline above withholds only at σ ≥ |R_H| (100 %), so every point in
  between was handed a carrier density *and* told to "treat as noise, not a carrier density".
  The verdict is now graduated, and keyed on whether a carrier density was actually published
  rather than on a second threshold: a published point reads `elevated uncertainty; interpret
  the carrier density with care`, and only a point the decline emptied keeps the strong reading.
  `hall-tdep`'s aggregate warning splits the same way, counting the two bands separately
  (`… 72 of them carry no carrier density at all …; interpret the other 66 with care`). **Warning
  text only — no threshold, value, status or exit code moves.**
- **Absent evidence no longer certifies a Hall result.** Three places read "no evidence" as
  "good evidence", and each is now consistent with the rule the decline already used for an
  absent σ (*"an unquantified uncertainty is not evidence of a small one"*):
  - **A residual σ that is float noise is not an uncertainty estimate.** A zero-residual fit
    returns σ = 0.0 (or a σ so small it asserts R_H to eight significant digits), and
    `is_resolved` read that as *maximally* resolved. A **relative** floor now declines it under
    a `sigma_degenerate` flag — deliberately distinct from `sigma_zero_dof`, which means "fewer
    than three points" rather than "the residuals vanished". The floor is not tuned: real data's
    smallest relative σ sits more than three orders above it and the float-noise population more
    than three orders below, and a test pins that insensitivity. Applied to **both** Hall probes,
    though only the temperature-dependent one reaches it today.
  - **No surviving r² no longer scores as a perfect fit.** It was `1.0` — while the envelope
    separately reported `"fit": null`, so the JSON and the confidence disagreed about the same
    quantity. The fit term is now **dropped** from the `min()` rather than given a number, the
    status is capped at `low_confidence`, and a `fit_quality_unavailable` flag says why. It is
    not scored `0.0`: r² is absent *by construction* for the one-±pair-per-temperature protocol,
    and `min()` would make a zero absorbing, erasing the informative `resolved` term.
  - **The fit ceiling now averages r² over points that actually published.** A point the decline
    withheld no longer drags down the fit quality of the ones that stand.
- **`carrier_type` is no longer a bare string, and `carrier_n` carries an exact bound.** One 1σ
  bar was gating a *sign* claim and a *reciprocal*. Each point now carries
  `carrier_sign_confidence` = Φ(|R_H|/σ), and `carrier_n_ci_low`/`carrier_n_ci_high` from the
  exact 1/x transform beside the existing `carrier_n_sigma`, which is unchanged but is now
  documented as the **linearized** symmetric propagation. A `carrier_n_sigma_linearized` flag
  fires from a derived threshold, not a tuned one: the symmetric bound understates the exact one
  by exactly 1/(1 − rel²), so it fires past rel > 0.302. On reference data the median relative σ
  of published points is 0.905 — a 13.5 % chance of a wrong carrier sign per point, and a true
  upper excursion of 10.5×n₀ against a reported σ_n/n of 0.91. **No new decline threshold**: the
  existing σ ≥ |R_H| rule turns out to be exactly "the upper bound on n becomes unbounded".
- **Two silent wrong answers now speak.** `--long-channel` equal to `--hall-channel` reads ρ_xx
  off the transverse wiring (measured: a 37× shift in median mobility, capability still
  `applicable`, no warning); it warns rather than declines, since a single-bridge arrangement is
  a real thing to do. And the leading-row scan, which stops at its cap and cannot tell "the next
  row was clean" from "the budget ran out", now reports its count as the lower bound it is.
- **Measured impact, 20 Hall configurations across shipped examples and reference files:
  6 moved, 14 byte-identical.** `hall_temperature_dependence.dat` publishes 0 carrier densities
  instead of 23 and exits **0 → 11** — it is noiseless synthetic data whose entire relative-σ
  population is float noise, so there is no scatter from which to estimate σ.
  `hall_mixed_sweeps.dat` exits **0 → 11** with its confidence, parts and published counts
  **unchanged** — only the status cap moved. Two reference confidences *rose* (0.248 → 0.372,
  0.778 → 0.874) as the fit ceiling stopped averaging in declined points. And a pre-existing
  `confidence: NaN` on `hall_field_sweeps.dat` channel 2 is now `0.0`.
- **Hall CSV exports (`hall`/`hall-tdep`) carry a leading `#` comment block** whenever the run
  has warnings — a parse-contract change for any external reader:

  ```python
  pandas.read_csv(path, comment="#")   # the one-line remedy
  ```

  Skip it and the failure is **silent, not an error**: the block opens with a short comma-free
  marker line specifically so a naive reader cannot come back with a plausible-looking wrong
  answer — it now either raises `ParserError` or returns a single column named by the remedy
  sentence, never a plausible multi-column frame. (An earlier, comma-bearing version of this
  same block was measured returning a 10×3 DataFrame of nonsense with no exception at all — the
  marker line exists because of that measurement.) `numpy.loadtxt`, Origin and gnuplot already
  honour `#` and need no change.

### Fixed

- **The method-boundary note on the Hall carrier-density panel no longer describes declined
  points as the output of a fallback estimator.** It now fires only where a genuine 0-field+1
  fallback series is plotted beside a trusted one, not merely whenever a hollow-marker series
  of any kind shares the panel with a non-hollow one.
- A `NaN` instrument-sigma value at an otherwise-good row could silently drop that row from the
  antisymmetrized fit, moving R_asym/R_H/r² for the whole setpoint; sigma now gets its own
  independent mask.
- The mobility decline reason could overgeneralize a single point's cause — or misname it — to
  the whole file; it is now an evidence ladder that reports a mix as a mix.
- The Hall confidence banner named neither ceiling on a `low_confidence` result, and once
  named, the two ceilings' text could read as though one qualified the other; each now carries
  its own label, separated by a semicolon.
- The field-sweep Hall row displayed only the residual sigma; it now shows the instrument sigma
  too, matching the temperature-dependent row.

### Known issues shipped open

Four display defects found while checking this release's figures ship unfixed, recorded with
what reproduces each and a workaround in [KNOWN-ISSUES.md](KNOWN-ISSUES.md) items 39–42: the
robust y-view can hide a published mobility point; the carrier-density line is drawn across
temperatures whose density was withheld, and without its uncertainty interval; past 56
temperatures the stage figures' legend overflows the canvas and the GUI status header overprints
the panel titles; and a panel whose every point was withheld reports that the file holds no data
of that kind. None of them changes a number.

## 0.6.0 — 2026-09-07

Measurement files that state their own sample mass and molar mass are now read, and every
result says where those numbers came from. A file carrying both in its header had been gating
as though it carried neither, and nothing recorded whether a molar mass had been read from the
file or typed by a person — which meant a derived effective moment could not be checked against
the input that produced it.

### Added

- **`sample_inputs` records the provenance of every supplied quantity.** The `analyze` JSON
  carries the molar mass, sample mass and atom count actually used, each with the source that
  supplied it — file header, configuration, or a value entered in the GUI. An effective moment
  scales with the molar mass behind it while the Weiss temperature does not, so a μ_eff quoted
  without its molar mass cannot be verified; this makes the pairing explicit on every surface.

### Fixed

- **The QD VSM header dialect is parsed.** That option writes sample mass and molecular weight
  as bare `INFO` rows without the `KEY:` prefix used by the heat-capacity, MPMS and example
  files. Only the prefixed spelling was recognised, so both fields parsed as absent and a file
  stating both numbers returned `status: "gated"` asking for what it had already provided.
- **A composite's third axis and outside legend stay on the canvas.** When such a plot placed
  its legend outside, the canvas grew after every axes-fraction position was already fixed;
  the offset axis then travelled out into whitespace and the legend could be drawn beyond the
  figure edge entirely. Both are text widths, fixed in points, and are now expressed that way.
  See KNOWN-ISSUES item 25 for the reproducer, which needs only a shipped example.
- **A DC-mode AC susceptibility file reaches the magnetization tab** instead of being turned
  away by a probe check that only recognised its AC mode.
- **A gated result explains itself.** The GUI had reported a missing input as though the plot
  selection were at fault, sending you to a control that could not have fixed it.
- **Install instructions for an Intel Mac.** The Python-upgrade route the README recommended
  assumed a package manager that no longer supports that architecture, so it failed on exactly
  the machines that needed it.

### Changed

- **Seventeen rendered figures are narrower.** Every overlaid twin or offset composite that
  places its legend outside now closes the dead band the layout defect opened. Content is
  unchanged, and analysis output is byte-identical; plot appearance is not covered by the
  interface promise.
- **KNOWN-ISSUES.md is described accurately.** The documentation index had called it defects
  "found and deferred" when every entry in it is fixed, and the Hall section still stated that
  items 19 and 20 reproduce on no shipped example, which stopped being true in 0.3.0.

## 0.5.0 — 2026-09-06

The GUI stops blocking. Analysis, refit and file-list runs move onto a worker thread, so the
window stays responsive on large files, and the actions that consume a result are disabled
while a run is pending instead of operating on the previous one.

Analysis output is unchanged. Every data CSV and report on both heat-capacity examples is
byte-identical to 0.4.0, and every plot render is byte-identical across all 41 gallery figures.
The one deliberate difference in the `analyze` JSON is the new `entropy_enabled` key appearing
in the provenance config echo, as any new config field must.

### Added

- **Analysis runs off the GUI thread.** Refit and file-list analysis no longer freeze the
  window. A rerun requested while one is still in flight is consumed by whichever worker
  finishes, rather than being dropped or run twice.
- **`entropy_enabled` switches entropy S(T) off.** `HeatCapacityCfg.entropy_enabled` defaults
  to `True`, so the CLI, JSON, CSV and report paths are unchanged; the GUI checkbox defaults
  off, where the extra panel is rarely what you came for.
- **`suite_report --verify-block`** prints a pasteable verification block — commit, pass/skip/
  fail counts, whether the real-data tests ran, and a hash of the JUnit XML — so a claim that
  the suite passed can be checked against the tree it names rather than taken on trust.
  `--require-real-data` fails when the data-gated tests silently skipped.
- **CI reports what the suite actually covered** and fails when it shrinks. It had been
  skipping 209 tests — 9.9 % of the suite — for its entire history without saying so.

### Fixed

- **Install instructions that work on a stock Mac.** `pip install cryosweep` led the README
  while the Python ≥ 3.11 requirement was the last line of the section. On a default Python
  older than 3.11 — the one macOS ships — pip filters out every release and reports
  `No matching distribution found`, which reads as though the project does not exist. The
  section now leads with the requirement and a virtual-environment route that works regardless
  of the system Python, and decodes that error and PEP 668's `externally-managed-environment`
  verbatim, so searching for either lands on the fix.
- **Result actions no longer act on a stale analysis.** Export, report and plot saving are
  disabled while a run is pending.

### Changed

- **Shared identifiers have one spelling.** The Oe↔T factor, the zero-field threshold, and the
  low-temperature model keys, labels and fit-line keys are single-sourced
  (`cryosweep_core/units.py`, `cryosweep_core/fitting/heat_capacity.py`) instead of retyped in
  each consumer — the defect class that had already shipped one live bug, where a rounding
  drift between two independently written f-strings silently dropped every fit line. Rendering
  is unchanged: all 41 gallery figures, and 19 heat-capacity renders across four measurement
  files, are byte-identical.
- **GUI interaction invariants are tested** across every probe tab — that a pending run
  freezes result actions, and that a control round-trips its own state.

## 0.4.0 — 2026-09-06

Every open item in [KNOWN-ISSUES.md](KNOWN-ISSUES.md) is closed — thirteen of them, plus one
latent defect the work uncovered. The theme is legibility: a figure that cannot be read is not
a result, and several of these had been quietly costing readers information the analysis had
already computed correctly.

No analysis behaviour changed. That is not an assumption — the `analyze` JSON is byte-identical
to 0.3.1 on all six probes (VSM, heat capacity, thermal transport, resistivity, AC
susceptibility and temperature-dependent Hall).

### Added

- **Fields at or above 10 kOe are labelled in kOe.** Legends read `90 kOe` instead of
  `90000 Oe`. The unit system is unchanged and the Oe↔T toggle still applies; this is a
  prefix, not a conversion, so one legend never mixes units. The 10 kOe threshold deliberately
  leaves the low-field regime where Curie-Weiss fits live untouched.
- **`probes` / `fits` / `plots` / `observables` accept a file.** With one, `plots` filters to
  the detected probe and each kind carries `available` — whether this file, with the flags
  supplied, can actually draw it. That answers the question a render refusal poses
  (`no series selected`) without guessing. Without a file the dump is unchanged.

### Fixed

- **Two Hall estimators shared a panel with nothing distinguishing them.** The 0-field+1
  fallback is now drawn hollow and dashed, and when both families appear a note says the step
  between them is a change of method, not physics — a 20 % discontinuity that was never a
  measurement.
- **R_H axes concatenated a scale and an offset** into an unreadable `1e-11-2.5e-7` header, so
  the headline value could not be recovered from the plot. Every kind drawing an R_H axis now
  uses a single mathtext scale over absolute ticks.
- **Peaks touched the frame.** The κ peak and the χ′ plateau had no headroom; the χ″ peak was
  actually clipped.
- **`tto_lorenz_t` could not show what it exists to show** — a linear axis ran to ~200 and
  flattened the L/L₀ = 1 reference onto the bottom. It now defaults to a log y-axis that
  brackets the reference.
- **A zero-field curve omitted its field** in TTO legends, leaving an unlabelled orphan beside
  named ones.
- **The `vsm_mh` low-field panel did not rescale**, so the zoom showed the same flat line as
  the full view.
- **Heat-capacity setpoint labels printed raw floats** (`50000.5 Oe`, `100001 Oe`) — instrument
  noise rendered as a legend — and four fields × four low-T models were mutually
  indistinguishable. Fits are now coloured by field with the model carried in the linestyle.
- **The "Colour…" button was clipped out of the left panel** at the default width. The cause
  was a platform button minimum that exceeded an explicit maximum; the pane is now measured,
  and its scrollbar policy no longer turns overflow into unreachable controls.
- **"Save plot" saved the first plot, not the one on screen.** The figure was captured once at
  render time while Focus navigation moved a separate index. It is now derived from what is
  actually displayed.
- **Heat-capacity fit-line checkboxes stopped matching their fits.** Found while fixing the
  above: the checkbox keys were derived from the *display* label, so once setpoint labels were
  rounded, unchecking one box dropped all sixteen fit lines. Keys now come from the raw field
  value the renderer uses.

### Changed

- `tto_lorenz_t` defaults to a log y-axis (see above). An explicit `yscale` still wins.

## 0.3.1 — 2026-09-05

Three fixes to the surfaces a *user* or an *agent* meets first. No analysis behaviour
changed; every number this release reports is the number 0.3.0 reported.

### Fixed

- **The agent skill taught a fabricated molar mass.** `SKILL.md` gave
  `--molar-mass 200 --mass-mg 5` as a gate remedy with nothing marking the numbers as
  placeholders, so an unattended agent following it got `status: ok`, a confident
  `mu_eff`, and no warning — from an invented molar mass. Remedy examples are now
  labelled **syntax, not values**, with an instruction to stop and ask when the real
  value cannot be obtained. This is the failure the gating discipline exists to prevent,
  and the documentation was defeating it.
- **A missing `--hall-channel` errored instead of gating.** It returned
  `status: "error"`, exit 2 and an empty `gate[]`, while every other missing user input
  returns `status: "gated"`, exit 10 and a remedy naming the flag. Hall now follows the
  same contract, and so does `hall-tdep`.
- **Option files failed silently.** `--layout-file` and `--style-file` ignored unknown
  keys, so a wrong shape or a single typo (`errorband` for `error_band`) produced exit 0,
  no message, and a figure quietly missing the requested feature. Both now warn, naming
  the offending path and the expected shape. Warning rather than rejecting, so files
  written against other versions keep loading.
- **README shell blocks could not be copy-pasted.** The install commands carried trailing
  `#` comments; zsh does not enable `interactive_comments` for interactive shells, so
  `pip` received `#` as a package name. macOS ships zsh. Comments are out of the
  pasteable blocks entirely — putting them on their own line does not help, since a
  leading `#` is `command not found` under the same option. Two commands calling bare
  `python`, which does not exist on macOS, now use `.venv/bin/python`.
- **The MPMS example was documented as a sample it is not.** The docs said to analyze it
  with 5 mg and advertised `C = 3, mu_eff = 4.90`; the file is built at 10 mg, which
  gives `C = 1.5, mu_eff = 3.46`. Both readings are self-consistent — halving the mass
  doubles the inferred C — but a gating example exists to teach "supply the real inputs"
  and should not ship inputs that are not the file's. Fixed in the generator, so the next
  regeneration cannot revert it.

### Added

- **`--config FILE`** loads a `RunConfig` JSON (`cryosweep schema config`). The CLI could
  previously set only unit system, geometry, Hall and probe override, which left the
  heat-capacity Schottky fit, the transition search and `quality.exclude_outliers`
  permanently unreachable from a headless run — they are opt-in masters that no CLI flag
  could turn on. Precedence: an explicit flag beats the file, the file beats the default.
- The skill documents the `--layout-file`/`--style-file` shapes, how to pick
  `--hall-channel` on an unfamiliar file, `run` pipeline semantics (only `detect` and
  `analyze` are legal steps; one bad step aborts all of them), and that `examples/` ships
  in the repository but not in the wheel.

## 0.3.0 — 2026-09-05

Ten pull requests of analysis and figure work on top of the first published release. The
theme is the same one the project already applies to numbers, now applied to figures: say
what was measured, and place things by measurement rather than by a pinned constant.

### Added

- **Arrhenius activated-transport fit** for insulating ρ(T) (`activated_transport`), for
  semiconductor gap analysis. The intrinsic/extrinsic factor-of-two is the classic way to
  misreport this: intrinsic conduction gives ρ ∝ exp(+E_g/2k_BT), so a fitted E_a is half
  the gap, while an extrinsic donor/acceptor level carries no such factor — and transport
  alone cannot tell you which you have. The assumption therefore rides in the field name,
  `e_g_assuming_intrinsic_mev`, instead of in a footnote. Reported with a window ladder,
  because on variable-range-hopping data the Arrhenius fit reaches r² = 0.968 while E_a
  drifts 24 → 45 meV across windows: r² cannot warn you, only the drift can. New example
  `examples/resistivity_semiconductor.dat`.
- **Fit curves extrapolate to their 0-intercept.** γ on `cp_over_t`, θ via the Curie-Weiss
  line on `inverse_chi`, ρ₀ on the resistivity kinds are numbers the annotation already
  claimed in text while the drawn curve stopped at the first measured point. The
  continuation is dotted, thinner and half-alpha so it never reads as fitted range, and is
  omitted where 0 K is not on the abscissa (`resistivity_arrhenius` plots against 1000/T).
  The measured data is untouched.
- **Excitation current** on temperature-dependent Hall results, with **current density J**
  gated on sample width and thickness rather than assumed.
- **Anonymised real Hall measurement** (`examples/hall_mixed_sweeps.dat`) — public
  regression data for three known issues that previously had none.
- Debye-Einstein parameters flow **both directions** between the GUI fit and its inputs.

### Changed

- **The fit-window shade is opt-in and off by default** (`PlotSpec.fit_window_shade`,
  reachable from the GUI and from a CLI `--layout-file`). It was drawn unconditionally, and
  on `hc_c_over_t_linear` it covered essentially the whole panel.
- **Placement is measured, not pinned.** The legend, the low-T inset, reference-line labels
  and the frameless stats boxes now choose their position from measured occupancy — data
  points, other text, insets, and (for the stats boxes) reference lines. Where nothing is
  clear, the inset drops out with a note rather than covering the curve. Positions that were
  already clear are unchanged: 100 of 101 example × plot-kind renders are byte-identical.

### Fixed

- **An unphysical γ carries its verdict onto the figure**, not only into the data. On a real
  heat-capacity file γ fits to −8.3×10⁻³ J/mol·K²; the annotation says so, and the
  extrapolated curve now visibly crosses zero to show it.
- **Reference lines no longer run through text.** A vertical T_c guide crossed the
  `RRR = 86.7 / T_c = 8.03 K` stats box on the superconductor example.
- KNOWN-ISSUES 1, 4, 5, 9, 11, 12, 21 and 23 — all instances of placement decided without
  measuring.

### Internal

- Four new gates covering the defect classes above, each written to prove it can see:
  text-over-data, text-over-reference-line, legend occupancy and inset occupancy. The
  reference-line gate uses segment-vs-rectangle intersection, because vertex containment is
  blind to it — an `axvline` has two vertices, both outside a mid-panel box, while the
  segment between them crosses it, and a point-in-box scan reports a clean zero with the
  defect on screen.

## 0.2.1 — 2026-09-04

### Fixed

- The version disagreed with itself. `pyproject.toml` and `CITATION.cff` were
  bumped to 0.2.0 while `cryosweep_core/__init__.py` was left at 0.1.0 and the
  CHANGELOG had no 0.2.0 entry, so `cryosweep --version` reported the wrong
  number and `test_version_consistency` failed. **0.2.0 was released with that
  inconsistency**; its archive reports 0.1.0 and does not pass its own test
  suite. This release is the corrected one — prefer it over 0.2.0.

## 0.2.0 — 2026-09-04

First *published* release. 0.1.0 was tagged but never released, and it predates
the fixes below — which is why the DOI is minted here rather than there.

### Fixed

- **Golden fixtures were being LF-normalised**, so byte-exact comparisons passed
  in the working tree that wrote them and failed in every fresh clone
  (`*.golden -text` in `.gitattributes`).
- **A residual made of pure rounding was reported as a lambda anomaly.** On a
  featureless curve the quartic fits to machine precision, so the linear-algebra
  backend decided whether a phase transition existed: it declined on macOS and
  fired on Linux. Now gated on an absolute floor relative to the data span.
- Numeric oracles compare by tolerance rather than serialized text, which had
  pinned them to one machine's BLAS.

### Changed

- **Qt is an optional extra.** `pip install cryosweep` gives the core and CLI
  with no Qt at all; `pip install 'cryosweep[gui]'` adds the desktop app. The
  dependency is `PySide6-Essentials` rather than the `PySide6` meta-package,
  which drags in 175 MB of Addons this codebase never imports.
- `cryosweep-gui` without the extra prints how to install it instead of raising
  a ModuleNotFoundError traceback.
- Every GitHub Action is pinned to a commit SHA, with Dependabot proposing moves
  so the pins cannot rot. CI runs Python 3.11 and 3.12.
- README links are absolute, so they resolve on PyPI instead of 404-ing, and the
  README now shows the application.

### Added

- Release publishing to PyPI via Trusted Publishing (OIDC, no stored token).
- `.zenodo.json`, so the DOI record carries the author and ORCID.

## 0.1.0 — 2026-09-04

First public release. There is no public history before this version, so this
entry is a summary of what ships, not a diff.

This is a **0.x** release, which under semantic versioning means the interfaces
are not yet frozen. Everything below works and is tested; what 0.x reserves is
the right to change the CLI JSON envelope, exit codes or CSV columns without a
major bump. Tagging **1.0.0** is what freezes them — see "Versioning" in the
README.

### Analysis probes

- **Magnetization (VSM)** — QD VSM and MPMS bare-CSV formats; χ and 1/χ vs T;
  Curie-Weiss fit (θ, C, μ_eff) with a window-sensitivity ladder; multi-field
  M(T) segmentation (one physical field, one curve) and M(H) loops; a 1/χ
  display guard where χ crosses zero.
- **AC susceptibility (ACMS)** — χ′/χ″ per (frequency, amplitude, field) group;
  superconducting screening-step detection with T_c onset/mid; χ″ peak /
  freezing temperature; molar normalization when molar mass and sample mass
  are supplied.
- **Thermal transport (TTO)** — κ, Seebeck, ρ, ZT; Wiedemann-Franz
  decomposition (κ_e, κ_ph) and Lorenz ratio; κ_ph power-law fit with window
  ladder and method cross-check; RRR ± σ; thermal-gradient and Seebeck
  sign-oscillation integrity warnings; opt-in ±1σ error bands.
- **Resistivity** — QD Resistivity and AC Transport formats; ρ(T)/ρ(H) from
  geometry or the instrument column; RRR ± σ; magnetoresistance per field
  loop; resistive superconducting T_c with a narrowness gate; power-law /
  Fermi-liquid low-T fit with cutoff ladder.
- **Heat capacity** — Debye-Einstein full-range Cp(T) fit; low-T Cp/T vs T²
  model family (Debye T³, T³+T⁵, spin-fluctuation); multi-field engine;
  opt-in Schottky anomaly; entropy S(T) with an R ln(2J+1) match verdict;
  transition search.
- **Hall effect** — antisymmetrized R_xy(H), R_H, carrier density, mobility;
  temperature-dependent R_H(T); the two σ families (fit residual vs
  instrument noise) reported separately.

### Interfaces

- `cryosweep` CLI: one JSON object per command, meaningful exit codes
  (0 ok / 10 gated / 11 low-confidence / 2 bad input), byte-stable output,
  JSON Schemas, tidy CSV export, publication plot rendering (PNG/PDF/SVG),
  batch pipelines. An agent guide ships in `skill/cryosweep/SKILL.md`.
- `cryosweep-gui`: PySide6 desktop app on the same Qt-free analysis core.

### Design commitments

- Fits **decline** rather than report a number that is not a measurement
  (search-bound pins, unresolved exponents), and window-sensitive results say
  so instead of quoting a bare σ.
- Required inputs the file does not carry (molar mass, sample mass, thickness)
  **gate** the analysis with a named remedy instead of guessing.
- Runnable example data for every probe in `examples/`; known defects — display,
  ergonomics, and two Hall correctness bugs found on real data — are documented
  in `KNOWN-ISSUES.md` rather than hidden.
