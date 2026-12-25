# Export contract (export_contract 1, cryosweep 0.8.0)

`cryosweep export <file> --out <stem>` (and the GUI's "Export CSV") writes a set of sibling
files next to `<stem>`. The JSON envelope (`cryosweep analyze`) is a separate contract and is
not changed by this one.

## Rules every probe follows

1. **One declared header per table.** Every column of every CSV is listed in
   `cryosweep_core/io/export_contract.py` with the JSON key it is read from, its unit and,
   where 0.8.0 renamed it, its pre-0.8 name. `tests/core/test_export_contract.py` fails on
   any header that is not declared, for every shipped example.
2. **Units in the header** as `name (unit)`. A bare name is either dimensionless (`r2`,
   `zt`, `lorenz_ratio`) or a label (`curve_type`, `x_unit`, `flags`). A few older
   unit-in-name columns that 0.8.0 did not rename (resistivity `.derived.csv`, VSM
   `rung_tmin_k`) carry their unit in `meta.json → columns`.
3. **A header even with zero rows.** A gated or empty run writes the declared header and no
   rows, never an empty file.
4. **`direction`** is `up`, `down`, `both` (one curve whose constituent sweeps run both
   ways, e.g. a resistivity ρ(H) ±B loop; read from the JSON `directions`), or blank when the
   JSON records no direction. ACMS/TTO `mixed` (an undivided group) is blank, not `both`.
5. **Warnings.** When the run has warnings, every value-bearing CSV starts with a `#` block
   whose first line is `# cryosweep: this file has a comment header - re-read with
   comment='#'`. A sibling `<stem>.warnings.txt` carries the same text. `capabilities.csv`
   never has the block. Read with `pandas.read_csv(path, comment="#")`. Python's `csv`
   module has no comment support, so strip `#` lines before `csv.DictReader`.
6. **Nothing the JSON does not hold.** A column exists only if its values come from the
   result JSON. An export never derives a value the analysis did not make: a declined
   value is a blank cell, and a split or σ that the JSON lacks is not written.
7. **New columns go last, and new tables go in new files.** Existing column order does not
   change.

## Files

| probe | tables (`<stem>.<table>.csv`) |
|---|---|
| hall | `points`, `curves`, `hall_ladder`¹, `hall_ahe`², `hall_ahe_ladder`², `hall_ahe_down`², `capabilities` |
| hall_tdep | `points`, `odd_part` (when a point has an odd part), `capabilities` |
| resistivity | `curves`, `derived`, `mr_percent`, `mr_even`, `capabilities` |
| heatcapacity | `fit_params`, `comparison`, `model_curves`, `points`, `entropy`¹, `field_dependence`¹, `schottky`¹, `transitions`¹, `hc_ladder`¹, `capabilities` |
| acms | `chi`, `features`, `capabilities` |
| tto | `tto`, `tto_summary`, `capabilities` |
| vsm (and MPMS) | `points`, `fit_params`, `derived`, `model_curves`, `t_blocks`¹, `loops`¹, `capabilities` |

¹ only when the result has that content. ² only with `--ahe-branch`.
Every probe also writes `<stem>.meta.json`, and `<stem>.warnings.txt` when there are
warnings.

- Hall `curves`: `temperature (K)`, `curve_type`, `field (T)`, `R (Ohm)`. `curve_type` is
  `R_xy_raw` (signed B, measurement order), `R_xy_antisym` (on the |B| grid) or `R_xx_raw`
  (only with a same-file longitudinal channel). There is no σ column and no up/down split,
  because the JSON holds neither.
- VSM `t_blocks`: one row per point of every M(T) block × monotone ramp. χ and 1/χ follow
  `unit_system`. There is no "fitted" column: the JSON does not record which block the
  Curie–Weiss fit used. `points.csv` remains the fitted segment.
- `fit_params.csv` (VSM) has 4 columns without a window ladder and 9 with one. A fit that
  carries quality flags but has no ladder adds a 5th, `flags`. With `vsm.cw_ladder_tmax_k`
  (the T_max ladder) a 10th, `rung_tmax_k` (K), is appended and the rung rows are tagged
  `theta(T<=30K)` instead of `theta(T>=25K)`.
- VSM `model_curves`: `model` (`curie_weiss` / `curie_weiss_modified`), `x` (T, K), `y` (1/χ in
  the result's `inv_chi_unit`, stated in `meta.json → columns`), `in_fit_window` (1/0). This is
  the same header as heat capacity's. Each curve runs from 1/χ = 0 at its own θ to the top of
  the data (or `vsm.cw_curve_max_k`). A modified fit with any declined parameter has no rows.
  The table is header-only when no fit produced a curve. `derived.csv` appends the modified
  fit's rows (`model = curie_weiss_modified`) and a `quality_flags` row per flagged fit.
- Hall `points.csv` appends `fit_bmax (T)` (the top |B| the headline fit used), `r_h_fit_model`
  (`free_intercept` / `through_origin`), `R_H_free_intercept (m^3/C)`, `R_H_through_origin
  (m^3/C)` and `asym_intercept_free (Ohm)`. Both fits are always on the same window
  (`hall.fit_bmax_T` and `hall.fit_through_origin`, 2026-11-19).
- Hall loop instances (0.8.0): a temperature measured more than once is one row per loop
  instance, so **several rows can share one `temperature (K)`**. `points.csv` appends
  `loop_index` (0, 1, … in time order at that temperature), `n_loops_at_temperature`,
  `t_start (h)` and `t_end (h)` (hours after the file's first timed row; blank without a time
  column); `hall_ladder.csv` appends `loop_index`. Key Hall rows by (temperature, loop_index).
- Resistivity `mr_percent.csv` appends the branch-paired odd/even separation of each field
  loop (0.8.0): `mr_odd_contaminated` (blank = unknown), `mr_even_percent_at_max_field` (%),
  `mr_even_max_abs_field (Oe)`, `rho0_even (Ohm*cm)`, `rho0_source`, `odd_fraction`,
  `noise_fraction`, `drift_per_hour (Ohm*cm/h)`, `drift_sigma_per_hour (Ohm*cm/h)`,
  `symmetrization_flags` (among them `drift_fit_outliers_excluded`, count in the JSON's
  `symmetrization.drift_fit_outliers_excluded`, and `mr_nonpositive_declined`, which leaves the
  even columns blank; the raw one-branch columns stay, labelled by `mr_common_field_basis`), `rho0_zero_field_tol (Oe)`, `rho0_zero_field_tol_source`, and the loop
  instance the row describes, `mr_loop_index` of `n_loops_at_temperature`. The one-branch
  `mr_percent_at_max_field` never travels without `mr_odd_contaminated` beside it. Then the MR
  at a common field (`resistivity.mr_field_T`): `mr_percent_at_common_field` (%),
  `mr_common_field (T)` (the field it was evaluated at), `mr_common_field_basis` (`even` / `raw`),
  `mr_raw_percent_at_common_field`, `mr_odd_percent_at_common_field` (%) and `mr_flags`
  (`mr_field_short`: the loop stops short of the field; the value is blank, never extrapolated).
  Then the zero-field baseline of the even MR (R9): `rho0_baseline` (`remanent_pair` default |
  `main_post_mean`; `resistivity.mr_rho0_baseline`), and both baseline values side by side,
  `rho0_remanent_pair (Ohm*cm)` and `rho0_main_post_mean (Ohm*cm)` (blank where that baseline
  has no zero-field reading on both branches; `rho0_even (Ohm*cm)` is the one used), and
  `rho0_down_method` (`interpolate` default | `nearest`; `resistivity.mr_rho0_down`), and
  `mr_common_field_pairing` (`down+return` | `up+return` | `both_pairs`: the time-reversal
  pair(s) behind an even-basis `mr_percent_at_common_field`; blank for the raw basis).
  Then the rho(0) band: `rho0_end0 (Ohm*cm)` (the second rho(0), from the return's separate 0 T
  end reading; equal to `rho0_even` when the return reaches 0 T on its own sweep step),
  `rho0_band_min (Ohm*cm)`, `rho0_band_max (Ohm*cm)`, `rho0_end_reading_rel_diff`
  (rho0_end0 / rho0 - 1; flag `rho0_end_reading_differs` above 0.5 %),
  `mr_percent_at_common_field_end0` and `mr_even_percent_at_max_field_end0` (%: the same MR
  normalised by rho0_end0). Every other MR value uses `rho0_even` (the swept pair).
  Then the drift-extrapolation columns (flag `rho0_drift_extrapolated`; blank otherwise):
  `rho0_uncorrected (Ohm*cm)` (rho(0) with the readings that lie outside the drift-fit window by
  more than their branch's sweep time from 1 T to 0 uncorrected; the band spans it too),
  `rho0_drift_rel_shift` (rho0_uncorrected / rho0 - 1), `mr_percent_at_common_field_uncorrected`
  and `mr_even_percent_at_max_field_uncorrected` (%: the same MR normalised by rho0_uncorrected).
  `.mr_even.csv` adds `rho0_end0 (Ohm*cm)` and `mr_even_percent_end0` per row.
- Resistivity `mr_even.csv` (0.8.0): one row per main-branch field with a mirror reading:
  `channel`, `held_temperature (K)`, `field (Oe)`, `rho_even (Ohm*cm)`, `rho_odd (Ohm*cm)`,
  `mr_even_percent`, `rho0_even (Ohm*cm)`, `rho0_source`, `rho0_baseline`. Header-only when no
  loop separated.
- Fit objects in the JSON: `chi2_red` is always `null` (not computed). `covariance` is filled only
  by the Curie-Weiss fits (an empty list elsewhere) and is `null` when the modified Curie-Weiss
  fit is declined; the original is under `withheld.covariance`.
- Heat capacity `hc_ladder`: the low-T fit-window ladder of the chosen model, one row per
  rung (`t_max (K)` falling; rung 0 is the published fit). γ/β/θ_D each with its σ_stat;
  a declined value is a blank cell and is named in `declined`. The spreads themselves stay in
  the JSON (`gamma_spread`, `theta_D_spread_k`): a spread is not an error bar.

## meta.json

Core keys, the same for every probe:

| key | meaning |
|---|---|
| `export_contract` | `1`. Absent means a pre-0.8 export |
| `cryosweep_version` | the cryosweep that wrote the files |
| `probe`, `status`, `confidence`, `warnings` | as in the envelope |
| `source_name`, `sha256` | input file basename and hash. The input path is not stored |
| `instrument_app_version` | the instrument software version from the .dat header (pre-0.8: `app_version`) |
| `config` | the RunConfig used |
| `files` | `{table: file name}` |
| `columns` | `{table: {column: {unit, json_key, old_name}}}` |

Probe extras keep their pre-0.8 names: `hall_channel`, `thickness_m`,
`longitudinal_source`, `sample_width_m` (hall_tdep), `rho_source` (resistivity),
`comparison` and `full_fit_available` (heat capacity), `unit_system`, `units` and
`sample_inputs` (VSM; `units` still maps a points-table JSON key to its unit).

## Legacy names (0.8.x only)

`cryosweep export ... --legacy-names` or `export_result(..., legacy_names=True)` writes the
leading lines of every 0.7 file exactly as 0.7 wrote them: the header names, the `direction`
encoding (resistivity integers, ACMS/TTO `mixed`), the `#` warning block only on Hall and
Hall-tdep `points.csv`, and the empty header line of a gated VSM run. `meta.json` keeps every
0.7 key with its 0.7 value except `source`, which is dropped because it held the input path.
It adds `legacy_names: true` and the 0.8 keys. The new 0.8 files are still written. Config
keys added after 0.8.0's own (`vsm.*`, `hall.fit_bmax_T`, `hall.fit_through_origin`,
`hall.combine_repeat_loops`, `geometry.cross_section_mm2`, `stability.max_gap_s`,
`resistivity.mr_*`, `resistivity.power_law_fit_*`) are left out of a legacy `meta.json → config` while they are at their
defaults, and the columns appended for them (Hall `points.csv` fit-window and loop-instance
columns, `hall_ladder.csv` `loop_index`, the `mr_percent.csv` odd/even columns) are not
written in legacy mode. `mr_even.csv` is a new file and is written with its 0.8 names, except
`held_temp_k` and `field_oe` in legacy mode.
`tests/core/test_export_contract.py` checks this against hashes of a 0.7 export of all 12
examples (`tests/core/fixtures/legacy_names_0_7.json`). The rename table is in CHANGELOG 0.8.0.

## Figure size (two modes)

Figures (`cryosweep plot`, the GUI's "Save plot" and batch export) are not part of the CSV
contract above, but their size follows one rule, set by `GlobalStyle.size_mode` and
`GlobalStyle.size_preset` (`--style-file`, or `--figure-preset NAME` on the CLI):

- **Canvas mode** (`size_mode: "canvas"`, `size_preset: "custom"`; the default). The file
  measures `width_mm x height_mm` exactly (a plot's own `spec.width_mm/height_mm` wins) at
  `dpi`. The canvas never grows: an outside legend is fitted into it and the data panel gets
  whatever the decorations leave.
- **Panel mode** (any preset other than `custom`, or `size_mode: "panel"`). Every main data
  panel measures `panel_w_mm x panel_h_mm` (the preset's P) and the canvas is derived as the
  panel grid plus the measured decorations. The canvas **grows** for an outside legend or a
  twin axis, up to `max_width_mm` (the column width). A row of panels that does not fit is
  stacked (`multi_panel: "auto"`); a single panel that still does not fit is narrowed, with a
  `figure size: ...` warning. A plot's explicit `spec.width_mm/height_mm` keeps canvas mode.

| preset | font | panel P (mm) | width cap (mm) |
|---|---|---|---|
| `paper-1col` | 9 pt | 66 x 50 | 85 |
| `paper-2col` | 9 pt | 66 x 50 | 170 (single panels keep the one-column size) |
| `report` | 9 pt | 66 x 50 | 160 (A4, 25 mm margins: UNCONFIRMED) |
| `slide` | 16 pt | 120 x 80 | 320 (placeholder: UNCONFIRMED) |
| `custom` | `font_pt` | `width_mm x height_mm` canvas | none |

In both modes tick labels use `font_family` at `tick_size` (else `font_pt`), and inset text
uses `inset_font_pt` (else max(`font_pt` - 2, 7) pt). An inset whose box is too small for that
text is left out and the figure says so. `insets: false` leaves every inset out (the low-T insets
and the opt-in `fit_inset` on ρ vs T²).
