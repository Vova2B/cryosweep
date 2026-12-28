# Analysis options (change the result, and so every figure)

Linked from [SKILL.md](../SKILL.md). The flag list with defaults is the generated block in SKILL.md and `cryosweep options --json`; this page carries the physics behind them.

- Common: `--out STEM` (default `cryosweep_out`), `--unit-system CGS|SI` (default CGS), `--molar-mass G_PER_MOL`, `--mass-mg MG`
- Resistivity geometry, ρ = R·A/L from the resistance column: A = `--area-mm2` (or
  `--width-mm` × `--thickness-mm`), L = `--length-mm` (voltage-contact distance). Complete
  geometry takes precedence over the file's resistivity column, for `analyze` and for the Hall
  ρ_xx (mobility); the bridge then carries `rho_source: "geometry"`, flag
  `rho_from_resistance_and_geometry`, the `geometry` used, and `rho_column_consistency`
  (ρ_column/(R·A/L), flagged `rho_column_geometry_mismatch` beyond ±3 %). A file whose ρ
  column is missing or in an unrecognised unit **gates** with `need: "sample_geometry"` when
  no geometry is given — never supply a geometry you did not measure. (`--width-mm` also feeds
  the hall-tdep current-density-J capability; Hall's R_H still takes `--thickness`.)
- Resistivity MR: `--no-mr-symmetrization` turns off the branch-paired odd/even separation. It is on by default; see [declines.md](declines.md).
- Resistivity MR at a common field: `--mr-field TESLA` (`resistivity.mr_field_T`; default: the smallest |B|max among the loops). Read `rho_h_curves[].mr_percent_at_common_field` at `mr_common_field_T` (basis `mr_common_field_basis`: `even` or `raw`) to compare MR across temperatures; `null` + `mr_flags: ["mr_field_short"]` = the loop stops short of the field (declined, never extrapolated).
- Resistivity power-law window: `--rho-fit-tmin K` / `--rho-fit-tmax K` (`resistivity.power_law_fit_min_k` / `_max_k`; default the automatic T ≤ 30 K). The ladder runs inside it; `power_law.fit_range` says what was fitted. Use it when a step or upturn sits in the automatic window — and say that you set it.
- MR figures (which part, how drawn, layout, loop filter): see [figures.md](figures.md) and the MR knobs in SKILL.md. `resistivity_mr_pct_t` plots the common-field MR (`--mr-field`) and names the field on its axis.
- Resistivity even-MR ρ(0): `--mr-rho0 remanent_pair|main_post_mean` (`resistivity.mr_rho0_baseline`, default `remanent_pair`) and `--mr-rho0-down interpolate|nearest` (`resistivity.mr_rho0_down`, default `interpolate`), in `analyze`, `plot` and `export`. The caption below an MR figure names it (short form `ρ(0): rem. pair, interp.`; the full wording "ρ(0): remanent pair, down(0) interpolated" is in the PNG Description / PDF Subject / SVG description). In `even` mode a loop without an even part is left out and named in the figure caption; `--mr-raw-fallback` (`PlotSpec.mr_raw_fallback`) draws it hollow + dashed as "raw, no even part". A layout's `curves` lists loop keys (`b1:H:<T>:0`, `b1:mrT`); `mr_parts` then picks the part.
- Probe override: `--probe KEY` (e.g. force `hall` on a resistivity-format file with `export`/`plot`)
- Hall: `--hall-channel N` (required; omitting it gates with a remedy), `--thickness T --thickness-unit mm|um|nm`, `--long-channel M` or `--long-file F` (un-gates mobility), `--geometry-sign 1|-1`, `--temp-interval K` (hall-tdep binning), `--combine-repeat-loops` (opt-in, see [hall.md](hall.md)), `--allow-mixed-pairs` (hall-tdep: publish n from ±B pairs that mix warming/cooling, drives or runs — the pair flags stay; [hall.md](hall.md)), `--ahe-branch [--ahe-hc T:HC,...] [--ahe-bmin T] [--ahe-hc-margin T] [--no-ahe-drift] [--ahe-keep-first]` (opt-in branch-resolved anomalous Hall, [hall-ahe.md](hall-ahe.md))
- `--max-gap-s S` (default 1800; 0 = off): rows more than S seconds apart with no reading
  between are never one sweep, VSM block or Hall loop. Read from the `Time Stamp (sec)` /
  `Time` column; a file without timing is never split. Hall results report it as
  `data.max_gap_s` and the gaps acted on as `data.time_gaps` (`{row, t_h, gap_h}`); VSM
  results carry a warning naming them.
- `--config FILE` — a RunConfig JSON (`cryosweep schema config` prints its schema). This is
  the ONLY route to the heat-capacity controls (`heatcapacity.schottky_enabled`,
  `transitions_enabled`, fit windows, `entropy_*`, `full_init`/`full_fixed`) and to
  `quality.exclude_outliers`; explicit flags override the file per key.
  E.g. `{"heatcapacity": {"schottky_enabled": true}}`.
- **Heat-capacity fit windows vs the curve** (config only, no flags):
  `heatcapacity.lowt_fit_min_k` / `lowt_fit_max_k` (default ≤ 10 K) and
  `full_fit_min_k` / `full_fit_max_k` bound the points that are **fitted**. The curve is not
  confined to that window: `data.full_fit.t_grid`/`cp_fit` (Debye-Einstein) run from 0 K to
  the highest data temperature, or to `heatcapacity.full_curve_max_k` if set, and each
  `data.lowt_fits[].t2_grid`/`cp_over_t_fit` (x = T², y = Cp/T) runs from T² = 0 to the top
  of the low-T window; so do the per-field low-T fits in `data.field_groups[].fits[]`, which
  carry the same keys. **Read `fit_range` (K) and the parallel `in_fit_window` list to know
  which points were fitted** — outside them the curve is the model extrapolated, and on real
  data it can sit far from the measurement. `<stem>.model_curves.csv` has the same rows with
  an `in_fit_window` column (1/0). The Schottky and transition curves' `t_grid` still cover
  their fit window only.
- **Curie-Weiss fit windows vs the curves** (flags or config): `--cw-tmin`/`--cw-tmax`
  (`vsm.cw_fit_min_k`/`cw_fit_max_k`) bound the points the Curie-Weiss fit and its
  `cw_ladder` use; `--cw-mod-tmin`/`--cw-mod-tmax` (`vsm.cw_mod_fit_min_k`/`cw_mod_fit_max_k`)
  bound the modified fit, separately; `--cw-curve-max` (`vsm.cw_curve_max_k`) sets the upper end
  of the drawn curves (a value below a fit window's top is raised to it, with a warning
  naming `vsm.cw_curve_max_k`). The exported arrays are never windowed. `data.fit_curve` and
  `data.fit_modified_curve` carry `t_grid`, `inv_chi_fit` (in `inv_chi_unit`), `in_fit_window`,
  `fit_range`, `window_k`, `zero_crossing` and `reason`: each curve starts at 1/χ = 0 at its own
  θ and runs to the highest data temperature. **`zero_crossing: false` means the curve is the
  fit window only** — `reason` says why (`C_nonpositive`, `theta_in_window`, `pole_in_window`,
  `theta_out_of_range`). The plain fit carries the same reason in `fit.quality_flags` and the
  status is then `low_confidence` (C ≤ 0 also makes `mu_eff` null). A fit flagged
  **`theta_out_of_range`** (θ below −T_max of its window) keeps its numbers but describes no
  Curie-Weiss regime — do not quote its θ or μ_eff. **Declined modified parameters:** a
  modified-fit parameter pinned at a fit bound or with σ ≥ |value| (or σ = 0) is `null` in JSON
  and blank in CSV, flagged `<param>_at_bound` / `<param>_unresolved` (C, theta, chi0; μ_eff
  goes with C; any `_at_bound` withholds the whole fit, the numbers under
  `fit_modified.withheld`). With any of C, θ, χ₀ declined the modified curve is empty
  (`reason` = that flag) and is neither drawn nor exported; the figure annotation reads
  `modified CW declined (<flag>)`. `fit_modified.params`/`sigma` values may be `null` —
  handle it before formatting. A flagged plain fit adds a `quality_flags` row (model `curie_weiss`) to
  `derived.csv`.
  A window that leaves < 3 points: that fit is `null`, the status `low_confidence`, and a warning
  names the config key; widen the window. `<stem>.model_curves.csv` carries the curves
  (`model,x,y,in_fit_window`); `derived.csv` carries the modified fit's parameters as rows with
  `model = curie_weiss_modified` (plus a `quality_flags` row when flagged).
