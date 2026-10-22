---
name: cryosweep
description: Drive the headless cryosweep CLI to analyze Quantum Design PPMS/MPMS .dat files across seven probes (vsm, heatcapacity, resistivity, hall, hall_tdep, acms, tto), fit physics models, export tidy CSVs and publication plots — for unattended/agent use. Covers the JSON envelope, exit codes, gating remedies, and the fit-decline discipline an agent must respect when parsing output.
---

# cryosweep — agent guide

Installed (`pip install .`) the console script is `cryosweep`; from a source checkout run
`python -m cryosweep_cli` — identical CLI. Every command except `report` prints ONE JSON
object on stdout (sorted keys, strict RFC-8259 — never bare NaN/Infinity, so byte-stable
and safe to diff/cache); logs go to stderr; the exit code encodes `status`.

Probes: `vsm`, `heatcapacity`, `resistivity`, `hall`, `hall_tdep`, `acms`, `tto`.
`cryosweep probes` is authoritative — the registry is the contract, this list is documentation.

## Commands

| command | output |
|---|---|
| `cryosweep detect <file>` | `data: {probe, score}` — detected probe + score |
| `cryosweep analyze <file>` | full `Result` envelope (`fit` is an exact alias) |
| `cryosweep hall <file> --hall-channel N` | analyze with probe forced to `hall` (`hall-tdep` → `hall_tdep`) |
| `cryosweep export <file> --out stem` | analyze + write CSVs; `data.exported` maps name → path |
| `cryosweep report <file>` | Markdown on stdout (NOT JSON); exit code still per status |
| `cryosweep plot <file> --out stem` | analyze + render; `data.plot`/`data.plots` list the files |
| `cryosweep probes` / `fits` / `plots` / `observables` | with no file, all four print the SAME global registry dump `{probes, fits, plots, observables}`. With a file, the dump becomes file-aware: `plots` filters to the detected probe and each entry carries `available` (can THIS file draw it, with the flags supplied) plus top-level `probe`/`file` — use `cryosweep plots <file>` after a render refuses with `no series selected` |
| `cryosweep schema <name>` | JSON Schema; names: `result`, `fit`, `config`, `analyze:vsm`, `analyze:hc`, `analyze:resistivity`, `analyze:hall`, `analyze:hall_tdep`. Bad/missing name → usage on stderr, exit 3 |
| `cryosweep run pipeline.json` | `{"steps": [{"command": "analyze", "file": "a.dat"}, ...]}` → `{"results": [...], "exit": <worst step>}` — worst by SEVERITY (error > gated > low_confidence > ok), NOT by numeric code. ONLY `detect`/`analyze` are legal step commands (step `options`: `molar_mass`, `mass_mg`, `unit_system`); any other command fails validation and ABORTS the whole pipeline (`results: []`, exit 2). To batch export/plot, loop the shell over `cryosweep export`/`plot` instead |

### VSM M(H)-only export

A VSM file with field loops but no M(T) ramp analyzes `ok` with `data.fit = null`. Its
`<stem>.points.csv` holds the loops — columns `loop_index`, `temperature (K)` (the loop
setpoint), `field (Oe)`, `moment_per_fu (mu_B/f.u.)`, rows in measurement order — and
`fit_params.csv` / `derived.csv` are header-only (no fit ran; do not read them as empty fits).

### Hall CSV exports carry a leading `#` comment block — read with `comment='#'`

Whenever a Hall (`hall`/`hall_tdep`) export has run-level warnings, `<stem>.points.csv` opens
with those warnings as `#`-prefixed lines before the header row (a sibling `<stem>.warnings.txt`
carries the same text without the `#`). The one-line fix, always safe to apply:

```python
pandas.read_csv(path, comment="#")
```

Skip it and a naive `pandas.read_csv(path)` does NOT silently return a plausible-looking
DataFrame with an extra row — it either raises `ParserError` (measured on a real export:
`"Expected 3 fields in line 3, saw 26"`) or, on files where pandas' implicit-index heuristic
takes the other branch, returns a single column whose NAME is the remedy sentence itself
(`csv.DictReader` does the same: its first key is that sentence). **This is a deliberate fix** —
before the comment block opened with a short comma-free marker line, a naive read was measured
returning a 10×3 DataFrame of nonsense and raising nothing at all, because the warning prose
contains commas and pandas split the header line into three plausible-looking columns. Either
way — before or after — `numpy.loadtxt`, Origin and gnuplot already honour `#` and need no
change; only a naive comma-splitting reader is at risk, and it is now loud rather than silently
wrong. This matters most here because an agent parsing a Hall CSV unattended has no human
looking at the DataFrame to notice a bad shape — check for a `#`-prefixed first line before
trusting one.

## Result envelope + exit codes (branch on BOTH)

Envelope keys: `{status, confidence, confidence_parts, data, diagnostics, warnings, gate, errors, provenance}`.

| status | exit | meaning | recovery |
|---|---|---|---|
| ok | 0 | usable result | — |
| gated | 10 | a required input is missing | each `gate[]` entry carries `need`, `reason`, `remedy.flag` + `remedy.example` — re-run with the flag |
| low_confidence | 11 | result emitted, but read `warnings` before trusting it | e.g. CW window reaches below \|θ\| → inspect `cw_ladder` |
| error | 2 | bad/unreadable input | fix the file/args |

Exits 10/11 STILL print a full envelope — parse it, don't treat them as hard failures.
Even `error` prints an envelope (with `errors[]`), never a bare traceback.
`export` on a gated file still exits 10 and writes the CSV files, but they hold headers/no
rows — supply the gate remedies to get data.

**Remedy examples are SYNTAX, not values.** `remedy.example` (e.g. `--molar-mass 200.0`)
shows how to spell the flag; the NUMBER must come from the actual sample (its formula
weight, measured mass, measured thickness). Plugging in the example number produces
quantitatively wrong physics (χ_mol and μ_eff scale with it) with no warning — the one
failure this tool exists to prevent. If you cannot obtain the real value, STOP AND ASK;
never substitute a plausible one.

## Options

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
- Resistivity MR: `--no-mr-symmetrization` turns off the branch-paired odd/even separation. It is on by default; see DECLINE discipline below.
- Probe override: `--probe KEY` (e.g. force `hall` on a resistivity-format file with `export`/`plot`)
- Hall: `--hall-channel N` (required; omitting it gates with a remedy), `--thickness T --thickness-unit mm|um|nm`, `--long-channel M` or `--long-file F` (un-gates mobility), `--geometry-sign 1|-1`, `--temp-interval K` (hall-tdep binning), `--combine-repeat-loops` (opt-in, see below), `--allow-mixed-pairs` (hall-tdep: publish n from ±B pairs that mix warming/cooling, drives or runs — the pair flags stay)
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
  goes with C). With C or θ declined the modified curve is empty (`reason` = that flag) and is
  neither drawn nor exported; a declined chi0 alone leaves the curve. **Any FitResult
  `params`/`sigma` value may be `null`** (schema: number or null, every probe) — handle it
  before formatting. A flagged plain fit adds a `quality_flags` row (model `curie_weiss`) to
  `derived.csv`.
  A window that leaves < 3 points: that fit is `null`, the status `low_confidence`, and a warning
  names the config key; widen the window. `<stem>.model_curves.csv` carries the curves
  (`model,x,y,in_fit_window`); `derived.csv` carries the modified fit's parameters as rows with
  `model = curie_weiss_modified` (plus a `quality_flags` row when flagged).
- Plot: `--plot-kind KEY` (default: probe's default kind; keys from `cryosweep plots`), `--all` (every kind → `<prefix>_<kind>.<fmt>`; mutually exclusive with `--plot-kind`), `--format png,pdf,svg` (comma list, default png), `--dpi N`, `--tight`, `--style-file JSON`, `--layout-file JSON`
- An unavailable plot kind is NOT an error: `data.plot` is null and a warning explains — check it.

### Hall: one point per LOOP INSTANCE, not per temperature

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

### --layout-file / --style-file shapes

`--layout-file` is a PlotLayout: per-plot settings live under each entry's `"spec"`
(fields: `xmin/xmax/ymin/ymax`, `xscale/yscale`, `curves`, `error_band`,
`fit_window_shade`, `robust_view`, `width_mm/height_mm`, …). `--style-file` is a flat
GlobalStyle (`grid`, `legend_loc`, `font_pt`, `field_unit: "Oe"|"T"`, …). Both are defined
in `cryosweep_core/plotting/spec.py`.

```json
{"plots": [{"kind": "tto_kappa_t", "spec": {"error_band": true}}]}
```

Unknown keys (a typo, or a spec boolean at the wrong nesting level) are IGNORED with a
warning in `warnings[]` and on stderr — after supplying either file, check `warnings[]`
before claiming the figure has the requested feature.

### Choosing --hall-channel on an unfamiliar file

The Hall bridge is the one whose resistance is odd in B (sign flips with field). The GUI
auto-detects it; the CLI does not — but `cryosweep analyze <file>` (as resistivity) runs
the same detector when the file contains field sweeps: `data.excluded_hall_channel` is the
detected Hall-wired bridge (`excluded_hall_source: "detected"`). On a pure
temperature-sweep file nothing can be detected — the channel must come from the
measurement notes; do not guess.

## DECLINE discipline — read flags before numbers

Some fits refuse to report a number that is not a measurement. Blank CSV cells there are
deliberate, not a parse error; the flags column carries the machine-readable reason.

- **Resistivity power-law** (ρ = ρ₀ + A·Tⁿ): decline flags `n_at_bound` (n pinned at the
  [0.5, 6.0] search bound) and `n_unresolved` (σ_n ≥ |n|) ⇒ CSV cells `power_law_n`,
  `power_law_A`, `power_law_r2`, `residual_rho_ohm_cm` are BLANK and `power_law_flags`
  carries the reason; in JSON `residual_rho` and `power_law_n_spread` are null while the
  `power_law` object keeps `r2`/`quality_flags` for transparency.
  `rho0_unresolved` is NOT a decline: n is still real, only ρ₀ and the fit line are withheld.
- **Resistivity magnetoresistance**: `rho_h_curves[].mr_percent_at_max_field` is the legacy
  one-branch MR and includes any Hall pickup of the voltage contacts. Read
  `mr_odd_contaminated` first: `true` ⇒ quote `symmetrization.mr_percent_at_max_field`
  instead (branch-paired even part, drift removed, ρ(0) = measured zero-field value;
  `symmetrization.max_abs_field_oe` is its field). `null` ⇒ the loop could not be separated
  (`symmetrization.applicable: false`, reason + flags `unipolar` / `no_return_branch` /
  `multiple_loops_in_group`; always with `odd_not_removed`) — the legacy value is then of
  unknown contamination, not clean.
  - Repeated measurements: when `n_loops_at_temperature` > 1 the drawn loop holds every
    instance at that setpoint, but the MR values and `symmetrization` describe ONE loop
    instance, `mr_loop_index` (0, 1, … in time order; flag `repeat_loop_at_temperature`).
    The other instances' MR is not reported (KNOWN-ISSUES 44) — do not read the row as an
    average over them.
  - These flags qualify the even value:
    - `rho0_interpolated`: no reading within `symmetrization.zero_field_tol_oe` of 0 T on both branches. By default the tolerance is half the field step near 0 T, capped at 500 Oe; `zero_field_tol_source` is `auto` or `config`.
    - `drift_not_estimable`.
    - `virgin_branch_paired`.
  - `rho0_unavailable` withholds the even value.
  - The capability `mr_field_symmetrization` summarises the run.
  - `--no-mr-symmetrization` (config `resistivity.mr_symmetrization: false`) turns the separation off. The flags are then `disabled_by_user` and `mr_odd_contaminated` is null; do not read that null as clean.
  CSV: appended columns in `<stem>.mr_percent.csv`, curves in `<stem>.mr_even.csv`.
- **TTO κ_ph power fit**: declines on `n_at_bound` or `degenerate_window` (or r² ≤ 0);
  `kappa_e_dominant` and `window_sensitive` describe a real fit and do NOT decline.
- Verified demo: `export examples/resistivity_superconductor.dat` → channel 1 (the
  superconductor: its ≤30 K window has no power-law regime) has all four cells blank with
  `power_law_flags = n_unresolved;ladder_incomplete`; channel 2 reports n with
  `window_sensitive`.
- **Hall** (`hall`/`hall_tdep`): `carrier_n`, `carrier_type`, `mobility` and their own σ
  companions decline to `null` whenever a point's `derived_flags` carries `r_h_unresolved`
  (σ ≥ |R_H|, instrument sigma preferred, residual sigma otherwise, "no sigma at all" also
  counting as unresolved). The withheld values are kept, inspectable, under the point's
  `withheld` field — they are never re-published as measurements. R_H and its own σ are
  NEVER withheld. Once every point in a result declines, the `carrier_concentration`
  capability itself goes `applicable: false` — do not infer it ran because R_H is present.
- **Hall carrier uncertainty** — every published point carries, beside `carrier_n` and
  `carrier_type`:
  - `carrier_sign_confidence` = Φ(|R_H|/σ), the probability that the reported
    `carrier_type` has the right sign. It runs from 0.84 (σ just under |R_H|) to 1.0; a
    result whose published points mostly sit below 0.95 also carries a run-level warning.
  - `carrier_n_ci_low` / `carrier_n_ci_high` (1/m³) = 1/(e(|R_H| ± σ)), the exact ±1σ
    interval on n. It is asymmetric — the upper bound diverges as σ → |R_H|.
  - `carrier_n_sigma` and `carrier_n_sigma_instrument` (1/m³) are the *linearized*
    symmetric propagation from the residual σ and the instrument σ. They understate the
    upper excursion by 1/(1 − (σ/|R_H|)²); once that exceeds 10 % the point's
    `derived_flags` carries `carrier_n_sigma_linearized`. **Quote the interval, not
    `carrier_n ± carrier_n_sigma`, whenever that flag is set.**

  The confidence and the interval use the same σ the decline rule judges by, and all of
  these are `null` on a declined point. In `<stem>.points.csv` the columns are
  `carrier_sign_confidence`, `carrier_n_ci_low (1/m^3)`, `carrier_n_ci_high (1/m^3)`.

## Window-sensitivity ladders — spread ≠ error bar

Fits are re-run across fit-window rungs; `spread = max−min` across rungs is reported next
to the statistical σ and can dwarf it (channel 2 above: `power_law_n_spread` 0.59 vs
σ_n 0.11). The spread is window sensitivity, not an uncertainty — quote both.

- VSM Curie-Weiss: `cw_ladder` + `theta_spread_k` / `mu_eff_spread`. Rungs are fixed
  T_min = 25/50/100/150/200 K; a rung selecting the same points as the full fit or a lower
  rung is dropped, so data lying entirely above 200 K (e.g. 250–320 K) yields an empty
  ladder, `null` spreads and `ladder_incomplete` in `fit.quality_flags` — **not** a stable
  θ. Scan T_min yourself on such files.
  Inside a `vsm.cw_fit_*` window the ladder runs on the windowed points only; a narrow
  window can carry no spread (`null`).
- Resistivity: `power_law_ladder` + `power_law_n_spread` (bound-pinned rungs stay listed with `at_bound: true` but are excluded from the spread)
- TTO κ_ph: `kappa_ph_fit.ladder` + `n_spread`, plus `n_loglog`/`n_method_delta` (second method)
- Hall: per point, `r_h_ladder` (rungs at |B| ≤ f·B_max, f = 1.00/0.75/0.50/0.25, each
  carrying `f`, `R_H`, `sigma`, `sigma_kind`, `r2`, `n_points`, `unresolved`) + `r_h_spread`
  = max−min R_H over the RESOLVED rungs only (a rung judged by the same σ ≥ |R_H| rule as the
  point itself — not a looser one).
- Fewer than two resolved rungs ⇒ spread is `null` (never 0.0) + `ladder_incomplete` flag.

## Hall: exit codes and derived_flags

Hall has its own gate/decline vocabulary beyond the generic table above.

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
  | `r_h_unresolved` | yes | R_H exists but σ ≥ \|R_H\| — the decline rule above | more/better field points, or accept the withheld quantities are not resolvable on this data |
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

  `ladder_incomplete` and `ladder_thin` are mutually exclusive and say opposite things — "no
  answer" vs "a weakly-based answer" — never read one as the other.

  **hall_tdep odd part.** Every point publishes the antisymmetric part per |B| whether or not
  n is derived: `odd_fields_T`, `odd_slopes_ohm_per_T` (R_asym/B), `rho_xy_odd_ohm_m`
  (`<stem>.odd_part.csv`, Ω·m and Ω·cm columns), plus `odd_linearity` (`linear` / `nonlinear` / `untested` — one
  |B| cannot test it, and an `untested` point publishes n only because nothing in the file
  says otherwise), `odd_slope_rel_spread`, `pair_flags` and `pair_checks` (per pair:
  `directions`, `excitation_uA`, `runs_pos`/`runs_neg`, `time_separation_h`). Result flags
  `odd_part_nonlinear` and `pair_mixes_runs` say either happened anywhere.

## capabilities[]

Resistivity, hall, hall_tdep, acms and tto results carry `data.capabilities`: a list of
`{name, applicable, reason}`. `applicable: false` covers both "input missing" (e.g. hall
`mobility` without a longitudinal channel) and recognized-but-not-yet-implemented analyses
(e.g. tto `callaway_fit`). Never assume an analysis ran — read this list.

## Try it

`examples/` ships one runnable file per scenario (details in `examples/README.md`) — in
the REPOSITORY only, not in the wheel. After a plain `pip install`, fetch one first:
`curl -O https://raw.githubusercontent.com/Vova2B/cryosweep/main/examples/heat_capacity.dat`
(same form for every file named below).
`magnetization_vsm.dat` (CW θ = −10 K), `magnetization_mpms.dat` (bare-CSV MPMS — gated
until `--molar-mass 200 --mass-mg 10` — the values this synthetic file was built with,
NOT numbers to reuse on real data), `magnetization_vsm_multifield.dat` (real, exits 11
by design), `heat_capacity.dat` + `heat_capacity_multifield.dat`, `ac_susceptibility.dat`,
`resistivity_superconductor.dat` (Tc detector + decline demo), `resistivity_semiconductor.dat` (Arrhenius E_a = 60 meV; the gap column is named
`e_g_assuming_intrinsic_mev` because E_g = 2·E_a only if intrinsic), `thermal_transport.dat`,
and `hall_field_sweeps.dat` / `hall_temperature_dependence.dat` — run those two as
`cryosweep hall|hall-tdep <file> --hall-channel 1 --thickness 0.5 --long-channel 2` (`--thickness`
is in mm by default — `--thickness-unit` defaults to `mm` if omitted — and **0.5 is this
synthetic file's own thickness, NOT a number to reuse on real data**: a 0.07 mm real sample run
with 0.5 mm is a silent ×7.14 error in R_H and every quantity derived from it).
