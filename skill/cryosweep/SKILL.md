---
name: cryosweep
description: Drive the headless cryosweep CLI to analyze Quantum Design PPMS/MPMS .dat files across seven probes (vsm, heatcapacity, resistivity, hall, hall_tdep, acms, tto), fit physics models, export tidy CSVs and draw publication figures with every figure option (MR loop parts/display/layout/split/loop filter, field grids, temperature bins, fit/legend/annotation switches, size and style presets, layout/style files) — for unattended/agent use. Covers the JSON envelope, exit codes, gating remedies, figure declines and "no effect" warnings, and the fit-decline discipline an agent must respect when parsing output.
---

# cryosweep — agent guide

Installed (`pip install .`) the console script is `cryosweep`; from a source checkout run
`python -m cryosweep_cli` — identical CLI. Every command except `report` and plain `options`
prints ONE JSON object on stdout (sorted keys, strict RFC-8259, byte-stable); logs go to stderr;
the exit code encodes `status`. Probes: `vsm`, `heatcapacity`, `resistivity`, `hall`, `hall_tdep`,
`acms`, `tto` (`cryosweep probes` is authoritative). Read the [reference](#reference) pages only
when a task needs them.

## Quick start

| command | does |
|---|---|
| `cryosweep detect <file>` | `data: {probe, score}` |
| `cryosweep analyze <file>` | full result envelope (`fit` is an alias); `run pipeline.json` batches `detect`/`analyze` steps only |
| `cryosweep export <file> --out stem` | CSVs + `<stem>.meta.json` ([exports](reference/exports.md), `docs/export-contract.md`) |
| `cryosweep report <file>` | Markdown on stdout (NOT JSON); exit code still per status |
| `cryosweep plot <file> --plot-kind KIND --out stem` | analyze + draw one kind (default: the probe's default kind); `--all` draws every kind (`<stem>_<kind>.png`) |
| `cryosweep plots <file>` | the kinds of THIS file: `available`, `options` (names that act on the kind), `curves` (series keys) |
| `cryosweep options --json [--kind KIND]` | every figure option: flag, target, type, choices, default, kinds, tier, help, presets |
| `cryosweep hall <file> --hall-channel N --thickness T` | analyze as Hall (`hall-tdep` likewise) |
| `cryosweep probes` / `fits` / `observables` / `schema <name>` | registries and JSON Schemas ([envelope](reference/envelope.md)) |

## Envelope and exit codes (branch on BOTH)

Envelope keys: `{status, confidence, confidence_parts, data, diagnostics, warnings, gate, errors, provenance}`.

| status | exit | meaning | recovery |
|---|---|---|---|
| ok | 0 | usable result | — |
| gated | 10 | a required input is missing or invalid | each `gate[]` entry: `need`, `reason`, `remedy.flag` + `remedy.example`; re-run with the flag |
| low_confidence | 11 | result emitted; read `warnings` first | `warnings[]` says why (a fixed prior, a window-sensitive fit, ...) |
| error | 2 | bad/unreadable input or bad option (unknown flag, bad choice, a `--plot-kind` not registered for the probe) | fix the args; `errors[]` says what |

Exits 10/11 still print a full envelope. `schema <unknown>` exits 3. **The exit code of `plot` is
the ANALYSIS status: a declined or undrawable figure does not change it** — read `data.plot`.

**Remedy examples are SYNTAX, not values.** `remedy.example` (e.g. `--molar-mass 200.0`) shows how
to spell the flag; the NUMBER must come from the actual sample. If you cannot obtain the real
value, STOP AND ASK; never substitute a plausible one. Gates name `--molar-mass`, `--mass-mg`,
`--thickness`, geometry flags; `--config FILE` (a RunConfig, `cryosweep schema config`) reaches the
keys without flags. Results carry `data.capabilities` (`{name, applicable, reason}`): never assume
an analysis ran. Exported CSVs may open with `#` warning lines: read with `pandas.read_csv(p, comment="#")`.
Hall needs `--hall-channel`; on an unfamiliar file `cryosweep analyze <file>` reports the detected
Hall bridge as `data.excluded_hall_channel` ([hall](reference/hall.md)).

## Find the kind and its options

1. `cryosweep plots <file>`: pick a kind with `available: true`. Its `options` list says which
   options act on it; `curves` gives the keys a layout file's `curves` takes.
2. `cryosweep options --json --kind KIND`: those options with choices, defaults and help.
3. Run `plot`, then read `data.plot`, `warnings[]` and `data.deprecations` (see
   [Reading what was drawn](#reading-what-was-drawn)).

Kind names by probe (from `cryosweep plots`): vsm `vsm_moment_t` (M(T)), `vsm_chi_t`,
`vsm_chi_t_product`, `inverse_chi` (1/χ + Curie-Weiss), `vsm_mh` (M(H) loops); heatcapacity
`cp_over_t` (Cp/T vs T²), `cp_vs_t`, `hc_full_cp_t`, `hc_c_over_t_linear`, `hc_entropy_vs_t`, the
`hc_*_vs_field` and `hc_*_multifield` kinds; resistivity `resistivity_rho_t`, `resistivity_rho_t2`,
`resistivity_arrhenius`, `resistivity_mr` (ρ(B) loops), `resistivity_mr_pct` (MR % loops),
`resistivity_mr_pct_t` (MR vs T), `resistivity_kohler`; hall `hall_rxy_vs_B`, `hall_asym_vs_B`,
`hall_raw_vs_asym`, `hall_two_panel`, `hall_rh_t`, `hall_n_t`, `hall_mobility_t`, `hall_r2_t`,
`hall_rh_n_twin`, `hall_ahe_*`; hall_tdep `hall_tdep_*`; acms `acms_*`; tto `tto_*`.

## Task → recipe

Every row runs from the repository root and is executed by CI (gate G3,
`tests/core/test_skill_recipes.py`). `expect` = exit code, then what to check: `plot` (`data.plot`
is a path), `plots` (`--all`: `data.plots` non-empty), `declined` (`data.plot` null, a warning
says `declined`), `no-effect` / `deprecated` / `unknown-key` / `no-series` / `coarse-bins` (that
warning present),
`json`. `examples/hall_field_sweeps.dat` analyzes as resistivity with three field loops (10, 100,
300 K) and exits 11 (a fixed-prior confidence), whatever the figure; its MR is flat by design.

<!-- BEGIN recipes -->
| task | command | expect |
|---|---|---|
| list a file's kinds, options, curve keys | `cryosweep plots examples/hall_field_sweeps.dat` | `0 json` |
| options for one kind | `cryosweep options --json --kind resistivity_mr_pct` | `0 json` |
| MR loops, default (even part, mirrored) | `cryosweep plot examples/hall_field_sweeps.dat --plot-kind resistivity_mr_pct --out fig/mr` | `11 plot` |
| MR: even + raw, raw as thin lines at genuine pairs | `cryosweep plot examples/hall_field_sweeps.dat --plot-kind resistivity_mr_pct --mr-parts even+raw --mr-display paired --out fig/mr_paired` | `11 plot` |
| MR: even + raw, raw as hollow markers | `cryosweep plot examples/hall_field_sweeps.dat --plot-kind resistivity_mr_pct --mr-parts even+raw --mr-display measured --out fig/mr_both` | `11 plot` |
| MR: raw loop as measured | `cryosweep plot examples/hall_field_sweeps.dat --plot-kind resistivity_mr_pct --mr-parts raw --out fig/mr_raw` | `11 plot` |
| MR: odd part (Hall pickup) | `cryosweep plot examples/hall_field_sweeps.dat --plot-kind resistivity_mr_pct --mr-parts odd --out fig/mr_odd` | `11 plot` |
| MR: even part on B ≥ 0 only | `cryosweep plot examples/hall_field_sweeps.dat --plot-kind resistivity_mr_pct --mr-display half --out fig/mr_half` | `11 plot` |
| MR: even over odd, stacked | `cryosweep plot examples/hall_field_sweeps.dat --plot-kind resistivity_mr_pct --mr-layout stacked --out fig/mr_stacked` | `11 plot` |
| MR: two panels split at T | `cryosweep plot examples/hall_field_sweeps.dat --plot-kind resistivity_mr_pct --mr-split-t 50 --out fig/mr_split` | `11 plot` |
| MR: only loops held at 0..150 K | `cryosweep plot examples/hall_field_sweeps.dat --plot-kind resistivity_mr_pct --mr-loops-t 0:150 --out fig/mr_lowT` | `11 plot` |
| MR: leave out loop #2 | `cryosweep plot examples/hall_field_sweeps.dat --plot-kind resistivity_mr_pct --mr-exclude-loops 2 --out fig/mr_excl` | `11 plot` |
| MR: symmetric field grid (fewer points) | `cryosweep plot examples/hall_field_sweeps.dat --plot-kind resistivity_mr_pct --field-grid 2:0.25,9:0.5 --out fig/mr_grid` | `11 plot` |
| ρ(B) loops as lines, no markers | `cryosweep plot examples/hall_field_sweeps.dat --plot-kind resistivity_mr --lines-only --out fig/rho_b` | `11 plot` |
| MR(T) at the common field | `cryosweep plot examples/hall_field_sweeps.dat --plot-kind resistivity_mr_pct_t --mr-field 5 --out fig/mrt` | `11 plot` |
| MR(T) at fixed fields 1 T and 5 T | `cryosweep plot examples/hall_field_sweeps.dat --plot-kind resistivity_mr_pct_t --mr-fields 1,5 --out fig/mrt_fields` | `11 plot` |
| Kohler plot, loops ≤ 150 K | `cryosweep plot examples/hall_field_sweeps.dat --plot-kind resistivity_kohler --mr-loops-t 0:150 --out fig/kohler` | `11 plot` |
| an MR cell with no figure is declined | `cryosweep plot examples/hall_field_sweeps.dat --plot-kind resistivity_kohler --mr-parts raw --out fig/kohler_raw` | `11 declined` |
| old spelling still works, reported | `cryosweep plot examples/hall_field_sweeps.dat --plot-kind resistivity_mr_pct --mr-parts both --out fig/mr_old` | `11 plot deprecated` |
| an option the kind ignores is reported | `cryosweep plot examples/magnetization_vsm.dat --plot-kind vsm_moment_t --mr-loops-t 0:100 --out fig/mt_noeff` | `0 plot no-effect` |
| M(T), adaptive bins, axes from 0 | `cryosweep plot examples/magnetization_vsm.dat --plot-kind vsm_moment_t --bin-segments 2:20:0.5,20:300:5 --axes-from-zero xy --out fig/mt` | `0 plot` |
| M(T), fine bins around 10 K | `cryosweep plot examples/magnetization_vsm.dat --plot-kind vsm_moment_t --bin-fine 10:5:0.2 --out fig/mt_fine` | `0 plot` |
| bins too coarse (under 40): 2 K bins kept, warned | `cryosweep plot examples/magnetization_vsm.dat --plot-kind vsm_moment_t --bin-segments 2:300:10 --out fig/mt_coarse` | `0 plot coarse-bins` |
| every 3rd marker | `cryosweep plot examples/magnetization_vsm.dat --plot-kind vsm_moment_t --thin 3 --out fig/mt_thin` | `0 plot` |
| 1/χ without fit curves and value block | `cryosweep plot examples/magnetization_vsm.dat --plot-kind inverse_chi --no-fit-lines --no-annotation --out fig/ichi` | `0 plot` |
| CW window from 50 K, black fits, title | `cryosweep plot examples/magnetization_vsm.dat --plot-kind inverse_chi --cw-tmin 50 --fit-color black --title "CW above 50 K" --out fig/ichi_50` | `0 plot` |
| M(H) loops, stacked panels in one column | `cryosweep plot examples/magnetization_vsm_multifield.dat --plot-kind vsm_mh --figure-preset paper-1col --out fig/mh` | `11 plot` |
| Cp/T with the selected low-T fit | `cryosweep plot examples/heat_capacity.dat --plot-kind cp_over_t --out fig/cpt` | `0 plot` |
| Cp/T with every low-T fit | `cryosweep plot examples/heat_capacity.dat --plot-kind cp_over_t --cp-fits all --out fig/cpt_all` | `0 plot` |
| Cp/T data only: no fit, no block, no legend | `cryosweep plot examples/heat_capacity.dat --plot-kind cp_over_t --cp-fits none --no-annotation --no-legend --out fig/cpt_bare` | `0 plot` |
| one-column journal figure | `cryosweep plot examples/heat_capacity.dat --plot-kind cp_vs_t --figure-preset paper-1col --out fig/cp_1col` | `0 plot` |
| slide figure as PNG + PDF + SVG | `cryosweep plot examples/heat_capacity.dat --plot-kind cp_vs_t --figure-preset slide --format png,pdf,svg --dpi 150 --out fig/cp_slide` | `0 plot` |
| the named "project" look, two columns | `cryosweep plot examples/heat_capacity.dat --plot-kind cp_vs_t --style-preset project --figure-preset paper-2col --out fig/cp_project` | `0 plot` |
| ρ(T) with a channel name, no value block | `cryosweep plot examples/resistivity_superconductor.dat --plot-kind resistivity_rho_t --channel-label 1=film --no-annotation --out fig/rho_t` | `0 plot` |
| Arrhenius without the value block | `cryosweep plot examples/resistivity_semiconductor.dat --plot-kind resistivity_arrhenius --no-annotation --out fig/arrhenius` | `0 plot` |
| κ(T) with y from 0, tight crop | `cryosweep plot examples/thermal_transport.dat --plot-kind tto_kappa_t --axes-from-zero y --tight --out fig/kappa` | `0 plot` |
| every kind of a file | `cryosweep plot examples/resistivity_superconductor.dat --all --out fig/all/rho` | `0 plots` |
| a kind this file cannot draw | `cryosweep plot examples/resistivity_superconductor.dat --plot-kind resistivity_mr_pct --out fig/none` | `0 no-series` |
| Hall R_xy(B) on a field grid | `cryosweep plot examples/hall_field_sweeps.dat --probe hall --hall-channel 1 --thickness 0.5 --plot-kind hall_rxy_vs_B --field-grid 2:0.25,9:0.5 --out fig/hall` | `0 plot` |
| layout file: Cp/T without fits, x range | `cryosweep plot examples/heat_capacity.dat --plot-kind cp_over_t --layout-file skill/cryosweep/recipes/cp_over_t_no_fits.layout.json --out fig/cpt_layout` | `0 plot` |
| layout file: two chosen MR loops | `cryosweep plot examples/hall_field_sweeps.dat --plot-kind resistivity_mr_pct --layout-file skill/cryosweep/recipes/mr_two_loops.layout.json --out fig/mr_layout` | `11 plot` |
| layout file: 1/χ, no fit curves, y from 0 | `cryosweep plot examples/magnetization_vsm.dat --plot-kind inverse_chi --layout-file skill/cryosweep/recipes/inverse_chi_no_fits.layout.json --out fig/ichi_layout` | `0 plot` |
| style file: 11 pt, field in T, 5 K bins | `cryosweep plot examples/magnetization_vsm.dat --plot-kind vsm_moment_t --style-file skill/cryosweep/recipes/large_font_tesla.style.json --out fig/mt_style` | `0 plot` |
| a typo in a layout key is reported | `cryosweep plot examples/heat_capacity.dat --plot-kind cp_over_t --layout-file skill/cryosweep/recipes/typo.layout.json --out fig/typo` | `0 plot unknown-key` |
<!-- END recipes -->

`--out` may name a directory that does not exist yet; a rerun overwrites with a warning.
Compare mode (several files in one figure) is GUI-only; the CLI draws one file per call.

## Decision tree

1. **Kind**: `cryosweep plots <file>` → an `available` kind. Wrong probe? `--probe hall` (with
   `--hall-channel`, `--thickness`) re-analyzes a resistivity-format file as Hall.
2. **MR knobs** (resistivity MR kinds only; full validity table in [figures](reference/figures.md)):
   - WHAT `--mr-parts`: `even` (default) · `raw` · `odd` · `even+raw`; `--raw-style` styles the raw
     loop of `even+raw` (auto: markers with `measured`, lines with `paired`).
   - HOW `--mr-display` (`resistivity_mr_pct`): `auto` (= `mirrored` for even) · `mirrored` · `measured` ·
     `paired` · `half` · `both_pairs` (diagnostic). Rule: mirroring/`half`/`both_pairs` exist for
     the even part only; `raw`/`odd` draw `measured`; `paired` draws `even+raw` (lines).
   - LAYOUT `--mr-layout stacked` (even over odd; `paired` only) and/or `--mr-split-t T`
     (two panels ≤ T | > T; `resistivity_mr`, `_mr_pct`, `_kohler`).
   - WHICH LOOPS `--mr-loops-t LO:HI`, `--mr-exclude-loops I,J` (0-based per bridge), applied
     before the split. MR(T): `--mr-field B` (analysis, common field) or `--mr-fields B1,B2`
     (one series per field, even only). Kohler: even only.
3. **Point reduction**: T dependences → bins (`--bin-segments`, `--bin-fine`; default 2 K, not
   under 40 bins; to coarsen use `--bin-segments LO:HI:W` with (HI-LO)/W ≥ 40); field loops → `--field-grid BMAX:STEP,...` (never finer than measured);
   any kind → `--thin N` (markers only); MR loops/Kohler → `--lines-only`.
4. **What is drawn on top**: `--no-fit-lines` (fit curves), `--cp-fits best|all|none` (Cp/T),
   `--no-annotation` (value block), `--no-legend`, `--title TEXT`, `--fit-color C`,
   `--channel-label N=TEXT`, `--axes-from-zero x|y|xy`. Finer control: a layout file.
5. **Size and style**: `--figure-preset paper-1col|paper-2col|report|slide` (else `custom` =
   90 x 70 mm canvas), `--style-preset project` (else `default`), `--format`, `--dpi`, `--tight`,
   `--style-file` for any GlobalStyle key.

## Reading what was drawn

- `data.plot` = the written path (first format); `data.plots` = every file written. `null` means
  nothing was drawn; a warning says why:
  - `plot kind 'K' unavailable: MR figure declined: <cell>: <reason>` — an MR knob combination
    without a figure (e.g. `resistivity_kohler with mr_parts raw: the Kohler plot is the even part
    only ...`). Pick a valid cell; do not retry the same one.
  - `plot kind 'K' unavailable: no series selected for kind K` — this file has nothing for the kind
    (or a layout `curves` list matched nothing; `curves: []` selects nothing at all).
  - under `--all`: `plot kind 'K' not drawn: <reason>` per skipped kind.
- `no effect: --flag VALUE changed no figure (not applicable to K...)` or `(nothing to act on in K)`
  — the option was accepted but changed nothing (wrong kind, grid not coarser than the data, no
  raw loop to style). One line per flag; none when it acted on any drawn kind.
- `deprecated: --mr-parts both (since 0.8.0, removed in 0.10.0); use mr_parts even+raw, raw_style
  markers` plus a machine-readable `data.deprecations[]` entry `{option, flag, value,
  replacement, replacement_text, since, removed_in, tier, where: flag|--layout-file}`. The figure is
  drawn with the replacement; switch to it.
- `--layout-file: unknown key(s) ignored: ...` / `--style-file: unknown key(s) ignored: ...` — a
  typo was ignored; the figure lacks that feature.
- `--bin-segments 2:300:10 too coarse (30 bins < 40): kept the default 2 K bins; ...` — the
  figure keeps the default bins; choose segments with (HI-LO)/W ≥ 40.
- Also reported: `split at 500 K: no loops at T > 500 K — drew one panel`, `MR display: loop
  filter: ... left out #2 (300 K)`, `field grid: the step ... is finer than the measured field
  step ...; raised to ...`, `figure size: K: panel narrowed to ...`, `legend: N series do not fit
  beside the plot; no legend drawn ...`.
- The figure itself states what was done in a caption below it (MR mode and ρ(0) baseline, loop
  filter, `points averaged in 2 K bins`); the full wording is in the PNG `Description` / PDF
  Subject / SVG description.
- Unknown flag or bad choice: exit 2, `errors: ["unrecognized arguments: --split-t 50 (did you
  mean --mr-split-t?)"]` or `argument --mr-parts: invalid choice: ...`; unknown option-file keys get
  the same `(did you mean ...?)` hint. Check `cryosweep options --json` for the real name.

## Defaults (a figure with no options)

Per-flag defaults are in the generated table below (`cryosweep options --json` for the rest).
The look without options: canvas 90 x 70 mm at 9 pt, 300 dpi PNG, legend on (`best`), fit curves
and value blocks on; temperature dependences as open 5 pt circles averaged in 2 K bins (only on a
series spanning ≥ 40 bins, never across a NaN break or on error-bar series); dense field loops as a
thin line; sparse sweeps (< 120 points) as open 4 pt circles with a thin line; MR loops as the even
part mirrored to −B; Cp/T with the analysis's selected low-T fit; every measured point kept on the
axes (`robust_view` off); field in Oe. All reduction is display-only: JSON/CSV keep every row.
Details: [figures](reference/figures.md).

## Layout and style files

`--layout-file` = `{"plots": [{"kind": "...", "spec": {...}}]}`, per-plot PlotSpec keys (target
`spec` in `options --json`): every flag-reachable spec key plus layout-only ones — `xmin/xmax/
ymin/ymax` (plotted units), `xscale/yscale`, `curves` (keys from `plots <file>`), `fit_lines`
(`[]` = none), `error_band`, `fit_window_shade`, `tc_marker`, `lowt_inset`, `fit_inset` (opt-in
ρ vs T² inset on `resistivity_rho_t2`), `reference_lines`, `width_mm/height_mm`.
`--style-file` = a flat GlobalStyle (targets `style`, `style.tdep`, `role`):
`font_pt`, `field_unit: "Oe"|"T"`, `legend_loc`, `palette`, role blocks `tdep`/`loop`/`sparse`
(`bin_k`, `marker_size`, `line`, ...), `style_roles: false`. Unknown keys are ignored with a
warning — check `warnings[]` before claiming a feature. Examples: `skill/cryosweep/recipes/`.

## Advanced

Tier `advanced` in `options --json`. Analysis switches that change the result and therefore every
figure — use only with a reason, and say that you set them: `--cw-tmin/--cw-tmax`,
`--cw-mod-tmin/--cw-mod-tmax`, `--cw-ladder-tmax`, `--cw-curve-max` (Curie-Weiss),
`--rho-fit-tmin/--rho-fit-tmax` (power law), `--mr-field`, `--mr-rho0`, `--mr-rho0-down`,
`--no-mr-symmetrization` (MR), `--max-gap-s`, the Hall `--hall-fit-bmax`,
`--hall-fit-through-origin`, `--combine-repeat-loops`, `--skip-rows`, `--temp-interval` and the
`--ahe-*` family. Their physics: [analysis options](reference/analysis-options.md),
[hall](reference/hall.md), [hall-ahe](reference/hall-ahe.md). Display-only advanced keys
(`connect_lines`, `robust_view`, `legend_loc`, role blocks, `size_mode`, `panel_w_mm`, ...) live in
layout/style files. Heat-capacity windows, Schottky/transition switches and outlier exclusion are
`--config` only.

<!-- BEGIN options -->
<!-- generated from cryosweep_core/plotting/options.py by `python tools/gen_skill_options.py`; do not edit (gate G2) -->

Figure and analysis flags (`cryosweep options --json` is the full list, with choices, help and the layout/style-file-only keys):

| flag | values | key | default | kinds | tier |
|---|---|---|---|---|---|
| `--annotation` / `--no-annotation` | `switch` | `spec.annotation` | `true` | cp_over_t, hc_c_over_t_linear, hc_entropy_vs_t, inverse_chi, resistivity_arrhenius, resistivity_rho_t | general |
| `--axes-from-zero` | `y` `x` `xy` | `spec.axes_from_zero` | `None = off` | all | general |
| `--cp-fits` | `best` `all` `none` | `spec.cp_fits` | `"best"` | cp_over_t | general |
| `--field-grid` | `BMAX:STEP,...` | `spec.field_grid` | `None = style.field_grid (itself None = every reading)` | hall_ahe_loop, hall_asym_vs_B, hall_raw_vs_asym, hall_rxy_vs_B, hall_tdep_asym_vs_B, hall_two_panel, resistivity_kohler, resistivity_mr, resistivity_mr_pct, vsm_mh | general |
| `--fit-lines` / `--no-fit-lines` | `switch` | `spec.fit_line` | `true` | all | general |
| `--legend` / `--no-legend` | `switch` | `spec.legend_on` | `None = style.legend_on` | all | general |
| `--lines-only` / `--no-lines-only` | `switch` | `spec.loop_lines_only` | `false` | resistivity_mr, resistivity_mr_pct, resistivity_kohler | advanced |
| `--mr-display` | `auto` `mirrored` `measured` `paired` `half` `both_pairs` | `spec.mr_display` | `None = auto: mirrored where a loop was separated (mr_parts even, no curves), else measured; stacked layout: paired` | resistivity_mr_pct | general |
| `--mr-exclude-loops` | `I,J,...` | `spec.mr_exclude_loops` | `None = every loop` | resistivity_mr, resistivity_mr_pct, resistivity_mr_pct_t, resistivity_kohler | advanced |
| `--mr-fields` | `B1,B2,...` | `spec.mr_fields_T` | `None = MR at the common field` | resistivity_mr_pct_t | general |
| `--mr-layout` | `single` `stacked` | `spec.mr_layout` | `"single"` | resistivity_mr_pct | general |
| `--mr-loops-t` | `LO:HI` | `spec.mr_loops_T` | `None = every loop` | resistivity_mr, resistivity_mr_pct, resistivity_mr_pct_t, resistivity_kohler | advanced |
| `--mr-parts` | `even` `raw` `odd` `even+raw` | `spec.mr_parts` | `"even"` | resistivity_mr_pct, resistivity_mr_pct_t, resistivity_kohler | general |
| `--mr-raw-fallback` / `--no-mr-raw-fallback` | `switch` | `spec.mr_raw_fallback` | `false` | resistivity_mr_pct, resistivity_mr_pct_t | advanced |
| `--mr-split-t` | `T` | `spec.split_t_K` | `None = one panel` | resistivity_mr, resistivity_mr_pct, resistivity_kohler | general |
| `--raw-style` | `auto` `lines` `markers` | `spec.raw_style` | `None = auto: the style of the display (measured: hollow markers, paired: thin lines)` | resistivity_mr_pct, resistivity_mr_pct_t | general |
| `--thin` | `N` | `spec.thin` | `None = every marker` | all | general |
| `--title` | `TEXT` | `spec.title` | `null` | all | general |
| `--ahe-bmin` | `TESLA` | `config.hall.ahe_b_min_T` | `1.0` | hall kinds | advanced |
| `--ahe-branch` / `--no-ahe-branch` | `switch` | `config.hall.ahe_branch` | `false` | hall kinds | advanced |
| `--ahe-hc` | `T:HC,...` | `config.hall.ahe_coercive_field_T` | `{}` | hall kinds | advanced |
| `--ahe-hc-margin` | `TESLA` | `config.hall.ahe_hc_margin_T` | `0.5` | hall kinds | advanced |
| `--ahe-keep-first` | `switch` | `config.hall.ahe_drop_first` | `true` | hall kinds | advanced |
| `--allow-mixed-pairs` | `switch` | `config.hall.tdep_allow_mixed_pairs` | `false` | hall_tdep kinds | advanced |
| `--combine-repeat-loops` / `--no-combine-repeat-loops` | `switch` | `config.hall.combine_repeat_loops` | `false` | hall kinds | advanced |
| `--cw-curve-max` | float | `config.vsm.cw_curve_max_k` | `None = highest data temperature` | vsm kinds | advanced |
| `--cw-ladder-tmax` | `K,K,...` | `config.vsm.cw_ladder_tmax_k` | `None = the T >= 25..200 K ladder` | vsm kinds | advanced |
| `--cw-mod-tmax` | float | `config.vsm.cw_mod_fit_max_k` | `None = automatic` | vsm kinds | advanced |
| `--cw-mod-tmin` | float | `config.vsm.cw_mod_fit_min_k` | `None = automatic` | vsm kinds | advanced |
| `--cw-tmax` | float | `config.vsm.cw_fit_max_k` | `None = automatic` | vsm kinds | general |
| `--cw-tmin` | float | `config.vsm.cw_fit_min_k` | `None = automatic` | vsm kinds | general |
| `--hall-fit-bmax` | `TESLA` | `config.hall.fit_bmax_T` | `None = each loop's own B_max` | hall kinds | advanced |
| `--hall-fit-through-origin` / `--no-hall-fit-through-origin` | `switch` | `config.hall.fit_through_origin` | `false` | hall kinds | advanced |
| `--max-gap-s` | `SECONDS` | `config.stability.max_gap_s` | `1800.0` | all | advanced |
| `--mr-field` | `TESLA` | `config.resistivity.mr_field_T` | `None = the smallest \|B\|max among the loops` | resistivity kinds | general |
| `--mr-rho0` | `remanent_pair` `main_post_mean` | `config.resistivity.mr_rho0_baseline` | `"remanent_pair"` | resistivity kinds | general |
| `--mr-rho0-down` | `interpolate` `nearest` | `config.resistivity.mr_rho0_down` | `"interpolate"` | resistivity kinds | advanced |
| `--no-ahe-drift` | `switch` | `config.hall.ahe_drift` | `true` | hall kinds | advanced |
| `--no-mr-symmetrization` | `switch` | `config.resistivity.mr_symmetrization` | `true` | resistivity kinds | advanced |
| `--rho-fit-tmax` | `K` | `config.resistivity.power_law_fit_max_k` | `None = 30 K` | resistivity kinds | general |
| `--rho-fit-tmin` | `K` | `config.resistivity.power_law_fit_min_k` | `None = automatic window` | resistivity kinds | general |
| `--skip-rows` | `auto\|N` | `config.hall.skip_rows` | `"auto"` | hall kinds, hall_tdep kinds | advanced |
| `--temp-interval` | float | `config.hall.temp_interval` | `1.0` | hall_tdep kinds | advanced |
| `--unit-system` | `CGS` `SI` | `config.unit_system` | `"CGS"` | all | general |
| `--tight` / `--no-tight` | `switch` | `save.tight` | `false` | all | advanced |
| `--channel-label` | `N=TEXT` | `style.channel_labels` | `{}` | hall kinds, resistivity kinds | general |
| `--dpi` | int | `style.dpi` | `300` | all | general |
| `--figure-preset` | `paper-1col` `paper-2col` `report` `slide` `custom` | `style.size_preset` | `"custom"` | all | general |
| `--fit-color` | `COLOUR` | `style.fit_color` | `None = auto: a fit keeps its series colour, red where its markers hide it` | all | general |
| `--style-preset` | `default` `project` | `style.style_preset` | `"default"` | all | general |
| `--bin-fine` | `T_C:HALFWIDTH:WIDTH` | `style.tdep.bin_fine` | `None = off` | all | advanced |
| `--bin-segments` | `T_LO:T_HI:WIDTH,...` | `style.tdep.bin_segments` | `None = bin_k` | all | advanced |

86 more keys are layout-file (`spec.*`) or style-file (`style.*`) only.
Presets set these keys: `paper-1col` 5; `paper-2col` 5; `report` 5; `slide` 5; `project` 22 (`cryosweep options --json` -> presets).

Deprecated spellings (still accepted, with a `deprecated: ...` warning and a `data.deprecations` entry):

| deprecated | use instead | since | removed in |
|---|---|---|---|
| `--mr-display lines_even` | mr_parts even+raw, raw_style lines, mr_display paired | 0.8.0 | 0.10.0 |
| `--mr-display stacked` | mr_layout stacked, mr_display paired | 0.8.0 | 0.10.0 |
| `--mr-parts both` | mr_parts even+raw, raw_style markers | 0.8.0 | 0.10.0 |
<!-- END options -->

## Reference

| page | read it when |
|---|---|
| [envelope](reference/envelope.md) | full command table, remedy shape, fixed-prior confidence, fit objects, `capabilities[]` |
| [exports](reference/exports.md) | reading CSVs (`#` comment block, VSM M(H)-only export) |
| [analysis options](reference/analysis-options.md) | geometry, MR analysis, power-law, Curie-Weiss and heat-capacity windows, `--config` |
| [declines](reference/declines.md) | a value is `null`/blank: decline flags per probe, Hall carrier uncertainty |
| [ladders](reference/ladders.md) | quoting a spread beside σ (window-sensitivity ladders) |
| [figures](reference/figures.md) | MR validity table, binning/grid rules, default look, figure size, captions, layout keys, GUI |
| [hall](reference/hall.md) | Hall channel choice, loop instances, Hall exit codes and `derived_flags` |
| [hall-ahe](reference/hall-ahe.md) | branch-resolved anomalous Hall (`--ahe-branch`) |
| [examples](reference/examples.md) | what each shipped example demonstrates (and which numbers NOT to reuse) |
