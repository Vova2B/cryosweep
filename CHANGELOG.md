# Changelog

## 0.8.0 — unreleased

### Changed (breaking) — export contract 1 (0.8.0)

Every `cryosweep export` / GUI "Export CSV" now follows one declared contract for all seven
probes, described in [docs/export-contract.md](docs/export-contract.md). The JSON envelope is
unchanged (including `provenance.app_version`); only the files change.

- **Units in the headers** (`name (unit)`) for ACMS, TTO, resistivity curves and the
  heat-capacity field tables, renamed as in the table below. Pre-0.8 names: pass
  **`--legacy-names`** (CLI) or `export_result(..., legacy_names=True)`. It restores the old
  files' leading lines exactly as 0.7 wrote them: the old headers, the old `direction`
  encoding, the `#` warning block only on Hall/Hall-tdep `points.csv`, and the empty header
  line of a gated VSM run. The new files are still written. The one difference is that
  meta.json has no `source` key. This is checked against a 0.7 export of every example. The
  option is kept for the 0.8.x releases only.
- **`direction` cells use one vocabulary**: `up` / `down` / `both`, blank when nothing was
  recorded. Each label comes from what the JSON records. Resistivity ρ(T) curves wrote `1` /
  `-1` (`0` = no slope, now blank). Resistivity ρ(H) curves and `.mr_percent.csv` always wrote
  `0` (a display group). The label is now taken from the group's constituent ramps (JSON
  `directions`): `both` for a ±B loop, `up` or `down` for a one-way sweep, blank if unknown.
  ACMS/TTO `mixed`, a group the ramp split did not divide, is not a measured direction and
  is now blank (unreachable today). The JSON keeps its values.
- **`<stem>.meta.json` has the same core keys for every probe**: `export_contract` (= 1),
  `cryosweep_version`, `probe`, `status`, `confidence`, `warnings`, `source_name`,
  `sha256`, `instrument_app_version`, `config`, `files`, `columns`. `columns` maps every
  column of every written table to `{unit, json_key, old_name}`. **`source` is removed**
  (it held the input path as given, which can contain a home folder). Use `source_name`
  (basename) and `sha256` instead. **`app_version` is renamed `instrument_app_version`**
  (it is the instrument software's version from the .dat header, not cryosweep's).
  Probe-specific keys keep their names. ACMS and TTO get a `meta.json` and a
  `capabilities.csv` for the first time, and heat capacity gets a `capabilities.csv`.
- **The `#` warning block is on every value-bearing CSV of a run with warnings**. Before,
  only Hall `points.csv` had it. `capabilities.csv` never gets it. Read with
  `pandas.read_csv(path, comment="#")`, or strip `#` lines before `csv.DictReader`.
- **A table with no rows still has its header.** A gated VSM run used to write one blank
  line to `points.csv`.
- **New files**: `<stem>.curves.csv` (Hall) holds the per-temperature sweeps the JSON holds:
  `curve_type` `R_xy_raw` (signed B), `R_xy_antisym` (on the |B| grid) and `R_xx_raw` (when
  a longitudinal channel is given), columns `temperature (K)`, `curve_type`, `field (T)`,
  `R (Ohm)`. There is no σ column and no up/down split, because the JSON holds neither.
  `<stem>.hall_ahe_down.csv` (`--ahe-branch`): the down-branch antisymmetrised ρ_down
  curve with `virgin_derived`. It is absent when AHE is off. VSM writes
  `<stem>.t_blocks.csv`, every M(T) block × monotone ramp (`block_index`, `direction`,
  `held_field (Oe)`, `temperature (K)`, moment, χ, 1/χ), and `<stem>.loops.csv`, every
  M(H) loop. `t_blocks.csv` has no "fitted" column because the JSON does not record which
  block the Curie–Weiss fit used.
- Unchanged by design: `fit_params.csv` keeps 4 columns when there is no window ladder;
  Hall, Hall-tdep, VSM points and resistivity `.derived.csv` keep their names; column
  order is unchanged in every existing file (renames are in place).
- **Schema**: new names `analyze:acms`, `analyze:tto`, `analyze:heatcapacity`.
  `analyze:hc` still resolves, but it is deprecated with a warning on stderr and will be
  removed after 0.8.x. Every `needs[]` entry in `cryosweep probes` carries `units` (`""` =
  unitless). In the `fit` schema, `chi2_red` is documented as always null (not computed),
  and `covariance` as filled by the Curie–Weiss fits only (an empty list elsewhere; null when the
  modified Curie–Weiss fit is declined, the original kept under `withheld.covariance`).
- **Schema / analyzers (additive — no key removed or renamed)**: `capabilities` on
  VSM results (`molar_normalization`, `curie_weiss_fit`, `modified_curie_weiss_fit`,
  `mh_loops`, `mt_blocks`; a gated VSM run lists `molar_normalization: false` with its
  remedy) and heat-capacity results (`lowt_fit`, `debye_theta_D`, `full_fit`, `entropy`,
  `multi_field`), so their `capabilities.csv` now has rows. `sample_inputs` is declared in
  `analyze:vsm` (and now also set on M(H)-only runs). VSM `needs` `molar_mass` /
  `sample_mass` are `required: true` (they gate). `cryosweep probes` lists `observables`
  per probe; `observables[]` entries carry `units`, `probes`, `description`.
- **Heat capacity θ_D undefined is declined by name**: when β ≤ 0 (or the model is not a
  lattice model) θ_D was blank with no reason. It is now in `declined`, with
  `declined_reasons.theta_D` and the quality flag `theta_D_undefined` (ladder rungs and the
  `hc_ladder.csv` `declined` column name it too).
- **GUI result table**: a failed fit's R² (non-finite) reads "fit failed (R² not finite)"
  instead of "1 − R² = inf"; heat-capacity keys get human labels (units only where the
  core states them).

| probe | file | old name (≤ 0.7, `--legacy-names`) | new name (0.8.0) |
|---|---|---|---|
| resistivity | `<stem>.curves.csv` | `bridge` | `channel` |
| resistivity | `<stem>.curves.csv` | `held_field_oe` | `held_field (Oe)` |
| resistivity | `<stem>.curves.csv` | `held_temp_k` | `held_temperature (K)` |
| resistivity | `<stem>.curves.csv` | `rho_ohm_cm` | `rho (Ohm*cm)` |
| resistivity | `<stem>.mr_percent.csv` | `held_temp_k` | `held_temperature (K)` |
| resistivity | `<stem>.mr_percent.csv` | `max_abs_field_oe` | `max_abs_field (Oe)` |
| heatcapacity | `<stem>.field_dependence.csv` | `field_oe` | `field (Oe)` |
| heatcapacity | `<stem>.schottky.csv` | `field_oe` | `field (Oe)` |
| heatcapacity | `<stem>.transitions.csv` | `field_oe` | `field (Oe)` |
| acms | `<stem>.chi.csv` | `frequency_hz` | `frequency (Hz)` |
| acms | `<stem>.chi.csv` | `amplitude_oe` | `amplitude (Oe)` |
| acms | `<stem>.chi.csv` | `field_oe` | `field (Oe)` |
| acms | `<stem>.chi.csv` | `T` | `temperature (K)` |
| acms | `<stem>.chi.csv` | `chi_prime` | `chi_prime (emu/Oe)` |
| acms | `<stem>.chi.csv` | `chi_dprime` | `chi_dprime (emu/Oe)` |
| acms | `<stem>.chi.csv` | `chi_prime_molar` | `chi_prime_molar (emu/(mol*Oe))` |
| acms | `<stem>.chi.csv` | `chi_dprime_molar` | `chi_dprime_molar (emu/(mol*Oe))` |
| acms | `<stem>.chi.csv` | `m_dc` | `m_dc (emu)` |
| acms | `<stem>.features.csv` | `frequency_hz` | `frequency (Hz)` |
| acms | `<stem>.features.csv` | `amplitude_oe` | `amplitude (Oe)` |
| acms | `<stem>.features.csv` | `field_oe` | `field (Oe)` |
| acms | `<stem>.features.csv` | `tc_onset_k` | `tc_onset (K)` |
| acms | `<stem>.features.csv` | `tc_mid_k` | `tc_mid (K)` |
| acms | `<stem>.features.csv` | `drop_emu_per_oe` | `drop (emu/Oe)` |
| acms | `<stem>.features.csv` | `chi_dprime_peak_t_k` | `chi_dprime_peak_T (K)` |
| acms | `<stem>.features.csv` | `t_f_k` | `T_f (K)` |
| acms | `<stem>.features.csv` | `prominence` | `prominence (emu/Oe)` |
| tto | `<stem>.tto.csv` | `field_oe` | `field (Oe)` |
| tto | `<stem>.tto.csv` | `T` | `temperature (K)` |
| tto | `<stem>.tto.csv` | `kappa` | `kappa (W/(K*m))` |
| tto | `<stem>.tto.csv` | `kappa_std` | `kappa_std (W/(K*m))` |
| tto | `<stem>.tto.csv` | `seebeck` | `seebeck (uV/K)` |
| tto | `<stem>.tto.csv` | `seebeck_std` | `seebeck_std (uV/K)` |
| tto | `<stem>.tto.csv` | `rho_ohm_m` | `rho (Ohm*m)` |
| tto | `<stem>.tto.csv` | `rho_std` | `rho_std (Ohm*m)` |
| tto | `<stem>.tto.csv` | `kappa_e` | `kappa_e (W/(K*m))` |
| tto | `<stem>.tto.csv` | `kappa_ph` | `kappa_ph (W/(K*m))` |
| tto | `<stem>.tto.csv` | `power_factor` | `power_factor (W/(K^2*m))` |
| tto | `<stem>.tto.csv` | `kappa_e_std` | `kappa_e_std (W/(K*m))` |
| tto | `<stem>.tto.csv` | `kappa_ph_std` | `kappa_ph_std (W/(K*m))` |
| tto | `<stem>.tto_summary.csv` | `rrr_t_high_k` | `rrr_t_high (K)` |
| tto | `<stem>.tto_summary.csv` | `rrr_t_low_k` | `rrr_t_low (K)` |
| tto | `<stem>.tto_summary.csv` | `pf_at_thigh_w_k2m` | `pf_at_thigh (W/(K^2*m))` |
| tto | `<stem>.tto_summary.csv` | `zt_peak_t_k` | `zt_peak_T (K)` |
| tto | `<stem>.tto_summary.csv` | `kappa_ph_window_k_max` | `kappa_ph_window_max (K)` |

**Migration.** Name-keyed readers (pandas, `csv.DictReader`): apply the table, or export
with `--legacy-names` while you update them (0.8.x only). Always read with
`comment="#"`. Positional readers (Origin import templates): no column moved and no column
was inserted into an existing file, but a template that checks header text will see the
new names. Anything reading `meta.json["source"]` or `["app_version"]` must switch to
`source_name` + `sha256` and `instrument_app_version`. `meta.json["export_contract"]`
identifies the contract version: absent means a pre-0.8 export.

- `rho_ahe_no_switch` (`ahe.flags` / `ahe.down.flags`): no reversal was detected on the down
  sweep and no `--ahe-hc` was supplied, so the high-field intercept is curvature, not an
  anomalous step. It is declined (`null`), with the raw value kept under `ahe.withheld`.
  Supply `--ahe-hc` from M(H) of the same sample to assert the switch and override.
- `drift_sigma_degenerate`: the drift slope's σ is float noise on exact input. The drift is
  still subtracted, but its σ is not an uncertainty.

### Added

- **Opt-in ρ vs T² fit inset (`fit_inset`, P4).** A layout-file key (`plots[].spec.fit_inset`,
  default `false`; no CLI flag) on `resistivity_rho_t2`: an inset of ρ vs T² over
  [0, (1.3·T_fit,max)²] with the points in that range, the ρ = ρ₀ + βT² fit over its window and
  its dotted extrapolation to T² = 0, so the linearity and the intercept ρ₀ can be read (on the
  main T² axis the fit window is about 1 % of the axis). The y axis takes its own engineering
  prefix, named beside the channel. A declined (`rho0_unresolved`) or absent fit draws no
  inset and warns `fit_inset: no ρ = ρ₀ + βT² fit on this file; inset not drawn`; a fit line
  switched off with `fit_lines` draws none either and says so. Placement is the low-T insets'
  (measured corner, or left out with the note `fit inset omitted (...)`; where the note would
  leave the plot under 75 % of its fit_inset-off height, the figure is the fit_inset-off
  figure), and `insets: false` wins. Every `fit_inset: ...` warning is listed in the CLI
  `warnings[]` and on the GUI card. The option counts as acted on only when the inset is drawn. Off by default: every
  existing figure and saved preset (which has no such key) renders as before.
- **The agent skill drives every figure option (consolidation stage D).**
  `skill/cryosweep/SKILL.md` is rewritten around a task-to-recipe table, a decision tree, how to
  read declined figures, `no effect` warnings and `data.deprecations`, and one defaults block;
  probe detail moved, unchanged in meaning, to `skill/cryosweep/reference/*.md`. Gate G3
  (`tests/core/test_skill_recipes.py`) runs every recipe on `examples/` in CI. The generated
  options table gains a values column (choices or CLI syntax, from the parser) and the
  deprecated spellings become a table. README's plotting section points at the skill and
  `cryosweep options`.
- **Figure options say what they did, and reach the GUI (consolidation stage C).**
  - **No silent no-ops (D4).** An option that changed none of the drawn figures gives one
    `no effect: ...` warning naming each kind and why (not applicable / nothing to act on),
    in `plot` (one kind and `--all`) and on the GUI card (single and compare view). The
    renderer marks what it acted on (`plotting/acted.py`).
  - **Switches (D5):** `--no-fit-lines`, `--title`, `--no-legend`, `--no-annotation`; every
    boolean flag has a `--no-*` twin (default unset), so a layout or config `true` can be
    switched off. `--tight` is an OPTIONS entry (target `save`).
  - **One value-block switch (T2/T3):** `annotation: false` / `--no-annotation` hides the
    fit/value block on every kind (Cp/T, Curie-Weiss, Arrhenius, rho(T), entropy) with its
    window-sensitive spread lines. A decline stays on the figure. `tc_marker` now also acts
    on `acms_chi_t`, `lowt_inset` on `hc_full_cp_t`.
  - **GUI (D6):** a "Figure options" group per plot, rows shown per kind; temperature bins
    in the controls panel.
  - **Declared look changes:** (T1) MR loops, MR(T) and Kohler carry ONE caption below the
    figure (mode, rho(0), loop filter) instead of a note above the frame and a mirror
    caption; the mode clause is never dropped; the full wording is in the PNG/PDF/SVG
    metadata. (L4) a binned or gridded figure says so in a caption clause. (T4) the
    "N series (no legend; see CSV)" box is gone: a temperature colour bar for a temperature
    family, otherwise `key: see CSV` in the caption strip and a `legend:` warning. A fit block that the final layout
    left on data is placed again (a clear corner, else below the axes).
    (W2) a caption whose clauses do not all fit one line wraps to two lines, every clause at
    its shortest wording, broken between clauses, before an optional clause is dropped (the
    ρ(0) clause now stays next to the mirroring clause at paper-1col); a caption that fits
    one line is unchanged.
    (K1) a short key (at most three entries) that names a fit model is never replaced by
    `key: see CSV`: it goes into a clear inside corner (a long model label wrapped onto two
    lines) or below the axes, and the fit block moves out of its way. A temperature family
    with more temperatures than the colour cycle is keyed by the T colour bar at any font
    (the bar no longer depends on whether a categorical legend happens to fit).
    (R1) an ordered family's colour bar (T colour bar) stays on the right of the plot
    unless the canvas is narrower than 22 em (22 x the largest text size: 70 mm at 9 pt);
    only there does it go on top. The choice reads the canvas width and the font size,
    never a measured text width, so the default sans and a serif family place it alike
    (before, the wider sans tick labels sent it on top at paper-1col and the figure grew).
    A twin-axis composite keeps the measured test. Where the plot is narrower beside the
    right bar, a small marker key that no longer finds a clear corner gives way to
    `key: see CSV`, as it already did with a serif family.
    (K2) a short marker key (at most three marker entries, such as the R_xy(+B) /
    R_xy(−B) / R_asym key of the antisymmetrization figure beside its T colour bar) only
    gains: where the earlier rule drew it in an inside corner (free, or backed on almost
    nothing), it stays there unchanged; where that rule left `key: see CSV`, it now goes
    below the axes -- but only where every plot keeps 75 % of its height, its y label still
    fits, the key covers no tick or axis label and a T colour bar keeps its room. Where that
    does not fit either (very small canvases, e.g. 50 x 37.5 mm), the key gives way exactly
    as a short fit key does: no key, the `legend: N series do not fit`
    warning and `key: see CSV` in the caption. The T colour bar is decided first and is never
    given up for the key. It applies to any key of at most three marker entries: the three
    frequencies of an ACMS chi(T) figure and the even / raw key of a 50 mm MR figure keep
    their key too where it fits below (the caption then drops its pointer).
    (V1C) viridis colouring is cut at 0.9 on every path, as the ordered families and the MR
    kinds already were: the heat-capacity field colours of the full Cp(T) figure (open
    squares) and a user's `colormap` viridis / viridis_r no longer draw a series in the pale
    yellow end, invisible on white. Colours are chosen before the marker fill, so filled
    markers and lines on those paths take the same cut.
    (SB1) Hall T-dependence figures (R_H, n, μ vs T, field-sweep and temperature-dependent):
    when EVERY ±1σ bar on the figure is hidden by its marker -- the bar's longer arm, in
    points on the finished figure, is shorter than the radius (markersize / 2) of the marker
    drawn at that point -- the legend entry reads `±1σ (smaller than markers)`. If any bar
    shows (or a point has no marker of its own, e.g. binned), the entry stays `±1σ`. It also
    stays `±1σ` unless every plotted point carries a measured σ: a σ of zero, a missing or
    non-finite σ, or a point flagged `sigma_degenerate` / `sigma_zero_dof` keeps the plain
    entry (a zero-length bar is not a small measured uncertainty). Where the
    longer entry would cost the key on a small canvas, it steps down to `±1σ (< markers)`, then
    to the plain `±1σ` (seen at 60 x 50 mm and 50 x 40 mm serif: the short form; 50 x 40 mm
    serif with a three-entry key: the plain entry). The bars, the data and the σ are unchanged.
    (HC2S) Heat-capacity low-T fit block on small canvases: with two window-sensitive values
    the block below the axes had grown to 9 lines and collapsed the plot at 60 x 50 mm and
    50 x 40 mm (data a sliver, `constrained_layout not applied`, the Cp/T key dropped). Below
    the axes, where the one-line-per-group form is too wide, the block now quotes each value
    once (a flagged value with its σ and its window spread on the next line, the
    closing line `WINDOW-SENSITIVE · ± is σ (statistical), spread across fit windows` saying
    which is which, after the values and without a dangling colon). Where even that leaves the plot under 30 %
    of the canvas height, it shows the values and `WINDOW-SENSITIVE (σ and window spread: see
    JSON)`; at the last step the `--no-annotation` one-liner (`γ unphysical · window-sensitive
    (see JSON)`). Default, paper-1col and serif figures are unchanged. A trial layout that the
    shorter form replaces no longer leaves its `constrained_layout` warning behind.
  - Gate G6 (`tests/core/test_g6_options_behaviour.py`): every CLI option changes its figure
    or warns, on committed fixtures.
- **MR figures: four knobs, one resolver, declined combinations (consolidation stage B).**
  The MR loop figure is described by WHAT (`mr_parts` even | raw | odd | even+raw, and
  `raw_style` auto | lines | markers for the raw loop of even+raw), HOW (`mr_display` auto |
  mirrored | measured | paired | half | both_pairs) and LAYOUT (`mr_layout` single | stacked;
  `split_t_K` as before). New flags `--raw-style` and `--mr-layout`. `paired` is the view the
  old `lines_even` and `stacked` drew: genuine time-reversal pairs at their own sign plus the
  B = 0 vertex. One resolver (`cryosweep_core/plotting/mrmodel.py`) runs inside the renderer, so
  CLI, GUI and layout files resolve alike. The auto display is unchanged (and stacked -> paired).
  A combination without a figure is **declined**: no figure, plot null, the reason in
  warnings, never something else drawn silently. Declined: raw with mirrored / half /
  both_pairs / paired; odd with mirrored / half / both_pairs / paired; even alone with paired;
  even+raw with mirrored / half / both_pairs, or with the raw style of the other display;
  stacked with any part but even or any display but paired; Kohler with any part but even;
  MR(T) with raw lines, or at fixed fields (`--mr-fields`) with any part but even.
  **Behaviour changes** (drawn before, declined now; compare_tips G4 lists them): an explicit
  mirrored / half / both_pairs with `--mr-parts raw|both|odd` used to draw the even part
  silently; `stacked` with `--mr-parts raw|both|odd` used to ignore the parts; `--mr-parts
  raw|both|odd` on Kohler and `--mr-display lines_even` on MR(T) and Kohler (it now means
  even+raw there) used to be ignored. Every other old spelling draws the same pixels.
- **Deprecated MR spellings** (since 0.8.0, removed no earlier than 0.10.0): `--mr-parts both`
  = `--mr-parts even+raw --raw-style markers`; `--mr-display lines_even` = `--mr-parts even+raw
  --raw-style lines --mr-display paired`; `--mr-display stacked` = `--mr-layout stacked
  --mr-display paired`. Still accepted (flags, layout files, the GUI store); a use adds a
  `deprecated: ...` warning and a `data.deprecations` entry to the plot envelope, and
  `cryosweep options --json` lists them under `deprecated_values`.
- **Preset store schema 4 in a new file** (`~/.cryosweep_plot_presets.v4.json`). It is seeded
  once from `~/.cryosweep_plot_presets.json`, which this version never writes again, so older
  builds on the same machine keep their store. Old spellings migrate on every load. An entry
  that does not validate is kept: its invalid fields reset to the default, or the whole entry
  kept verbatim (and written back) when nothing is salvageable, each with a message in the GUI.
  Preset import uses the same migration and shows why it failed; a broken style sidecar is
  reported instead of ignored.

- **Figure options are self-described (consolidation stage A).** `cryosweep options [--kind KEY]
  [--json]` lists every figure option (each PlotSpec, GlobalStyle and role field, and the
  analysis flags that change figures) with its CLI flag, layout/style/config key, effective
  default, choices, kinds and tier, plus the keys each size and style preset sets
  (`cryosweep_core/plotting/options.py`, metadata only). `cryosweep plots <file>` adds per kind
  `options` and `curves` (the series keys a layout `curves` list may name). SKILL.md carries a
  generated options table (`tools/gen_skill_options.py`). Tests keep the parser, the models,
  the presets and the skill table in step with the registry. No figure or result changes
  (checked pixel by pixel against the previous tip with `tools/compare_tips.py`).

- **rho(T) inset ticks (C2)**: each inset axis labels at least two ticks, chosen at draw time
  (final layout, any size) from a denser candidate set, off the inset's data, the frame, the
  "K" and the channel name; an axis may move its labels to the opposite side (x top, y right)
  when that side is clearer; with fewer than two clear labels anywhere the two best get a white
  backing. The "K" stays the inset x label. Look change on every rho(T) inset.
- **inverse_chi fit window and model extrapolation (C1)**: the CW fit window is a light grey
  band over the window (the grey bar on the bottom spine read like a stray legend handle);
  the modified-CW curve is solid over its own fit window and dotted, lighter, outside it, with
  the legend entry "modified CW (··· extrap.)". inverse_chi only; the spine bracket stays on
  the other kinds. Look change on every inverse_chi figure with a fit.
- **Kohler honours the field grid (R17)**: with `field_grid` (PlotSpec or GlobalStyle; CLI
  `--field-grid`) each loop's genuine-pair even MR is averaged into the |B| bins of one grid
  (tesla, native-step rule included), at the bin's mean measured |B|, before the division by
  rho(0). Grid off = unchanged.
- **MR loop colours and lines-only (R16)**: on resistivity_mr, resistivity_mr_pct and
  resistivity_kohler the marker edge now follows the series' temperature colour (it was black,
  which made the loops hard to tell apart), edge width 0.8 pt, and the default T colormap is
  viridis clipped to 0-0.9 (no pale yellow on white), the same span as the ordered-family
  colouring of the other T-coloured figures. A user colormap, palette, edge_color or
  edge_width still wins. `PlotSpec.loop_lines_only` (CLI `--lines-only`) draws those loops as
  lines without markers. Look change on every default MR loop / Kohler figure.
- **MR loop filter (R15)**: `PlotSpec.mr_loops_T` (CLI `--mr-loops-t LO:HI`) keeps only the
  loops held in LO..HI K; `PlotSpec.mr_exclude_loops` (CLI `--mr-exclude-loops I,J`) leaves
  out loops by 0-based position in each bridge's `rho_h_curves`. On resistivity_mr,
  resistivity_mr_pct, resistivity_mr_pct_t (also with `mr_fields_T`) and resistivity_kohler.
  Display only; the loops left out are named in the note above the figure and in a
  `MR display: loop filter:` warning. Not in the GUI (the R13 options are not either).
- **both_pairs switching flag**: a genuine pair whose mirror value is interpolated on the
  opposite branch across that branch's switching (its steepest step, >= 4x the median step) is
  kept and flagged: `symmetrization.flags` gains `both_pairs_interp_across_switch` (also in the
  `symmetrization_flags` CSV column) and `symmetrization.interp_across_switch_oe` lists the
  main-branch fields. The both_pairs MR figure draws an × over those points, adds a note clause
  and a `MR display:` warning (`docs/physics-reference.md`).
- **Figure size presets and an equal-panel sizing mode** (figure request 5). New GlobalStyle keys
  (append-only; style schema 3, no value migration): `size_preset`
  (`paper-1col` / `paper-2col` / `report` / `slide` / `custom`, default `custom`), `size_mode`
  (`canvas` default / `panel`), `panel_w_mm`, `panel_h_mm`, `max_width_mm`, `multi_panel`
  (`auto` / `row` / `stack`), `insets`, `inset_font_pt`. In panel mode every data panel is
  66 x 50 mm at 9 pt (slide: 120 x 80 mm at 16 pt) and the canvas is derived from it, growing
  for outside legends and twin axes up to the column width; `vsm_mh` stacks its panels in one
  column. Canvas mode is unchanged. CLI `--figure-preset NAME`; GUI "Figure size" combo and an
  "equal panel size" checkbox. See docs/export-contract.md, "Figure size". The report width
  (160 mm) and the slide numbers are UNCONFIRMED placeholders.
- **Figure options (figure requests).** All display only; with each at its default every existing
  figure is unchanged except where a hidden fit now turns red (see Changed).
  - `GlobalStyle.channel_labels` / `--channel-label N=TEXT` (repeatable): a name for bridge
    channel N in the resistivity and Hall legends, the ρ(T)² fit labels and the ρ(T) inset.
    On resistivity figures it replaces the `Ch<n> ` prefix, or goes in front of an
    unprefixed label; a Hall figure (one channel) names it once, as a text-only first legend
    entry. Never written to an export or the JSON. A "Channel labels" field (`1=name; 2=name`) in the GUI Legend group.
  - `PlotSpec.thin` / `--thin N` (N ≥ 2): draw every Nth marker of each data series. Markers
    only: the data, connecting lines, fits, axis limits and exports keep every point.
  - `PlotSpec.axes_from_zero` / `--axes-from-zero y|x|xy`: an axis whose plotted data are
    all ≥ 0 starts at 0, all ≤ 0 ends at 0; two-signed data are left alone. Linear axes only;
    an explicit limit wins.
  - `--fit-color COLOUR`: one colour for every fit (`GlobalStyle.fit_color`). It now also
    reaches fits drawn in a fixed colour (the ρ(T) inset, grouped fit series) and every
    dotted extrapolation.

- **Heat-capacity low-T fit-window ladder.** The chosen low-T model is re-fitted
  with the window top lowered to 0.85/0.70/0.55 of its value; `lowt_ladder`, `gamma_spread` and
  `theta_D_spread_k` are new JSON keys (appended last), and `gamma_window_sensitive` /
  `theta_D_window_sensitive` / `lowt_ladder_incomplete` / `lowt_ladder_thin` join
  `fit.quality_flags` (spread > max(3σ, 5 %), the Hall/AHE rule). The spread is printed beside
  σ_stat in the warning, the report and the Cp/T figure annotation, never as ±. Default-on like
  the Curie-Weiss ladder; status, confidence (as for the Hall/AHE ladders) and the published
  γ/θ_D are unchanged. Rungs export to the new sibling `<stem>.hc_ladder.csv` (export contract:
  units in headers, `#` block when warned, meta `columns`).

- **Structured gate remedies and labelled fixed-prior confidence.** Additive envelope keys only. Every
  core gate `remedy` keeps `flag`/`example` and adds `cli_flag`, `label` (= `field`),
  `example_value` and `unit`; capabilities a user input can satisfy carry the same
  `remedy` (Hall thickness / longitudinal channel, ACMS molar normalization). Core text names
  the CLI form in a trailing `[CLI: …]` hint ("analyze it as Hall data [CLI: cryosweep hall
  <file> --hall-channel N]"; resistivity geometry → `--width-mm/--thickness-mm/--length-mm`;
  an unrecognized file → `--probe <name>` instead of "no analyzer for probe 'None'"). A
  `low_confidence` status now always carries a warning naming the confidence, the threshold
  and what bound it (resistivity, HC, VSM/MPMS, both Hall probes). ACMS, thermal transport
  and resistivity-without-fit label their set confidence as `confidence_parts.fixed_prior`
  and warn when it drives the status; ACMS/TTO status now honours `--confidence-min`.
  Non-positive-input gate reasons read `<input> must be > 0, got … [CLI: <flag>]`.
  GUI: the banner words a remedy as box label + example value and never shows a CLI flag
  or `[CLI: …]` hint; the capability strip suggests an input only where the core says one
  fixes it, and names the box.

- **Global marker fill and declared plot roles ** `GlobalStyle.marker_fill`
  (`open` | `filled`; default unset = each plot role decides) applies to role-styled and
  other series alike and has an *auto/open/filled* combo in the GUI. It never fills in a
  hollow point that means something (not identifiable, the fallback R_H estimator) or a
  plot that mixes open and filled points. Plot kinds now declare their style role in the
  catalog (`PlotKind.style_role`: T-dependence, field sweep, auto or none); a declared role
  wins over the x-label guess. The declared table matches today's guess on every kind a
  shipped example draws, so no figure changes; `tools/style_roles_table.py` lists it.
  Styling stays display only: rendering never changes an exported row or the JSON.

- **Branch-resolved anomalous Hall (`--ahe-branch`, `HallCfg.ahe_branch`; opt-in).** Stage
  B's field-sorted antisymmetrization averages the up and down branches, which is wrong for
  a hysteretic sample. With the flag on, each held-T Hall loop is also split by sweep
  direction (settling first reading dropped), |H_c| is taken from `--ahe-hc` (e.g. from
  M(H)) or the raw down sweep's switch, a linear time drift is removed using saturated
  points measured twice in the same state, and ρ_down(B) = [R_down(B) − R_up(−B)]/2 is
  formed (ρ_up is its exact mirror and is not reported). Two estimators of ρ_AHE, side by
  side: a fit ρ = R₀B + ρ_AHE·sign(B) on |B| ≥ max(`--ahe-bmin`, H_c + `--ahe-hc-margin`),
  and the reversal step of ρ_down across −H_c (ordinary slope removed locally, checked
  against R₀), plus a ≥ 5σ scan over trial reversal fields. New `point.ahe` and
  `<stem>.hall_ahe.csv`; `anomalous_hall` becomes applicable when ρ_AHE is published.
  Coercive field/remanence/step values that would rest on the virgin curve are withheld
  with a flag; coercive field and remanence carry a σ and are reported only where a
  reversal is seen at ≥ 5σ. The fit is re-run over a ladder of fit windows and its
  spread reported beside σ (`rho_ahe_spread_ohm_m`, `R0_spread`, `rho_ahe_window_sensitive`;
  rungs in `<stem>.hall_ahe_ladder.csv`). H_c detection measures departure from the
  background gradient and requires a level change at ≥ 5σ, so neither the sign of R₀ nor a
  single outlier decides it; a supplied H_c is cross-checked against the detected switch.
  AHE settings that would do nothing (no `--ahe-branch`, an unmatched `--ahe-hc`
  temperature, `hall-tdep`) raise a warning. On exact input a float-noise σ is published
  with `*_sigma_degenerate` and a warning, as for R_H. A temperature measured twice (two sweeps of one direction over
  the same field interval) is declined (`multiple_loops_pooled`), not pooled. Default
  output is unchanged. See physics-reference, "Branch-resolved
  anomalous Hall".
- **AHE in the GUI, plots and report.** The Hall tab (not Temp-Dep Hall, which ignores
  them) gets an "Anomalous Hall (branch-resolved)" group with the `--ahe-*` settings; it
  sends nothing until ticked, and an H_c list accepts `150:0.2; 200:0,25` or the CLI form.
  New plot kinds `hall_ahe_loop` (ρ_down(B) with the fit and coercive field),
  `hall_ahe_t` (fit and step vs T with σ; scan off by default) and `hall_ahe_hc_t`
  (axis from 0). The Hall report gets an AHE table (σ and window spread apart, withheld
  values printed with their flags) and `json.ahe`.

- **`heatcapacity.full_curve_max_k`** — upper end of the drawn and exported Debye-Einstein
  curve (default: the highest data temperature), with a "Curve to" box in the GUI's
  full-range fit group. It never cuts into the fitted window, and a value that is not a
  positive finite temperature is ignored with a warning.
- Every low-T fit, including the per-field ones, now reports its `fit_range`.

- **GUI: menu bar, Open Recent and drag-and-drop.** File (Open Ctrl+O, Open Recent with up to
  8 files, Export CSV, Save report, Export plots, Quit Ctrl+Q), Analysis (Analyze Ctrl+R,
  Grid/Focus Ctrl+G) and Help (About). Dropping a `.dat` file on the window loads it; other
  file types are refused with a message. A per-plot "controls" expander you opened stays open
  when the plots are rebuilt (refit, tab switch).
- **GUI: analysis runs in the background.** Switching tabs no longer freezes the window, and
  returning to a tab whose inputs are unchanged shows its result instantly from a per-tab
  cache that never serves a result for changed inputs. While any analysis runs, the plots and
  table are dimmed under a "recalculating…" notice, so an outdated result is never read as
  current. Every input field now re-runs the analysis when you leave it changed, the same way
  on every tab (several edits at once trigger one re-run); Analyze stays the explicit button.
  Heat-capacity model starting values and fix boxes never trigger an analysis by themselves,
  so a hand-set value never becomes a fit implicitly.
- **GUI: result table and window.** The window opens at about 85 % of the screen and
  remembers its size and position. Plots and the result table share a draggable divider (the
  plots get three quarters until you drag it); the table is hidden until there are results,
  is read-only and copies the selected cells as tab-separated text (Ctrl+C or right-click).
  It rounds numbers, shows a fit parameter's statistical σ beside it, lists capabilities
  after the results, shows fit quality as 1 − R², and uses readable names with units
  (θ window spread (K), molar mass (g/mol)); unknown fields keep their raw names. Tabs are in
  a fixed order starting with Magnetization, and the empty window says how to start. Focus
  mode enlarges the selected plot to the whole output area. Export plots asks before
  replacing files and remembers the last export folder. The Analyze and export buttons stay
  visible below the input panel instead of scrolling away.
- **GUI: presets list only what can be drawn.** Named presets and the Export plots dialog
  show only plots the loaded file can draw (the Heat Capacity Journal preset no longer shows
  an empty entropy plot). AC Susceptibility and Thermal Transport gain Journal and All plots
  presets. The plot grid uses fewer columns in a narrow window, and each card keeps a
  minimum width (the grid scrolls sideways instead of squeezing the axes).

### Changed

- **Heat-capacity window flags fire on 3σ alone.** `gamma_window_sensitive` /
  `theta_D_window_sensitive` used to need the low-T ladder spread above both 3σ and 5 % of
  the value, so a shift of many σ under 5 % was not flagged. They now fire at spread > 3σ
  (largest resolved-rung σ); the 5 % floor applies only when that σ is degenerate (the Hall
  rule: non-finite, or below 10⁻⁶ of the value). The spread is still published next to σ, and
  flag names, JSON keys and CSV columns are unchanged. Runs with a small but many-σ window
  shift gain the flag and a warning. The Hall and AHE ladders keep max(3σ, 5 %).
  The warning and the report now quote the σ the flag tests ("spread X = N σ_max (σ_max = Y,
  largest resolved-rung σ)"); they used to quote rung 0's σ, which could not reproduce the
  verdict. Figures: the fit annotation of a newly flagged file gains the flagged value's
  "window spread" line; `tools/compare_tips.py` declares this as HC2 (checked against the
  analyze envelopes: only the gained flag, its warning and that line may differ, and only
  when a flag was gained; every number the new text quotes must match the envelope). The
  quoted multiple never prints as the threshold (3.04 σ_max, not 3). Known cost, documented
  in physics-reference: on clean, correctly modelled data θ_D is flagged in about 5 % of noise
  realisations.
- **A fit hidden by its own markers is drawn red.** With `fit_color` unset, a fit in the
  colour of a marker series that covers half or more of its on-screen length is redrawn red
  (black when the axes already carry a red series, magenta when black is taken too), with its
  extrapolation and legend entry. A fit that shows between its markers keeps its series
  colour. Example: bridge 2's power-law fit on `resistivity_rho_t`, dashed orange on orange
  markers. Shipped examples that change: the superconductor and Hall-T-dependence ρ(T),
  `hall_rxy_vs_B`, `hall_raw_vs_asym`, the synthetic `hall_asym_vs_B`, the multifield 1/χ and
  the multifield low-T Cp/T.

- **Plot style defaults, chosen from preview contact sheets.** A field sweep
  is now drawn as points joined by a thin line up to 120 points (was 60; denser sweeps stay
  a bare 1.0 line), so a 61-120 point M(H) or R_xy(B) sweep keeps its measured points.
  T-dependence (open 5 pt, 2 K display bins) and loops (1.0 line) are unchanged. R_H(T)
  draws markers only (a line through scattered R_H read as a trend; *connect points: on*
  restores it), with the hollow fallback-estimator markers kept. `hall_raw_vs_asym` is
  never restyled: its marker shapes mean +B / -B / antisymmetrized. In the GUI, *connect
  points* now sits with marker size and fill and names its state (`auto` / `on` / `off`).

- **Default figures show every measured point, in a fixed house style.** `robust_view` is now
  off by default (it clipped χ at 2 K, the zero-resistance state and the semiconductor below
  118 K off the flagship examples; opt in with `{"robust_view": true}`). New GlobalStyle
  roles set the default look: temperature dependences as open 5 pt circles averaged in 2 K
  bins (display only), dense field loops as a thin line, sparse field sweeps as open 4 pt
  circles with a thin line. Keys `tdep` / `loop` / `sparse` / `sparse_max_points` /
  `style_roles` in `--style-file`. Kinds that encode meaning in marker fill or line style,
  explicit `connect_lines` / `marker_size`, NaN breaks and error-bar series are left as
  drawn. A low-T inset now keeps its tick labels clear of annotations; when the full-range
  view leaves no clear corner the inset is dropped with its on-figure note.
- **RRR means a residual resistivity ratio.** With a resistive transition it divides by ρ_N
  just above T_c (`rrr_basis`), not the zero-resistance floor: the superconductor example
  goes from 86.7 to 1.08. A ramp that does not reach ≤ 20 K and ≥ 250 K reports `rrr: null`,
  `rrr_declined: "partial_ramp"` and the endpoint ratio as `rho_ratio` with both
  temperatures. `.derived.csv` gains `rrr_basis`, `rrr_declined`, `rho_ratio`,
  `rho_ratio_t_high`, `rho_ratio_t_low` (appended).
- **Noiseless σ is published with a flag, on every probe.** A σ below 10⁻⁶ of its value is
  float noise: VSM and Hall now both publish the value with `sigma_degenerate` and a warning.
  Hall used to withhold those points (the noiseless Hall example now publishes 23 flagged
  carrier densities); VSM used to publish σ ≈ 10⁻¹⁰ silently.
- **`report` covers every probe and hides nothing.** New bodies for acms, tto and
  hall_tdep; every report prints `warnings[]` and each gate with its rerun flag; σ (labelled)
  and window spreads beside the values; resistivity adds T_c and E_a; declined values print
  as their reason. The MR table header no longer breaks Markdown; no emoji.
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
  real file whose modified fit has r² < 0 moved θ by about ten percent, at a value far outside
  any physical range — it is now declined, below). Windowed SI fits now fail where the CGS fit fails; they used to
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
  report adds the modified fit with its flags and lists the warnings. A modified fit with any
  declined parameter draws no curve and reads "modified CW declined (<flag>)" in the
  annotation (the stricter decline rule below wins over the cw-fit-window branch's
  "χ₀ unresolved" curve).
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

- **CLI: errors and warnings are JSON.** A usage error (unknown command, bad flag value such
  as a negative `--ahe-hc`) prints one JSON error envelope on stdout and exits 2; `schema
  <unknown>` exits 3. `run` prints `{results, exit, status, errors[], error?}`, where `status`
  is the worst step status (`cryosweep schema run` documents it). `warnings[]` now carries
  matplotlib layout problems (a collapsed axes) and "overwrote N existing file(s)" for export
  and plot. Error text no longer carries pydantic URLs or type names, and an option error
  without `--config` reads "invalid options:" rather than "--config:". `-h` describes every
  command and every flag.
- **A zero or negative thickness, molar mass, sample mass or sample dimension gates in core**
  (exit 10 on the CLI), so the GUI is protected too; reverse a wiring sign with
  `--geometry-sign -1`.
- **Figure layout follows the canvas it is drawn on.** Fit annotations (Curie-Weiss, heat
  capacity low-T) sit on a corner clear of data, fit curves and reference lines, shrinking
  by at most 2 pt, and otherwise go below the x label at export size. In a GUI grid card
  the axes keep at least half the card and one axis-label size: annotations fall back to a
  compact one-line form, then to "fit values in table", then hide; legends move to a free
  corner, a compact key or a single "n series" line. Export size is never treated as a card.
  Heat-capacity window-sensitive values read "γ = v ± σ unit (window spread s unit)", never
  merged. Units in annotations use the axis-label form (emu·K/(mol·Oe)).
- **The legend chooser sees what is drawn.** It now counts line segments, marker extent and
  error bars as ink, so a sparse figure no longer gets a legend on a marker or an error bar
  (it goes outside right when no clear spot exists). A lone legend is dropped on `hall_r2_t`
  and `hall_ahe_hc_t`. No scale-plus-offset header on Hall temperature-dependence axes.

### Fixed
- **GUI: a re-run requested while an analysis was running is no longer lost.** A worker
  delivers its result just before its thread ends, and the result handler could see that
  thread as still busy: an edit made during a tab-switch analysis, or a refit requested during
  a refit or an Analyze, was parked again and never run, so the screen kept a result for
  inputs that no longer matched. Each result handler now waits for the delivering thread to
  end (it has only to return) before it starts anything.
- **Hall fit-quality figure (1 − R² vs T) no longer fails when the misfit spans a decade** or
  more; it is drawn on a log axis, as intended.
- **Figure export skips a kind whose render fails** and writes the others, instead of
  aborting the whole export. A `skipped` list passed to `export_plots` receives
  `(kind, "render failed: ...")`, and the GUI export notice names the kind.
- **Hall AHE: a virgin sweep is never searched for the switch.** On a loop measured mirrored
  (virgin to −B_max first) the virgin curve is the only down sweep below 0 T. A broad rise of
  its magnetisation passed for a switch, so H_c was under-read and an anomalous step was
  published where the same sample measured the standard way declines. Such a loop now
  declines with `hc_not_detected` / `rho_ahe_no_switch`; a supplied `--ahe-hc` still sets
  H_c.
- **Resistivity MR: gross readings no longer steer the drift fit of the field separation.** The
  unweighted drift fit took every saturated reading, so a few spikes or a run of high readings
  could bias the fitted drift, shift every corrected reading and publish a wrong or impossible
  MR. The fit is now clipped with the existing outlier rule (median ± k·MAD,
  `quality.outlier_k`) applied to its relative residuals, refitted until the marked set is
  stable. Marked readings leave the drift fit and its window only; the even part, ρ(0) and the
  drawn loop keep them. Such a loop carries the flag `drift_fit_outliers_excluded` and the count
  in `symmetrization.drift_fit_outliers_excluded`. Where the clip leaves too few readings for a
  degree of the drift fit, a lower degree is fitted and `reason` says so; with no degree left the
  drift is not estimable (`drift_not_estimable` with the clip flag and count), no correction.
  Backstop: when a drift-corrected reading
  behind ρ(0), the 0 T end reading or the even part at any field is not positive, ρ(0) and every
  even-basis MR are declined (null, flag `mr_nonpositive_declined`); no other value takes their
  place, and the raw one-branch values stay, labelled by `mr_common_field_basis`. Loops where
  the rule marks nothing are unchanged; where the drift model misfits, the clip can also leave
  good saturated readings out of the fit (physics reference). Additive: export contract 1.
- **Figures: tick labels in the figure's font.** Tick numbers used matplotlib's default sans
  font at 10 pt next to 9 pt axis labels in every figure; they now use `font_family` at
  `tick_size` (else `font_pt`), twin and panel axes included. Every figure changes slightly.
- **Figures: inset text is at least 7 pt.** Low-T inset ticks and labels were 5 pt; they are
  now `inset_font_pt` (default max(font_pt - 2, 7)). An inset box too small for that text is
  left out with a note on the figure, and the heat-capacity inset drops its x-label (the host
  axis names the temperature), like the ρ and κ insets.
- **Figures: M(H) low-field panel.** Its x tick labels no longer run together (symmetric
  ticks, thinned when they still collide), and its legend markers are drawn at the plotted
  size instead of matplotlib's larger default.
- **The ρ(T) low-T inset says which channel it shows, and shows the fitted one.** It
  showed the first bridge, unlabelled, even when only another bridge carried the power-law
  fit. It now shows the one bridge with a drawn power-law fit; with several fitted bridges,
  or none, every bridge in its main-axes colour. A small label names the channel (the channel
  label, else `Ch<n>`). Every ρ(T) figure that draws the inset changes by this label.
- **The ρ(T) and 1/χ legend and the low-T inset no longer sit on the data.** The legend was
  pinned inside even when no inside spot was clear; it now moves outside (fitted into the
  exact-mm canvas) as other kinds do. The inset chooser now counts the data under the
  inset's tick labels too; when nothing is clear, the inset is dropped with its on-figure
  note. On the superconductor example rendered with `robust_view` the legend covered 26
  points and the inset 57. The inset also drops its y-label, which ran over its tick labels;
  the host axis carries the unit.
- **`robust_view` no longer leaves empty axis above (or below) the data.** Its per-line
  envelope could reach past the data on the side without a tail (the superconductor example:
  axis to 160 µΩ·cm, data to 102). The view is now clamped to the data before its padding.
  The low-T inset is also stricter: a clear spot must have no measured point under the
  inset or its tick labels (was: fewer than 3 points or ≤ 2 %).
- **Figures: a long legend no longer takes the plot's width.**
  - An exported figure keeps the size you asked for. The canvas no longer grows to fit an
    outside legend.
  - A legend is capped in rows and columns. Past the cap, the figure draws no legend and
    notes "n series (no legend; see CSV)".
  - A family of more than 12 series ordered in temperature or field gets a colourbar instead
    of a legend. Fields of 10 kOe or more are labelled in kOe. Sweep direction (↑/↓) stays
    visible with its own small key. On a twin χ(T) figure the colourbar sits on top.
  - A short key, such as a fit key, stays inside the plot.
  - Fit annotations shrink their font when they would not fit on a small GUI card.
- **Figures: near-constant axes are readable** A linear axis whose data spans
  less than 1e-3 of its magnitude is widened to ±1e-3 with at most five ticks; a log axis
  that narrow shows the decade that holds the data. No ScalarFormatter keeps an additive
  offset header. The Hall R_H/n twin is no longer squeezed by its tick labels.
- **Figures: fits and uncertainty, only what the result contains** ρ(T²) fit
  legends name the channel when several channels are drawn, and the fits sit above the data.
  A thin bracket on the T axis marks the window a fit used (ρ(T²), Curie–Weiss, κ_ph).
  The κ decomposition draws the κ_ph = B·Tⁿ fit over its own window, and nothing when the
  fit declined. Hall R_H, n and μ vs T carry ±1σ bars from the σ each point publishes
  (asymmetric exact interval for n). On a multi-field 1/χ figure the CW legend names the
  fitted field block and the fit takes that block's colour.

- **Modified Curie-Weiss no longer depends on the unit system.** In SI (χ ~ 10⁻⁸ m³/mol)
  curve_fit stopped early and published C ~58 % high and θ tens of K off, with small σ,
  while the same sample in CGS was right. The fit now runs on χ/median|χ| (`x_scale="jac"`)
  and converts C, χ₀ and the covariance back with the exact scale, so CGS and SI agree to
  rounding; the plain fit (linear) was already invariant and is now tested too. A declined
  modified fit also withholds `covariance` (null, original under `withheld.covariance`).

- **The default plot style survived only the first GUI launch.** Saving the preset store (every
  GUI close) wrote every style field, and on reload `marker_size` / `connect_lines` read as user
  choices: every role then drew 3.0 pt markers and dense field loops kept markers. The same
  happened to a `.style.json` exported from the GUI and passed to `--style-file`. Both fields
  are now `None` = auto (the style role decides; 3.0 pt and connected lines off-role), and the
  GUI shows an *auto* marker size and a three-state *connect points* box (partial = auto).
  **Style preset schema 2:** the store's `version` is 2 and exported `.style.json` files carry
  `style_schema: 2`. Older stores and style files migrate once: a stored `marker_size` of
  3.0 or `connect_lines: true` (the old defaults) becomes auto; any other value is kept. A
  deliberately chosen 3.0 pt or connect-on in an old file is therefore lost once.

- **The modified Curie-Weiss fit declines like every other fit.** `fit_modified` was
  published with no quality control, and χ₀ was annotated on the 1/χ figure whatever its σ.
  It now carries `<p>_unresolved` (σ ≥ |value| or non-finite) and `<p>_at_bound` (θ at T_min,
  C at its floor; voids the whole fit) flags; declined parameters are `null` in
  `params`/`sigma` with the numbers under `fit_modified.withheld` (μ_eff goes with C). The
  modified curve and the χ₀ line are drawn only when C, θ and χ₀ are all published. On the
  synthetic VSM example (a pure Curie-Weiss sample) χ₀ is now declined, so its report shows
  `chi0 | declined` and its 1/χ figure no longer draws the modified curve. The 1/χ
  annotation shows one labelled block per fit (`CW:` and `modified CW:`); it used to put the
  plain fit's θ/C beside the modified fit's χ₀ as if they were one result.

- **μ_eff prefactors are derived from CODATA constants, not rounded literals.** μ_eff =
  √(3 k_B C / (N_A μ_B²)) (CGS-emu; SI adds μ₀) is now computed from k_B, N_A (exact) and
  μ_B (CODATA 2022) instead of 2.827 / 797.8: 2.82787 (CGS) and 797.73 (SI). Published μ_eff
  (and its σ, ladder values and window spread) moves by +3.07×10⁻⁴ relative in CGS and
  −9.1×10⁻⁵ in SI, and the two unit systems now give the same μ_eff for the same sample (they
  disagreed by 4.0×10⁻⁴). The examples README values (3 significant figures) do not change.

- **A short field sweep right after an abrupt temperature jump is kept.** The segmenter labels
  rows by rolling activity, so after a long temperature sweep and a jump (a jump of hundreds of kelvin)
  the windows of a virgin field sweep of only a few readings span the jump and were labelled temperature.
  The merged block failed the span guard and its recovery kept only the held-field stretch, so
  the virgin sweep was lost and the branch-paired AHE fit at the new temperature had no
  negative-field points (`fit_too_few_points`). Recovery now also tests the rows outside the
  kept pieces: a stretch of at least `stability.short_ramp_min_len` rows over which the other
  axis is the unambiguous sweep becomes a block swept by that axis. Only blocks the guard had
  already rejected reach this path. A shorter remainder is still lost (KNOWN-ISSUES 43).
- **Declined numbers no longer leave through JSON or `report`.** A declined resistivity power
  law (`n_at_bound` / `n_unresolved`) has null `params`/`sigma` with the fit under
  `power_law.withheld`. Heat-capacity parameters with σ ≥ |value|, a non-finite σ or on a
  bound are null, kept under `withheld`, blank in CSVs and not drawn (θ_D = 206 ± 326 K at
  50 kOe, θ_E at zero Einstein weight). The single-field low-T fit and the Debye-Einstein
  fit now carry σ.
- **Invalid sample inputs gate instead of returning ok.** A non-positive `--thickness`
  (which flipped the carrier type), `--molar-mass`, `--mass-mg` or geometry value gates on
  its flag (exit 10); a non-positive `--temp-interval` or `--dpi` and an unknown
  `--plot-kind` are errors (exit 2). Partial geometry warns that it is unused.
- **Output stems keep their dots.** `--out run_0.5T` wrote `run_0.png` / `run_0.points.csv`,
  so runs named `_0.5T` and `_0.7T` overwrote each other.
- **`plot --all` says what it did not draw**, one warning per skipped kind with the reason.

- **Resistivity columns written in Ω·cm are read in Ω·cm** (KNOWN-ISSUES 52). MultiVu writes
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
  Hall term, or from ±B pairs that mix runs** (KNOWN-ISSUES 57). n = 1/(e|R_H|) and the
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
  (KNOWN-ISSUES #56). Row heights were recomputed while the header still reported the column's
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
  cannot be separated). `<stem>.mr_percent.csv` gains appended columns, in the 0.8.0
  naming (units in the header; left out under `--legacy-names`): `mr_odd_contaminated`,
  `mr_even_percent_at_max_field`, `mr_even_max_abs_field (Oe)`, `rho0_even (Ohm*cm)`,
  `rho0_source`, `odd_fraction`, `noise_fraction`, `drift_per_hour (Ohm*cm/h)`,
  `drift_sigma_per_hour (Ohm*cm/h)`, `symmetrization_flags`, `rho0_zero_field_tol (Oe)`,
  `rho0_zero_field_tol_source`, `mr_loop_index`, `n_loops_at_temperature`; a new
  `<stem>.mr_even.csv` (`channel`, `held_temperature (K)`, `field (Oe)`, `rho_even (Ohm*cm)`,
  `rho_odd (Ohm*cm)`, `mr_even_percent`, `rho0_even (Ohm*cm)`, `rho0_source`) holds the even
  and odd curves. The Markdown report and the GUI output panel show both values.
- **`heatcapacity.full_curve_max_k`** — upper end of the drawn and exported Debye-Einstein
  curve (default: the highest data temperature), with a "Curve to" box in the GUI's
  full-range fit group. It never cuts into the fitted window, and a value that is not a
  positive finite temperature is ignored with a warning.
- Every low-T fit, including the per-field ones, now reports its `fit_range`.

- **GUI: gated runs and late results.** Export CSV / Export plots on a gated result refuse and
  write nothing, and the notice says why. Export confirmations appear on a separate notice
  line below the status. Buttons that would start a refit are disabled and the cursor shows
  busy while an analysis runs. An analysis that raises delivers an error result instead of
  leaving the window on "analyzing…". Loading a second file before the first finished no
  longer leaves the first file's status or error on the banner, and a superseded refit is no
  longer drawn. The empty-plot and gate messages are specific to each tab and no longer name
  an input the tab does not have. A failed preset import is reported on the banner. Editing
  the Hall channel box refits. A heat-capacity θ_E box whose Einstein term was declined
  stays blank instead of showing the withheld value, and is not written back as fitted.
- **Figures: smaller defects.** The Curie-Weiss annotation wraps when wider than the panel
  and no longer pushes an outside legend onto the data. The twin χ(T) card names its second
  axis when its label is dropped. The Hall R² panel is readable and `hall_ahe_t` markers
  have air. The near-constant log view always contains every point.
- **Examples README**: the superconductor example is documented as having no resistivity
  outlier badge (the normal-state points are clean), matching the code.

### Added — Curie-Weiss fit windows (merged from `cw-fit-window`)
- **Curie-Weiss ladder rungs with C ≤ 0 are excluded from the spread** (both ladders): they
  stay listed with `c_nonpositive: true` (`C_nonpositive` in the rung's `flags` cell). A
  turned-over 1/χ window used to put an arbitrary θ into θ_spread.
- **Hall R_H fit window** — `HallCfg.fit_bmax_T` (CLI `--hall-fit-bmax TESLA`, `analyze`
  and `plot`) fits every loop's Stage-B line, its instrument σ and its field-window ladder over
  |B| ≤ that value. Without it nothing changes, but a file whose loops reach different fields
  (B_max differing by > 5 %) gets the result flag `fit_bmax_varies` and a warning with the
  ranges and the remedy: any curvature in R_xy(B) otherwise steps R_H(T) where B_max changes.
  A loop short of a set window keeps its R_H and is flagged `fit_bmax_short`. Each point
  records `fit_bmax_T`; the R_asym and branch fit lines are drawn over the fitted window only.
- **Hall through-origin fit** — `HallCfg.fit_through_origin` (`--hall-fit-through-origin`)
  makes the headline R_H a line through 0 (R_asym is odd). Default off: no published R_H
  moves. Both fits are always reported on the same window, as `R_H_free_intercept`,
  `R_H_through_origin` and the free fit's intercept `asym_intercept_free_ohm`, with
  `r_h_fit_model` naming the headline. Hall `points.csv` appends `fit_bmax (T)`,
  `r_h_fit_model`, `R_H_free_intercept (m^3/C)`, `R_H_through_origin (m^3/C)` and
  `asym_intercept_free (Ohm)`; `--legacy-names` leaves them out, as it does the new config
  keys while they are at their defaults.
- **Curie-Weiss T_max ladder** — `vsm.cw_ladder_tmax_k` (CLI `--cw-ladder-tmax
  30,50,100,150,200`, in `analyze` and `plot`) makes the Curie-Weiss window ladder walk the
  upper edge: rung k refits T ≤ cutoff_k. For a weak Curie tail on a diamagnetic background,
  where only low-T windows (3–30 … 3–200 K) are meaningful and the default T ≥ 25 K rungs all
  sit where the background dominates. Ladder entries gain `tmax_k`; `fit_params.csv` gains a
  `rung_tmax_k` column and `theta(T<=…K)` row tags **only in this mode** (default output
  unchanged); report and GUI name the upper edge. Invalid lists are ignored with a warning.
- **`FitResult.params` / `sigma` values are number-or-null in the JSON schema, for every
  probe** (from cw-fit-window): the plain Curie-Weiss μ_eff is null for C ≤ 0, and that
  fit used to fail validation instead (a T_max rung or a narrow window with C ≤ 0 was
  silently lost). Anything that formats fit values must handle null.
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
- **`heatcapacity.full_curve_max_k`** — upper end of the drawn and exported Debye-Einstein
  curve (default: the highest data temperature), with a "Curve to" box in the GUI's
  full-range fit group. It never cuts into the fitted window, and a value that is not a
  positive finite temperature is ignored with a warning.
- Every low-T fit, including the per-field ones, now reports its `fit_range`.

### Added — figure requests

- **A user window for the ρ(T) power-law fit.** `resistivity.power_law_fit_min_k` /
  `power_law_fit_max_k` (CLI `--rho-fit-tmin` / `--rho-fit-tmax`, GUI "Power-law window" on the
  resistivity tab) bound the power law ρ = ρ₀ + A·Tⁿ, its cutoff ladder and the other low-T
  fits, in `analyze`, `plot` and `export`. The ladder runs inside the window (rungs relative to
  the fitted points). Unset, the automatic window (T ≤ 30 K above a detected transition) is
  unchanged. Use it to keep an artefact below the window out of the fit. An invalid window is
  ignored with a warning; one leaving < 4 points gives no fit and a warning naming the keys.
  The report names the fitted range.
- **MR at a common field.** Loops that reach different fields (±8 T at low T, ±5 T above) gave
  MR(H_max) values that step where H_max changes. Every field loop now also reports
  `mr_percent_at_common_field` at one field B_c: `resistivity.mr_field_T` (CLI `--mr-field`),
  or by default the smallest |B|max among the loops (`data.mr_common_field_T`,
  `mr_common_field_source`). Interpolated inside the loop's data, from the branch-paired even
  part when the loop was separated (`mr_common_field_basis`), else from the raw loop. A loop
  within 5 % of B_c is evaluated at its own reach (`mr_common_field_T` per loop); one further
  short is declined — `null`, flag `mr_field_short` in `mr_flags`, a warning — never
  extrapolated. The raw and odd values at the same field ride along
  (`mr_raw_percent_at_common_field`, `mr_odd_percent_at_common_field`).
  `mr_percent_at_max_field` is unchanged. Appended to `.mr_percent.csv` (left out under
  `--legacy-names`); a common-field table in the report.
- **MR figures with and without the odd part.** `PlotSpec.mr_parts` (CLI `--mr-parts`):
  `even` (default: the branch-paired even part where the loop was separated, the raw loop,
  tagged "raw", where not), `raw`, `both` (even filled, raw hollow in the same colour, each
  tagged) or `odd` (the odd part / ρ(0)), on `resistivity_mr_pct` and `resistivity_mr_pct_t`.
  The figure says above the frame which part it draws. A file with no separated loop draws
  exactly as before. New series keys: `<loop key>:even` / `:odd` on `resistivity_mr_pct`,
  `b<ch>:mrT:even` / `:raw` / `:odd` on `resistivity_mr_pct_t`.
- **Even-MR ρ(0) is the remanent pair by default (R9).** ρ(0) = [down(0) + return(0)]/2: the
  descending branch's zero crossing and the return branch's arrival at 0 T, the time-reversal
  pair of remanent states; the virgin branch is never used. The previous rule (the reading
  nearest 0 Oe on the main and on the return branch) stays as `resistivity.mr_rho0_baseline =
  "main_post_mean"` (CLI `--mr-rho0`, in `analyze`, `plot` and `export`). Each loop's
  `symmetrization` names the choice (`rho0_baseline`), lists the readings used
  (`rho0_readings`: branch, time, field, value) and carries both values side by side
  (`rho0_remanent_pair`, `rho0_main_post_mean`). **MR values on hysteretic files can change**:
  the even MR, the odd fraction and the common-field MR move wherever the two rules pick
  different zero-field readings (a branch with several readings within the zero-field
  tolerance, e.g. a dwell or a finer approach step). On a loop that sweeps through 0 T once
  per branch both rules pick the same two readings and nothing changes; the shipped
  synthetic fixtures do not change. A branch that never reaches 0 T declines the MR
  (`rho0_unavailable`, `rho0_remanent_pair_missing`) — no fallback, since the other rule needs
  the same branch. New `.mr_percent.csv` columns `rho0_baseline`,
  `rho0_remanent_pair (Ohm*cm)`, `rho0_main_post_mean (Ohm*cm)`, and `rho0_baseline` on
  `.mr_even.csv`. The MR figures' parts note ends with "ρ(0): remanent pair, down(0)
  interpolated".
- **down(0) is interpolated to B = 0 by default (R9, round 2).** The remanent pair's down(0)
  is the linear interpolation between the two consecutive down-branch readings that bracket 0
  (`resistivity.mr_rho0_down = "interpolate"`, CLI `--mr-rho0-down`), accepted when they are at
  most 1.5 local field steps apart; a wider gap around 0 or no crossing declines ρ(0) and the
  even MR (`rho0_down_gap_at_zero` / `rho0_down_no_bracket`), never extrapolated or bridged. A
  coarse grid whose readings miss 0 T is still interpolated, flagged `rho0_interpolated`. Below the
  ordering temperature the down reading nearest 0 T can sit past zero, where ρ(B) is steep, so
  **ρ(0) and every even MR value change on such files**; above it, or where a reading sits at
  0 T, nothing changes. `"nearest"` restores the previous behaviour. `rho0_down_method` names the
  method (JSON and `.mr_percent.csv`); an interpolated reading is `how: "bracket"` in
  `rho0_readings` with the two bracketing fields, values and times.
- **return(0) is the return's last swept reading; the 0 T end reading gives a band (owner
  decision "both, swept is main").** When the return scan's arrival at 0 T follows a field step
  that is not the sweep's own (more than 25 % off: the magnet stopped), that reading is a
  separate end reading: return(0) = the last swept reading, held (`how: "held"`), within the
  1.5-step bracket rule or the MR declines (`rho0_return_swept_beyond_bracket`). The end reading
  gives the second value: `rho0_end0`, `rho0_band_min`/`_max`, `rho0_end_reading_rel_diff` (flag
  `rho0_end_reading_differs` above 0.5 %), `mr_percent_end0`, `mr_percent_at_max_field_end0`,
  `mr_percent_at_common_field_end0`, in JSON and CSV. It is left out of the pairing. Figures,
  the common-field scalar, MR(T) and Kohler use the main value, so **ρ(0) and every even MR
  value change on files whose return ends with such a reading**; a return reaching 0 T on its
  own step is unchanged (band zero). Figure note: "ρ(0): swept pair; end-reading band in CSV".
- **Pre-loop ρ(0) fallback for a loop without a remanent pair (owner decision).** Only where
  the remanent pair is missing, ρ(0) of that loop = the zero-field reading(s) taken before the
  loop (leading the loop at |B| <= the zero-field tolerance), at the loop's held temperature
  within `hall.temp_interval`, else declined (`rho0_preloop_off_temperature`). Flag
  `rho0_preloop_fallback`; `rho0_readings[].branch = "pre_loop"`. Such a loop now has an even
  MR and counts as an even-basis point in the common-field scalar, MR(T) and Kohler; its band is
  the one value. Figure note clause: "ρ(0) pre-loop for 2 K". No pre-loop reading → declined as
  before; every other loop is unchanged.
- **Drift-extrapolated ρ(0) readings get a band and a flag (owner decision "Corrected, band +
  flag").** A ρ(0) reading outside the drift-fit window (the time span of the saturated readings
  the drift is fitted on) by more than its branch's own sweep time from 1 T to 0 keeps its
  corrected value, and `rho0_uncorrected` (those readings uncorrected) widens
  `rho0_band_min`/`_max`; flag `rho0_drift_extrapolated`, `rho0_drift_rel_shift`,
  `mr_percent_at_max_field_uncorrected`, `mr_percent_at_common_field_uncorrected`, in JSON and
  `.mr_percent.csv` (four new columns, blank on loops without such a reading). A normal
  return(0) is not flagged.
- `rho_h_curves[].rho_zero_field_basis = "one_branch"` names what the curve-level ρ(0) is: the
  one-branch baseline of `mr_percent_at_max_field` and the raw MR, not the even MR's
  (`symmetrization.rho_zero_field`). Values unchanged.
- **The even MR at the common field uses the time-reversal pair only (R9, owner decision).**
  `mr_percent_at_common_field` (even basis) was ½[MR(+b) + MR(−b)]; on a 0 → +B → −B → 0 loop
  the −b side pairs with the virgin curve. It is now the down(+b) + return(−b) pair alone
  (`mr_common_field_pairing = "down+return"`); a closed loop averages its two genuine pairs
  (`both_pairs`); no genuine pair reaching b declines (`mr_no_time_reversal_pair`). **MR(T)
  values change below B_max on hysteretic or drifting loops** (e.g. a 5 T common field on ±8 T
  loops); at b = B_max nothing changes. New per-point `symmetrization.pair_source`
  (`return` | `virgin`), `symmetrization.main_branch`, and a `mr_common_field_pairing` column
  in `.mr_percent.csv`.
- **MR figures never mix raw into an even figure silently (R9 round 6).** In the default
  `even` mode a loop without an even part (e.g. its return never reaches 0 T) is no longer
  drawn as its raw loop in the even style; the note above the frame names it, e.g.
  "no even part: 2 K (return branch does not reach 0 T)", and MR(T) leaves out its raw-basis
  point the same way. `PlotSpec.mr_raw_fallback` (CLI `--mr-raw-fallback`) draws those loops
  hollow and dashed with a "raw, no even part" legend entry. A file with no separated loop
  draws its raw loops as before.
- **`PlotSpec.curves` works with `mr_parts`.** A listed loop key (`b1:H:10.0:0`, `b1:mrT`)
  selects the loop and `mr_parts` picks its part; listed part keys (`…:even`) are drawn as
  listed. Before, loop keys under `even` drew the raw loops, and part keys of one bridge
  pulled in every bridge.
- **A layout's unknown curve keys are dropped, not the whole list (R9 round 7).** One key the
  file does not have used to reset a plot's `curves` to "draw everything". Now only the
  unknown keys are dropped and a warning names them (CLI `warnings[]`, GUI banner on a
  restored layout); when no listed key is left the plot draws nothing and says so. This strict
  rule is for layouts the user gives (CLI `--layout-file`, a loaded preset). The GUI's automatic
  "last used" restore onto another file keeps the matching keys quietly and, when none match,
  shows the kind's defaults with a note ("saved curve selection does not match this file;
  showing defaults") -- never an empty card.
- **`hall_asym_vs_B` takes the field style role** (owner pick, R9 round 7): a sparse |B| sweep
  draws open markers joined by a thin line, also with `--thin`; before, it kept the
  renderer's filled markers. Default figure that changes: `hall_asym_vs_B`.
- **Axis labels draw subscripts** (R9 round 7): R$_\mathrm{asym}$, R$_\mathrm{H}$, R$_\mathrm{xy}$,
  ρ$_\mathrm{xx}$, μ$_\mathrm{B}$/f.u. instead of a literal underscore, on every figure (a final
  pass over the axis labels). JSON and CSV names keep their underscores.
- **ρ(T) low-T inset: tick labels inside its frame, units named** (R9 round 7). The tick labels
  sat outside the inset frame, on the host's data, and the inset named no unit. Ticks now point
  in with their labels inside the frame (labels too near an end are left blank so nothing
  crosses the frame or meets the other axis), a small "K" marks the x axis, and the channel
  label carries the ρ unit ("Ch2 (µΩ·cm)"). Default figure that changes: `resistivity_rho_t`
  wherever the inset is drawn.
- **inverse_chi says where the modified CW was fitted, and never prints an out-of-range θ**
  (R9 round 7). The modified-CW curve gets its own fit-window bracket (dashed like its curve,
  raised clear of the plain CW's bracket on the spine); the curve stays one line. A plain CW
  fit flagged `theta_out_of_range` is annotated "CW fit declined (θ out of range)" with no
  number (JSON and flags unchanged). Default figure that changes: `inverse_chi` where the
  modified CW is drawn (e.g. `magnetization_vsm_multifield`).
- **The MR parts note never collides with a title** (R9 round 7). With `PlotSpec.title` the
  note sits a fixed 3 pt above the frame and the title is raised by the note's height, at every
  size and on GUI cards. Figures without a title are unchanged.
- **One style role per MR figure.** On `resistivity_mr_pct` and `resistivity_mr` every loop
  of the figure takes one role: the sparse look (open markers + thin line) only when every
  series is sparse, otherwise the dense look (thin line) for all. Before, 8 T loops (dense)
  drew as lines beside 5 T loops (sparse) as large markers. Other kinds keep a role per
  series. No shipped example or synthetic fixture figure changes (checked: the five
  resistivity/Hall examples and every `rho_*`/`hall_*` fixture render identically).
- **`resistivity_mr_pct_t` plots the MR at the common field** and names it on the axis
  ("MR at |B| = 5 T (%)"); a pre-0.8 result keeps MR at H_max.
- **Branch-resolved AHE runs per loop instance.** With the loop-instance merge, a temperature
  measured in two separate runs (another temperature or a time gap between them) is two
  points, each analysed alone, instead of one group declined as `multiple_loops_pooled`
  (KNOWN-ISSUES 45, narrowed).
- GUI output table: labels for `mr_common_field_T`, `mr_common_field_source`,
  `rho_xx_source`, `rho_xx_geometry`, `max_gap_s` and the `mr_field_symmetrization` capability.
- `--legacy-names` drops the 0.8.0 config keys of this work (`resistivity.power_law_fit_*`,
  `mr_field_T`) and of the loop-instance / MR merge (`geometry.cross_section_mm2`,
  `hall.combine_repeat_loops`, `stability.max_gap_s`, `resistivity.mr_*`) from `meta.json`
  while they are at their defaults, so it still reproduces 0.7.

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
  mobility rises by up to tens of percent at the lowest temperatures. A setpoint with no zero-field row of its own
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
  Both exit **0 → 11**, as does the real reference file, at a confidence below 0.5. The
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
  through the σ-floor change below; on the real file, about half. A withheld value is not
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
  heat-capacity file γ fits to a negative value; the annotation says so, and the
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
