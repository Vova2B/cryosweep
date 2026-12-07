# Figures: MR knobs, point reduction, default look, size, captions, files, GUI

Linked from [SKILL.md](../SKILL.md). Every cell and string below was produced by running
`cryosweep plot` on `examples/hall_field_sweeps.dat` (three loops at 10/100/300 K; its MR is
synthetic-flat, so these figures prove which knob acted, not physics) and the other examples.

## MR knobs: WHAT, HOW, LAYOUT

- WHAT `--mr-parts even|raw|odd|even+raw` (`spec.mr_parts`, default `even`: the branch-paired
  even part where the loop was separated, the raw loop where not). `--raw-style auto|lines|markers`
  (`spec.raw_style`) styles the raw loop of `even+raw` only; on any other part it is reported
  `no effect`.
- HOW `--mr-display auto|mirrored|measured|paired|half|both_pairs` (`spec.mr_display`, only on
  `resistivity_mr_pct`). `mirrored` = the even part at the genuine pairs down(+B)/return(−B),
  mirrored to −B (caption says so); `measured` = every point of the chosen part at its own sign;
  `paired` = genuine pairs only, at their own sign; `half` = B ≥ 0 only; `both_pairs` = a closed
  loop's even part from both time-reversal pairs (a diagnostic). `auto` = mirrored for `even`,
  measured otherwise, paired in the stacked layout.
- LAYOUT `--mr-layout single|stacked` (`spec.mr_layout`; stacked = even MR over the odd part,
  sharing B) and `--mr-split-t T` (`spec.split_t_K`; one figure, (a) loops with held T ≤ T and
  (b) > T, own legend and y scale; on `resistivity_mr`, `resistivity_mr_pct`, `resistivity_kohler`).

Valid cells on `resistivity_mr_pct` (everything else is declined, with the reason):

| layout | mr_parts | draws with mr_display | declined |
|---|---|---|---|
| single | `even` (default) | auto (= mirrored), mirrored, measured, half, both_pairs | paired (explicit even + paired) |
| single | `raw` | auto (= measured), measured | mirrored, paired, half, both_pairs |
| single | `odd` | auto (= measured), measured | mirrored, paired, half, both_pairs |
| single | `even+raw` | auto/measured (raw = hollow markers), paired (raw = thin lines) | mirrored, half, both_pairs; measured + `--raw-style lines`; paired + `--raw-style markers` |
| stacked | `even` | auto, paired | mirrored, measured, half, both_pairs; any other part |

`--mr-display paired` given ALONE (mr_parts left at its default) draws even+raw with raw lines;
an explicit `--mr-parts even --mr-display paired` is declined. MR(T) (`resistivity_mr_pct_t`):
parts even/raw/odd/even+raw (raw as hollow markers; `--raw-style lines` declined); with
`--mr-fields` only the even part (others declined); `--mr-display`/`--mr-layout` report
`no effect` there. Kohler (`resistivity_kohler`): the even part only (every other part declined:
"the Kohler plot is the even part only").

Loop selection, applied before the split: `--mr-loops-t LO:HI` keeps loops whose held T lies in
LO..HI K; `--mr-exclude-loops I,J` drops loops by 0-based position in each bridge's
`rho_h_curves` (JSON order). Both act on `resistivity_mr`, `_mr_pct`, `_mr_pct_t` and `_kohler`, and
name what they left out in a warning (`MR display: loop filter: held T 0..150 K: left out #2
(300 K)`, `MR display: loop filter: excluded #2 (300 K)`) and in the caption (`loops 0–150 K only
(1 left out)`). A split with an empty side draws one panel; the caption says so (`split at 500 K:
no loops at T > 500 K (one panel)`) and a warning says so (`split at 500 K: no loops at T > 500 K —
drew one panel`). `--mr-raw-fallback` draws an even-figure
loop without an even part as its raw loop (hollow, dashed, legend "raw, no even part").
`--lines-only` draws MR loops and Kohler as lines without markers. `--mr-fields B1,B2` draws
MR(T) at those fields (T), one series each; a field no loop reaches gives
`no series selected` (plot null).

## Point reduction (display only; fits, JSON and CSV keep every row)

- Temperature dependences (tdep role): averaged in `bin_k` = 2 K bins by default. Not applied to a
  series spanning fewer than 40 bins, never across a NaN break, never on error-bar series.
  `--bin-segments T_LO:T_HI:WIDTH,...` replaces `bin_k` with adaptive segments (readings outside
  every segment are drawn as measured); `--bin-fine T_C:HALFWIDTH:WIDTH` adds a fine segment around
  T_C. A choice that would leave fewer than 40 bins on a series keeps the default 2 K bins there
  and warns `--bin-segments 2:300:10 too coarse (30 bins < 40): kept the default 2 K bins; to
  coarsen use --bin-segments LO:HI:W with (HI-LO)/W >= 40`. To coarsen, choose (HI-LO)/W ≥ 40.
  The style file sets `tdep.bin_k`.
- Field loops: `--field-grid BMAX:STEP,...` (e.g. `2:0.1,9:0.5` = 0.1 T bins up to 2 T, 0.5 T
  above), symmetric in ±B, each branch averaged into the bins, never denser than the measured step:
  `field grid: the step 0.1 up to 2 is finer than the measured field step 0.225 there; raised to
  0.225`. If the raised grid reduces nothing, `no effect: --field-grid ...` follows. Kinds:
  `resistivity_mr`, `_mr_pct`, `_kohler`, `vsm_mh` and the Hall loop kinds.

- `--thin N` (N ≥ 2): every Nth marker of each data series; lines and fits keep every point.
- A binned or gridded figure says so in its caption (`points averaged in 2 K bins`,
  `points averaged in adaptive temperature bins`).

## Default look (GlobalStyle "roles")

Temperature dependences are open 5 pt circles averaged in 2 K bins (rules above); dense field loops
are a thin line; sparse field sweeps (fewer than `sparse_max_points` = 120 points) are open 4 pt
circles with a thin 0.5 line. Tune with `--style-file` keys `tdep` / `loop` / `sparse`
(`marker_fill`, `markers`, `marker_size`, `line`, `line_width`, `edge_width`, `bin_k`) or switch the
roles off with `{"style_roles": false}`. **`robust_view` is off by default**: every measured point
stays on the axis; opt in with `{"robust_view": true}` (style) or per plot.
`--style-preset project` (one named look besides `default`): Okabe-Ito colours with a legend for
≤ 7 curves (viridis + a colour bar above for more), no minor ticks, open markers, 0.8 lines, field
in T, the field grid `1:0.1,2:0.25,14:0.5` on MR and Kohler, whole-kelvin legend labels sorted by T;
a style-file value that differs from the default wins. `cryosweep options --json` → `presets.style.project`
lists the 22 keys it sets.

## Figure size (docs/export-contract.md, "Figure size")

By default (`custom`, canvas mode) the file is exactly `width_mm x height_mm` (90 x 70 mm) and the
axes get what is left. `--figure-preset NAME` (or style key `size_preset`) switches to panel mode:
every data panel is P (paper-1col/paper-2col/report 66 x 50 mm at 9 pt; slide 120 x 80 mm at
16 pt) and the canvas is derived — it grows for outside legends and twin axes up to the column
width (paper-1col 85 mm, paper-2col 170, report 160, slide 320). `vsm_mh` stacks its two panels in
paper-1col and sits in a row otherwise. A panel narrowed to fit the column is reported as
`figure size: vsm_chi_t: panel narrowed to 58 mm (P = 66 mm) to keep the 85 mm width`. Other style
keys: `size_mode` (`canvas`|`panel`), `panel_w_mm`, `panel_h_mm`, `max_width_mm`, `multi_panel`
(`auto`|`row`|`stack`), `insets` (bool), `inset_font_pt` (default max(font_pt-2, 7)). Tick labels
always use `font_family` and `tick_size` or `font_pt`. `--tight` crops to the drawn content and
overrides the exact size. `--dpi N` (PNG; default 300), `--format png,pdf,svg` (comma list, default png).
`--figure-preset` sizes the FIGURE; `--width-mm` is the SAMPLE width (resistivity geometry), not a
figure size.

## Which kind, which files

`--plot-kind KEY` (default: the probe's default kind; keys from `cryosweep plots`) or `--all`
(every kind → `<stem>_<kind>.<fmt>`; mutually exclusive with `--plot-kind`). A kind registered for
the probe that this file cannot draw is NOT an error: `data.plot` is null and a warning explains. A
kind NOT registered for the probe (a typo) is an error, exit 2. `plot --all` warns `plot kind
'<kind>' not drawn: <reason>` for every kind it skipped, and says so when the probe has no kinds at
all; on a gated file (exit 10) each kind reports `not drawn: no series selected ...`; `data.plots` lists only what was written. `--channel-label N=TEXT`
(repeatable) names bridge N in resistivity legends and the ρ(T) inset and heads a Hall legend,
never in exports/JSON (do not look for it in `data`); style-file form `channel_labels: {"2":
"name"}`, with `fit_color` beside it. Per-plot keys (`thin`, `axes_from_zero`, ...) also go in a
layout file's `spec`.

## Captions and text in the figure

MR loops, MR(T) and Kohler carry ONE short caption below the figure: mode (`even, mirrored`),
ρ(0) baseline (`ρ(0): rem. pair, interp.`), loop filter, split note, mirroring. The full wording is
in the PNG `Description` / PDF Subject / SVG `dc:description`. At small sizes the clauses are
shortened first; when every clause still does not fit one line, the caption wraps to two lines
with every clause at its shortest wording (broken between clauses, the layout makes room); only
when two lines cannot hold them are optional clauses dropped (the export metadata keeps the full
wording). The mode clause, the loop filter and the mirroring (when points were mirrored)
never are. A thinned binned figure adds `every Nth marker shown`. Fit/value blocks (Cp/T
γ/β/θ_D, Curie-Weiss, Arrhenius, ρ(T) values, entropy) hide with `--no-annotation`, together with
their window-sensitive spread lines, and nothing else moves; a decline line (`modified CW declined
(...)`, `fit declined`) stays, and Cp/T keeps a one-line flag (`γ unphysical · window-sensitive (see
JSON)`) while its fit is drawn. When a legend does not fit: a temperature family gets a T colour
bar, otherwise the caption says `key: see CSV`, with the warning `legend: N series do not fit beside
the plot; no legend drawn (the series are listed in the CSV)`.
A temperature family with more temperatures than the colour cycle always gets the T colour bar
(at any font). A key of at most three entries that names a fit model is never dropped: it goes
into a clear corner (long model label wrapped) or below the axes, and the fit block moves.
A short marker key (at most three marker entries, e.g. R_xy(+B) / R_xy(−B) / R_asym beside
a T colour bar) keeps any inside corner the earlier rule gave it; where that rule found none, it
goes below the axes if the plot keeps 75 % of its height and the key covers no labels; on a canvas
too small for that (about 50 x 37.5 mm, or larger at big fonts) it gives way to `key: see CSV` with the warning, as a short fit key does. A T colour bar is
never given up for it.
Viridis colouring (the default heat-capacity field colours, `colormap: "viridis"`) stops at
0.9 of the map, so no curve or open marker is drawn in its pale yellow end.
Hall R_H / n / μ vs T carry ±1σ bars (the σ each point publishes). When every bar is shorter
than its marker's radius on the finished figure, the key says `±1σ (smaller than markers)` (on a
small canvas `±1σ (< markers)`, or plain `±1σ` if even that would cost the key); if any bar shows,
it says `±1σ`. It also says plain `±1σ` when any plotted point has a zero, missing or degenerate σ
(flag `sigma_degenerate` / `sigma_zero_dof`): the short wording only covers measured σ. The σ values themselves are in the JSON / CSV.
The heat-capacity low-T fit block, on a small canvas, quotes each value once (a window-sensitive value
with its σ and window spread, then a closing `WINDOW-SENSITIVE · ± is σ (statistical), spread across
fit windows` line); where the plot would keep < 30 % of the height it shows the values and
`WINDOW-SENSITIVE (σ and window spread: see JSON)`, or only the `--no-annotation` one-liner — read the
numbers from the JSON then.
The colour bar is on the right unless the canvas is narrower than 22 em (70 mm at 9 pt), where
it goes on top; the font family never changes that side.

## Layout and style files

`--layout-file` is a PlotLayout `{"plots": [{"kind": "...", "spec": {...}}]}`: per-plot settings
under each entry's `"spec"` (PlotSpec). `--style-file` is a flat GlobalStyle (`font_pt`,
`legend_loc`, `field_unit: "Oe"|"T"`, role blocks `tdep`/`loop`/`sparse`, ...). Both are defined in
`cryosweep_core/plotting/spec.py`; every key, with target, type, choices and default, is in
`cryosweep options --json` (target `spec` = layout file, `style`/`style.tdep`/`role` = style file).
Layout-only spec keys: `xmin/xmax/ymin/ymax` (in the plotted units: `cp_over_t`'s x is T²),
`xscale/yscale`, `curves`, `fit_lines` (which fits; `[]` = none), `connect_lines`, `legend_loc`,
`grid`, `error_band`, `fit_window_shade`, `reference_lines`, `tc_marker`, `lowt_inset`, `fit_inset`,
`channel_markers`, `direction_arrows`, `robust_view`, `width_mm/height_mm`. Flag-reachable spec keys
(`fit_line`, `legend_on`, `annotation`, `title`, `thin`, MR knobs, ...) work in the file too.
`fit_inset: true` (default false, `resistivity_rho_t2` only) adds an inset of ρ vs T² over
[0, (1.3·T_fit,max)²]: the points in that range, the ρ = ρ₀ + βT² fit over its window and its
dotted extrapolation to T² = 0 (the intercept is ρ₀). A declined or absent fit draws no inset and
warns `fit_inset: no ρ = ρ₀ + βT² fit on this file; inset not drawn`; a canvas too small for the
inset text drops it with the note `fit inset omitted (...)` (where that note would squash the plot,
the figure is the fit_inset-off one) and the warning `fit_inset: inset omitted (...)`; every
`fit_inset:` warning is in `warnings[]`. `insets: false` wins.
`curves` lists series keys exactly as `cryosweep plots <file>` prints them per kind
(`b2:H:10.0:0`, `b2:H:10.0:0:even`, `b2:mrT`); `curves: []` selects NOTHING — data included — and the
kind reports `no series selected`.

Unknown keys (a typo, or a spec boolean at the wrong nesting level) are IGNORED with a warning in
`warnings[]` and on stderr, with a near miss when there is one: `--layout-file: unknown key(s)
ignored: plots[0].spec.fitline (did you mean fit_line?) — expected shape {...}`, `--style-file:
unknown key(s) ignored: font_size (did you mean font_pt?), tdep.bin (did you mean bin_k?)`. After supplying either
file, check `warnings[]` before claiming the figure has the requested feature.

## GUI

Each plot card has a "Figure options" group with the rows that act on its kind (same OPTIONS
registry as the CLI) and a global "Figure options: temperature bins (all plots)" group. A grey line
on the card says when a set option changed nothing. Compare mode (several files overlaid in one tab)
exists only in the GUI; it ignores the MR display knobs and says so on the card. The CLI draws one
file per call.
