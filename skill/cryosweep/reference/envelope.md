# Envelope, exit codes, remedies, capabilities

Linked from [SKILL.md](../SKILL.md).

## Commands (full detail)

| command | output |
|---|---|
| `cryosweep detect <file>` | `data: {probe, score}` — detected probe + score |
| `cryosweep analyze <file>` | full `Result` envelope (`fit` is an exact alias) |
| `cryosweep hall <file> --hall-channel N` | analyze with probe forced to `hall` (`hall-tdep` → `hall_tdep`) |
| `cryosweep export <file> --out stem` | analyze + write CSVs; `data.exported` maps name → path. Every dot in the stem is kept (`--out run_0.5T` → `run_0.5T.points.csv`). Export contract 1 (0.8.0, `docs/export-contract.md`): units in every header, `direction` = `up`/`down`/`both`/blank, `<stem>.meta.json → columns` maps each column to `{unit, json_key, old_name}`; `--legacy-names` writes the pre-0.8 headers (0.8.x only) |
| `cryosweep report <file>` | Markdown on stdout (NOT JSON); exit code still per status. Every probe has a body (acms: T_c and χ″ peaks; tto: RRR, κ_ph exponent, ZT; hall_tdep: one row per point), numbers carry σ (labelled `σ_stat` or `σ_inst`) and the window spread beside it, declined values print as their reason, and the report always ends with `## Warnings` and `## Gated outputs` (with the rerun flag) when the envelope has any |
| `cryosweep plot <file> --out stem` | analyze + render; `data.plot`/`data.plots` list the files |
| `cryosweep probes` / `fits` / `plots` / `observables` | with no file, all four print the SAME global registry dump `{probes, fits, plots, observables}`. With a file, the dump becomes file-aware: `plots` filters to the detected probe and each entry carries `available` (can THIS file draw it, with the flags supplied) plus top-level `probe`/`file` — use `cryosweep plots <file>` after a render refuses with `no series selected`. Each kind entry also lists `options` (the option names that act on that kind) and `curves` (the series keys a layout's `curves` list takes; `[]` when the kind is not available). Since 0.8.0 each `probes[]` entry lists its `observables` (measured columns read) and each `needs[]` entry its `units` and `required` (VSM `molar_mass`/`sample_mass` are `required: true`: without them the run is gated); each `observables[]` entry carries `units` (null = read from the column name, e.g. resistivity), `probes`, `description` |
| `cryosweep options [--kind KEY] [--json]` | every figure option (and the analysis flags that change figures): name, flag(s), target (`spec` = per plot in a layout file, `style`/`style.tdep`/`role` = style file, `config`, `save`), type, choices, default (+ `default_note`), kinds, tier, help; plus `presets`, `deprecated_values`, `targets`, `cli_not_options`. Without `--json`: a short table. Unknown `--kind`: error envelope, exit 2 |
| `cryosweep schema <name>` | JSON Schema; names: `result`, `fit`, `config`, `analyze:vsm`, `analyze:hc`, `analyze:resistivity`, `analyze:hall`, `analyze:hall_tdep`, `analyze:acms`, `analyze:tto`, `analyze:heatcapacity` (`analyze:hc` still works but is deprecated: a warning goes to stderr). `analyze:vsm` and `analyze:heatcapacity` declare `capabilities`; `analyze:vsm` declares `sample_inputs`. Bad/missing name → usage on stderr, exit 3 |
| `cryosweep run pipeline.json` | `{"steps": [{"command": "analyze", "file": "a.dat"}, ...]}` → `{"results": [...], "exit": <worst step>}` — worst by SEVERITY (error > gated > low_confidence > ok), NOT by numeric code. ONLY `detect`/`analyze` are legal step commands (step `options`: `molar_mass`, `mass_mg`, `unit_system`); any other command fails validation and ABORTS the whole pipeline (`results: []`, exit 2). To batch export/plot, loop the shell over `cryosweep export`/`plot` instead |

## Result envelope + exit codes (branch on BOTH)

Envelope keys: `{status, confidence, confidence_parts, data, diagnostics, warnings, gate, errors, provenance}`.

| status | exit | meaning | recovery |
|---|---|---|---|
| ok | 0 | usable result | — |
| gated | 10 | a required input is missing **or not a valid sample value** | each `gate[]` entry carries `need`, `reason`, `remedy.flag` + `remedy.example` — re-run with the flag. A non-positive `--thickness`, `--molar-mass`, `--mass-mg`, `--width-mm`, `--thickness-mm` or `--length-mm` (flag or `--config`) gates with `reason: "<input> must be > 0, got … [CLI: <flag>]"` and no analysis runs |
| low_confidence | 11 | result emitted, but read `warnings` before trusting it | `warnings[]` always says why (`confidence X below confidence_min Y: …`); e.g. CW window reaches below \|θ\| → inspect `cw_ladder` |
| error | 2 | bad/unreadable input or bad option | fix the file/args. Includes a non-positive `--temp-interval` or `--dpi`, and a `--plot-kind` not registered for the file's probe |

Exits 10/11 STILL print a full envelope — parse it, don't treat them as hard failures.
Even `error` prints an envelope (with `errors[]`), never a bare traceback. A usage error
(unknown command, bad flag value such as `--ahe-hc`) prints one JSON error envelope on stdout
and exits 2; `schema <unknown name>` exits 3. `run` prints `{results, exit, status, errors[],
error?}`, where `status` is the worst step status (`cryosweep schema run` documents it).
`warnings[]` also carries matplotlib layout problems and `overwrote N existing file(s)`.
Fit objects: `chi2_red` is always `null` (not computed); `covariance` is filled only by the
Curie-Weiss fits (an empty list elsewhere) and is `null` when the modified Curie-Weiss fit is
declined, the original matrix kept under `fit_modified.withheld.covariance`.
`export` on a gated file still exits 10 and writes the CSV files, but they hold headers/no
rows — supply the gate remedies to get data.

**Remedy shape (additive).** Every core gate's `remedy` is structured: `flag` and
`example` (the CLI form, unchanged), plus `cli_flag` (= `flag`), `label` (the GUI box name;
`field` is the same label, kept for older readers), `example_value` (the bare example
number) and, where it has one, `unit`. A capability that a user input can make applicable
(Hall `hall_coefficient` → thickness, `mobility` → longitudinal channel, ACMS
`molar_normalization`) carries the same structured `remedy`; an EMPTY capability remedy means
no input changes it. Free text that names a command ends in a `[CLI: …]` hint (e.g.
`… analyze it as Hall data [CLI: cryosweep hall <file> --hall-channel 2]`); the GUI drops the
hint and words the structured remedy itself, so it never shows a flag.

**Confidence that is a set value is labelled.** ACMS and thermal transport report a fixed
0.7, and resistivity without a clean power-law fit a fixed 0.7 (RRR or ρ ratio present) or
0.4 (neither). These are priors, not measurements: `confidence_parts.fixed_prior` carries the
value, and when it is what puts the status below `confidence_min` the warning says
`… it is a fixed prior of 0.7 (…), a set value rather than a measure derived from the data`.
ACMS/TTO status now honours `--confidence-min` like every other probe (it was always `ok`).

**Remedy examples are SYNTAX, not values.** `remedy.example` (e.g. `--molar-mass 200.0`)
shows how to spell the flag; the NUMBER must come from the actual sample (its formula
weight, measured mass, measured thickness). Plugging in the example number produces
quantitatively wrong physics (χ_mol and μ_eff scale with it) with no warning — the one
failure this tool exists to prevent. If you cannot obtain the real value, STOP AND ASK;
never substitute a plausible one.

## capabilities[]

Every probe's result carries `data.capabilities` (VSM and heat capacity since 0.8.0): a list of
`{name, applicable, reason}` (+ `remedy` where a user input can change it). VSM:
`molar_normalization` (the only one on a gated run), `curie_weiss_fit`,
`modified_curie_weiss_fit`, `mh_loops`, `mt_blocks`. Heat capacity: `lowt_fit`,
`debye_theta_D`, `full_fit`, `entropy`, `multi_field`. `applicable: false` covers both "input missing" (e.g. hall
`mobility` without a longitudinal channel) and recognized-but-not-yet-implemented analyses
(e.g. tto `callaway_fit`). Never assume an analysis ran — read this list.
