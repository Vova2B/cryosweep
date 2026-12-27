# Hall: branch-resolved anomalous Hall (`--ahe-branch`)

Linked from [SKILL.md](../SKILL.md) and [hall.md](hall.md).

Off by default. Stage B's antisymmetrization averages the up and down branches — right for a
non-magnetic sample, wrong for a ferromagnet, where Stage B's `R_H` is then a line through
the anomalous step and **not R₀**. Turn it on for a hysteretic/ferromagnetic sample:

`cryosweep hall <file> --hall-channel 1 --thickness 0.1 --ahe-branch --ahe-hc 150:0.1,100:0.95`

- `--ahe-hc T:HC,...`: |H_c| (tesla) per temperature, ideally from M(H) of the same sample.
  Without it H_c is detected from the raw down sweep (never a virgin sweep): the steepest departure from the
  background gradient that also changes level at ≥ 5σ, so a single outlier is not a switch
  (`hc_source` says which; `hc_detected_T` is always reported). `hc_not_detected` when there
  is no clear switch. A supplied H_c that disagrees with the detected switch by > 0.3 T is
  flagged and its step withheld.
- Settings that do nothing produce a run-level warning instead of passing silently: any
  `--ahe-*` flag without `--ahe-branch`, an `--ahe-hc` temperature no analysed loop
  matches, and AHE settings on `hall-tdep`.
- The fit/drift window is |B| ≥ `fit_window_min_T` = max(`--ahe-bmin` [1.0], H_c +
  `--ahe-hc-margin` [0.5]). The fit is re-run with that edge raised by 0.5–2 T (`fit_ladder`):
  quote `rho_ahe_spread_ohm_m` / `R0_spread` beside σ, never merged with it.
- `--no-ahe-drift` skips linear time-drift removal (needs a `Time Stamp` column and each
  field side visited twice); `--ahe-keep-first` keeps the settling first reading.
- Read `data.points[].ahe` — **two estimators, quote both, never average them**:
  `rho_ahe_ohm_m` (high-field fit, assumes saturation) and `rho_ahe_step_ohm_m` (half the
  jump of ρ_down across −H_c, no saturation assumption; more robust at low T), each with
  its `*_sigma`. `rho_ahe_step_scan_ohm_m` is the largest step found by scanning every
  trial reversal field, reported only at ≥ 5σ — a diagnostic that needs no H_c, **not a
  bound** (a broad switch is under-read). Also `R0` (m³/C), drift k/σ, `down` (ρ_down
  arrays, `virgin_derived`, `coercive_field_T` ± `coercive_field_sigma_T`, `remanence_ohm`
  ± `remanence_sigma_ohm`; both only where a step is seen at ≥ 5σ). Only the down branch is
  reported: the up curve is its exact mirror, so there is no "branch agreement" to check.
- Ω-level twins (`R0_slope_ohm_per_T`, `R_ahe_ohm`, `R_ahe_step_ohm`) exist without a
  thickness; the SI values need it (gated like R_H). Export: `<stem>.hall_ahe.csv`,
  `<stem>.hall_ahe_ladder.csv` (the rungs behind the spread) and `<stem>.hall_ahe_down.csv`
  (the ρ_down curve with `virgin_derived`).
- `capabilities[anomalous_hall]` is `applicable: true` only when a ρ_AHE was published; its
  reason states the saturation assumption. Off, it stays `false` (needs M(H)).
- A run-level warning says Stage B R_H is not R₀ wherever a step resolved: use `ahe.R0`.

| `ahe.flags` / `ahe.down.flags` | meaning |
|---|---|
| `rho_ahe_unresolved` / `r0_unresolved` / `step_unresolved` | σ ≥ \|value\|: that value is `null` |
| `rho_ahe_sigma_degenerate` / `r0_sigma_degenerate` / `step_sigma_degenerate` | exact input: the value IS published, but its σ is float noise, not an uncertainty (a run warning says so). A σ that is missing or non-finite carries the same flag but the value is `null` |
| `step_no_hc` / `step_window_empty` | no H_c to evaluate the step at / fewer than 2 readings in a window — the scan may still report |
| `step_background_not_ordinary_hall` | the step windows' local slope disagrees with the fitted R₀ enough to move the step > 5 %: a switch broader than the windows, or curvature. Step withheld |
| `step_background_unchecked` | R₀ unresolved, so the step's background could not be checked against it |
| `step_scan_not_significant` | no trial reversal field gave a step at ≥ 5σ: scan `null` |
| `multiple_loops_pooled` | two sweeps of one direction cover the same field interval at this temperature (a repeat run, or an aborted sweep and a restart): declined, every value `null`. Split the file per run |
| `step_window_virgin_derived` | a step window would rest on the virgin curve below H_c (virgin sequence, H_c ≳ 0.2 T): step withheld; use the fit, or measure a full loop |
| `hc_not_detected` | no clear switch on the down sweep and no `--ahe-hc`: window = `--ahe-bmin` |
| `hc_config_disagrees_with_switch` / `step_hc_disagrees` | the supplied H_c is > 0.3 T from the switch the data show (`hc_detected_T`): step withheld; check the H_c table |
| `up_branch_includes_virgin` / `down_branch_includes_virgin` | that branch came from the virgin 0 → ±B_max sweep (usual PPMS sequence); virgin readings below H_c + margin are kept out of the fit |
| `coercive_field_virgin_derived` / `coercive_field_unbracketed` / `remanence_virgin_derived` | that number would rest on a virgin reading or on interpolation across a data gap: withheld (`null`). Measure a full ±B_max loop to get B_c |
| `coercive_field_no_significant_step` / `remanence_no_significant_step` | neither the fit nor the step sees a reversal at ≥ 5σ: no coercive field or remanence |
| `coercive_field_positive` | the down branch's crossing lies at B ≥ 0, which is not a reversal: withheld |
| `rho_ahe_no_switch` | no switch was detected on the down sweep and no `--ahe-hc` was supplied, so the high-field intercept is curvature (a magnetisation still growing with B), not an anomalous step: ρ_AHE and every ladder rung are declined (`null`), and the raw numbers are kept under `ahe.withheld`. Supply `--ahe-hc` from M(H) of the same sample to assert the switch and override |
| `drift_sigma_degenerate` | exact input: the drift slope's σ is float noise. The drift is still subtracted, but do not quote its σ as an uncertainty |
| `coercive_field_unresolved` / `remanence_unresolved` / `*_sigma_degenerate` | σ ≥ \|value\|, or no usable noise estimate: withheld |
| `no_zero_crossing` / `remanence_out_of_range` | ρ_down never changes sign / the paired curve does not reach B = 0 |
| `drift_no_time_column` / `drift_not_estimable` / `drift_unresolved` | drift removal did not run / could not be fitted / σ_k ≥ \|k\| (still applied) |
| `no_paired_branches` | the loop at this T lacks one sweep direction |
| `fit_too_few_points` | < 4 points at \|B\| ≥ `fit_window_min_T`, or only one field sign |
| `rho_ahe_window_sensitive` / `r0_window_sensitive` | raising the fit window's lower edge moves the value by more than max(3σ, 5 %): M not saturated or the high-field part not linear. The value stays published; quote the spread with it, or prefer the step |
| `fit_ladder_incomplete` / `fit_ladder_thin` | fewer than two / exactly two fit-window rungs resolved: no spread / a spread over a narrow range |

Plots and report (only when `--ahe-branch` ran; otherwise the kinds have no series):
`--plot-kind hall_ahe_loop` draws ρ_down(B) per temperature (Ω, virgin-derived readings
hollow) with the published fit over its window and the coercive field dotted;
`hall_ahe_t` the fit and the step vs T, each with its own σ (µΩ·cm with a thickness, else
R_AHE in Ω; the scan is curve `scan`, off by default); `hall_ahe_hc_t` the coercive field,
the detected switch and (curve `hc_used`, off) the H_c used. `report` gains an
"Anomalous Hall (branch-resolved)" table and a `json.ahe` list: σ and the window spread in
separate columns, a withheld value printed as `declined (<flags>)`. In the GUI the Hall
tab has an "Anomalous Hall (branch-resolved)" group with the same settings; nothing in it
reaches the analysis until "Pair branches" is ticked.
