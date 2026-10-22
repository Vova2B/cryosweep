# Physics reference — cryosweep

The models, fitted quantities and detection criteria this program implements, probe by probe.
Numbers quoted as measured come from real measurement files that are not distributed with the
source; the physics is reproducible from the formulas here.

### Magnetization (VSM)

- **Magnetic susceptibility**: χ = M/H (moment per unit field)
- **Inverse susceptibility**: 1/χ — linear in T for Curie-Weiss behavior
- **Curie-Weiss law**: 1/χ = (T − θ) / C
  - C = Curie constant
  - θ = Weiss temperature (positive = ferromagnetic, negative = antiferromagnetic)
- **Effective moment**: μ_eff = 2.827√C (CGS) or μ_eff = 797.8√C (SI)
- **Units**: CGS (emu, Oe) ↔ SI (A/m, T). App supports both with conversion.
- **Modified Curie-Weiss**: χ = χ₀ + C/(T − θ), i.e. 1/χ = (T − θ) / (χ₀(T − θ) + C), with
  θ < T_min of the fitted points and C > 0. Fitted on χ / median|χ| and rescaled, so the result
  does not depend on the unit system (SI χ is ~10⁻⁵ of CGS χ, and an unscaled fit left χ₀ at its
  starting value in SI).
- **Fit window vs drawn curve**: `vsm.cw_fit_min_k`/`cw_fit_max_k` bound the points the
  Curie-Weiss fit (and its window ladder) is judged on, `vsm.cw_mod_fit_min_k`/`cw_mod_fit_max_k`
  those of the modified fit. The curve each fit implies is drawn and exported from **1/χ = 0 at
  T = θ** (the model's own zero, written as exactly 0) up to the highest data temperature, or
  `vsm.cw_curve_max_k`, as one line; `fit_range` and `in_fit_window` say which part was fitted.
  The extension is declined — the curve is the window only, clipped to 1/χ > 0 — where it would
  draw something the model does not say:
  - Curie-Weiss with C ≤ 0, or θ ≥ the window's T_min (the line is ≤ 0 on fitted points);
  - modified CW with χ₀ < 0 has a pole where χ₀(T − θ) + C = 0, at **T\* = θ − C/χ₀ > θ**, and
    1/χ is negative beyond it. The curve stops short of T\* (it is truncated analytically, never
    sampled across the pole); when T\* lies inside the window the extension is declined;
  - modified CW with θ < −T_max of its window: T ≫ |θ| is never reached, so no Curie-Weiss regime
    is observed. The fit is flagged `theta_out_of_range`; its parameters are kept, flagged, and
    its curve is drawn over the window only (measured on one real file with no window:
    θ_mod ≈ −2.5×10⁵ K at r² < 0).
  The plain Curie-Weiss fit is held to the same rules: C ≤ 0, θ ≥ T_min of the window, or
  θ < −T_max of it become a quality flag (`C_nonpositive`, `theta_in_window`,
  `theta_out_of_range`) and the result is `low_confidence`; μ_eff = k√C is null for C ≤ 0.
- **Modified-fit parameters that are not measurements are declined**: a parameter pinned at a
  fit bound (C at its positive lower bound — on χ/median|χ|, within three decades of 10⁻¹²; θ
  at its upper bound T_min) or with σ ≥ |value| (also σ = 0, a degenerate covariance) is
  reported null / blank with `<param>_at_bound` or `<param>_unresolved`; μ_eff goes with C.
  Without θ or C there is no prediction, so no curve; an unresolved χ₀ alone (typical when the
  data have no measurable χ₀) leaves the curve, which is the fit's own prediction.
- **Window ladder inside a window**: the ladder runs on the windowed points, a rung whose cutoff
  is at or below the window's T_min is skipped (it would refit the same points), and one
  surviving rung already gives a spread (primary + rung). A window that leaves no rung reports
  no spread. Without a user window the ladder is unchanged (no skip; spread from ≥ 2 rungs).
- **MPMS bare-CSV format:** MPMS M(T) files are a bare CSV (column header on line 0, no QD `[Header]`/`[Data]`/`BYAPP` blocks). The loader recognizes "no `[Header]` and no `[Data]`" as a bare CSV and reads from line 0 (vs the QD `[Data]`-marker path). Detection has no app token, so the VSM detector uses a strong column fingerprint (`Long Moment (emu)` + `Long Scan Std Dev`). Columns `Field (Oe)`/`Long Moment (emu)` canonicalize to field/moment. The file carries no MOLWGHT/MASS, so molar mass + sample mass must be supplied (`--molar-mass`/`--mass-mg`, GUI, or pipeline options → patched onto the header); without them the analyzer returns `status="gated"`.
- **Multi-field M(T) and which ramp is THE Curie-Weiss fit** (2026-08-30): a multi-field M(T) is several temperature ramps at different held fields run back to back. The rolling-activity labeller gives them one label and the span-dominance guard then rejects the merged block (measured: temperature span 1192 vs field span 790, ratio 1.51 < the required 5.0), so the whole sweep was discarded. `find_blocks` now attempts a **recovery pass** on any block the guard rejects: split it on the plateaus of the confounding (runner-up by span) axis and keep the pieces that pass the same guard, which isolates one held field per block. Recovery only ever examines already-rejected blocks — but note it is NOT behaviour-neutral, because a file whose `find_blocks` was previously EMPTY now gets blocks, which suppresses `segment_sweeps`' whole-frame fallback. Multi-field files therefore need a rule for **which** ramp is the reported CW fit, and neither point count nor field alone is defensible: on a real file the 40 kOe ramp beat the 500 Oe ramp by ONE point and silently moved θ, while the lowest-field (100 Oe) ramps on another real file span only 2–50 K and fit to θ = −216 K at r² = 0.87 against −30 K at r² = 0.99 for the full-range ramps. The rule is therefore **two-stage**: keep only ramps covering ≥50 % of the file's temperature range (a CW fit over a truncated window is not a CW fit), then take the **lowest |field|** among them (CW wants low-field linear response; 10 T is not), size breaking ties. Single-field files have one candidate class and are unchanged.
- **Multi-field M(T): one physical field, one curve** (2026-08-31): a held-field label is decided ACROSS blocks, not per block. `setpoint_key` bins to the nearest integer regardless of magnitude, so on a real file two blocks of the SAME 40 kOe ramp (masked medians 40000.8870 and 39999.5860 — 3 parts in 10⁵ apart) were labelled `40001` and `40000` and drawn as two M(T) curves. `cluster_field_setpoints` (`cryosweep_core/grouping.py`) single-link-clusters the medians actually present — no bin edges to straddle — then labels each cluster with `setpoint_key(cluster median)`: cluster to GROUP, round to LABEL, so legends and CSV cells keep round numbers instead of `499.9 Oe`. `setpoint_key` itself is unchanged (temperature setpoints ride on it). The `t_blocks` ramp split also uses `min_len=5` at this call site (module default 3 untouched): a 3-point "warming" run inside a 116-point cooling ramp at 294.8–300.0 K is a noise turnaround, not a measurement. Measured effect: the gate file goes 7 blocks / 4 labels / 1 fragment → **5 blocks / 3 labels / 0 fragments**; a second real file 23 → 11 blocks; the MPMS oracle file is unchanged. Both defects PRE-DATE the multi-field recovery — they were computed and then discarded by the "no temperature sweep found" early return, so they were invisible rather than absent. **Not fixed by this, and not caused by it:** on that file one 40 kOe branch has χ crossing zero 18 times above 200 K (χ_min = −1.08×10⁻⁵), so 1/χ swings between −1.0×10⁶ and +1.4×10⁶ and the 1/χ panel shows vertical stripes. That is a reciprocal-of-near-zero rendering issue, independent of segmentation, and was initially misattributed to the fragments.
- **1/χ display guard** (2026-08-31): 1/χ is the reciprocal of a measured quantity, so wherever χ passes through zero the inverse diverges and a handful of noise points set the whole axis. Measured on the real multi-field file: one 40 kOe branch has χ crossing zero **18 times above 200 K** (χ_min = −1.08×10⁻⁵, ~10⁻⁶ of the sample's typical χ) and 1/χ swings between −1.0×10⁶ and +1.4×10⁶, drawing vertical stripes across the panel and flattening every real curve onto the axis. The `inverse_chi` and `vsm_chi_t` series therefore blank 1/χ wherever |χ| < 10⁻³ × median(|χ|) **over the whole file** — the file, not the block, because the offending block is *mostly* near-zero χ so its own median is already tiny and a per-block rule never fires. **Display only:** `data['inv_chi']` and the CSV still carry every raw value, and the Curie-Weiss fit is unaffected. The threshold is deliberately loose and is NOT finely tuned — the measured drop count is identical for any rel from 10⁻⁴ to 10⁻² (73 of 731 points on the affected file, **0** on both other real VSM files, so their gallery figures stay byte-identical); a test pins that insensitivity, because if it ever becomes sensitive the noise/signal separation has narrowed and the rule needs rethinking rather than retuning.
- **Re-mounts and repeated sessions** (0.8.0-dev): no M(H) loop or M(T) block spans a time gap longer than `StabilityCfg.max_gap_s` (see "Time gaps and loop instances" under Hall Effect). Without it, an M(H) branch interrupted by a re-mount would be joined to the rows measured after it. Each loop carries `t_start_h`, so repeated loops at one temperature are told apart by when they were measured; a warning names the gaps.
- **Curie-Weiss window ladder** (uncertainty honesty, 2026-08-10): the CW fit is repeated on T≥{25, 50, 100, 150, 200} K rungs (≥10 pts each; a rung is skipped unless its cutoff sits >20 K below T_max, and a rung that selects the same points as the full fit or a lower rung is dropped — it is not a different window); `cw_ladder` carries per-rung θ/μ_eff/σ/r²/n, and `theta_spread_k`/`mu_eff_spread` = max−min across rungs **plus the full fit** (the full fit's displacement from the rungs is the signal). Fewer than two distinct rungs ⇒ both spreads are `null`, never 0.0, and the fit carries `ladder_incomplete`: on a file measured only at 250–320 K every fixed rung used to select the full data set, giving five identical rungs and a spread of exactly 0.0 that read as "window-stable" while an independent T_min scan can move θ substantially. Spread > max(3σ_θ of the full fit, 2 K floor) ⇒ `window_sensitive` quality flag, which also halves the reported confidence. **The spread is window sensitivity, not an error bar** — it is never written with `±`. The **reported θ does not move**: the headline, the plot annotation and every exported number stay the full-window fit's θ; the ladder is context, not a re-window. GUI: `θ = −50.3 K (full-window fit — REPORTED) — WINDOW-SENSITIVE: θ(full→200 K) = −50.3→−37.5; T≥25 K rung gives −42.2; spread 12.7 K; σ_stat 0.99 K (fit scatter only, not the uncertainty on θ)`. `fit_params.csv` appends `sigma_kind` (`fit_scatter_stat` vs `window_spread`) and `flags` columns, and names the spread rows `theta_window_spread_not_an_error_bar`. Measured on the real MPMS file: θ_full = −50.267 ± 0.989 while every rung sits at −42.2 … −37.5, spread 12.72 K ≈ 13× the statistical σ, with r² ≥ 0.9965 at every rung — **r² cannot warn you**. A low-T-dominated fit whose rungs drift monotonically also warns that the low-T rows are likely outside the paramagnetic regime.

### AC Susceptibility (ACMS)

- **Format:** `BYAPP,ACMS` files carry in-phase M′ and out-of-phase M″ moments per (frequency, AC-amplitude, DC-field) group; `M'`/`M''`/`Frequency (Hz)`/`Amplitude (Oe)` canonicalize to moment_prime/moment_dprime/frequency/amplitude. A net-new relative-tolerance 1-D grouper segments curves by frequency, amplitude, and field; each ramp is split into warming/cooling direction segments.
- **AC susceptibility**: χ′ = M′/H_ac, χ″ = M″/H_ac (emu/Oe), where H_ac = AC drive amplitude (Oe). χ′ = dispersive (screening / in-phase) component; χ″ = dissipative (loss / out-of-phase) component.
- **Molar susceptibility**: χ_mol = χ · M_mol / (m·10⁻³), with M_mol molar mass (g/mol) and m sample mass (mg). Capability-gated (`molar_normalization`) on both being supplied (`--molar-mass`/`--mass-mg`, GUI, or header); absent → `chi_prime_molar = None`, capability `False`.
- **Superconducting screening** (per curve, capability-gated): a diamagnetic χ′ step from the low-T side. Criteria — (a) drop ≥ 10σ of the high-T plateau noise, (b) diamagnetic low-T level χ′_low < 0, (c) tilt guard: low-T level must lie ≥3σ below the extrapolated high-T baseline trend (OLS line fit over the top-20%-of-T window, extrapolated down to the low-T location) — else it is drift, not a step (replaces the old full-curve-σ rule, which false-declined transitions centered in the T window). Reports `tc_onset_k`/`tc_mid_k` from χ′ crossings (mid = 50% of the drop), corroborated by a χ″ peak inside the transition window; `low_confidence` when the plateau is short/noisy → dotted Tc marker. Null result → `sc_transition = None`.
- **χ″ peak** (per curve, capability-gated): generic OLS baseline + MAD residual prominence — a peak is reported when residual prominence ≥ 5σ (scipy-free). Freezing/blocking temperature T_f = peak position; markers drawn per curve. Featureless → `chi_dprime_peaks = []`.
- **Robustness / null result:** a featureless single-frequency file (e.g. a real single-frequency He-3 file) declines both detectors — `sc_transition = None`, `chi_dprime_peaks = []` — and reads flat/clean; only `ac_susceptibility` is applicable.
- **Recognized-but-deferred** (not yet fitted): frequency-dependent freezing T_f(ω) → spin-glass relaxation — Mydosh parameter, Arrhenius/Vogel–Fulcher fits, critical slowing down, and Cole–Cole (χ′ vs χ″ arc) analysis.

### Thermal Transport (TTO)

- **Format:** `BYAPP,THERMAL_TRANSPORT` files carry four instrument-computed quantities per row — Conductivity (W/K-m), Seebeck Coef. (µV/K), Resistivity (Ohm-m) and Figure of Merit ZT, each with a Std.Dev. column. `Conductivity (W/K-m)`/`Seebeck Coef.`/`Resistivity (Ohm-m)`/`Figure of Merit ZT` canonicalize to kappa/seebeck/rho_tto/zt; `Sample Temp. (K)` was added to the temperature variants for this probe. `Resistivity (<unit>)` is read in the unit its label names (Ω·m, Ω·cm, … — the same `rho_factor` table as the resistivity probe) and carried in Ω·m; `Resist Std.Dev.` takes the unit of the column beside it; an unrecognised unit leaves ρ unmapped (reported absent, as on `tto_norho`). TTO has no R + geometry fallback. Detection is a `BYAPP` token plus a raw-name fingerprint (the detector compares RAW lower-cased column names, never `_norm` output).
- **No user inputs** (`needs = ()`): sample geometry (lead separation, cross-section, emissivity) rides in the header INFO block, so κ and ρ are already absolute.
- **κ** = thermal conductivity (W·K⁻¹·m⁻¹), instrument-computed from heater power, ΔT and geometry. **S** = Seebeck coefficient (µV/K). **ZT** = S²T/(ρκ) — the instrument column is reported as measured, not recomputed (verified self-consistent on the real file to 4 digits).
- **Wiedemann-Franz:** κ_e = L₀T/ρ with L₀ = 2.443×10⁻⁸ W·Ω·K⁻² (Sommerfeld value); κ_ph = κ − κ_e. **Lorenz ratio** L/L₀ = κρ/(L₀T): ≈ 1 elastic/electron-dominated, > 1 phonon contribution, < 1 inelastic scattering (κ_ph then negative — reported as computed, never clipped).
- **Power factor** PF = S²/ρ (W·K⁻²·m⁻¹; S converted µV→V).
- **κ_ph power law** (capability `kappa_ph_power_fit`): κ_ph = B·Tⁿ fitted with a free exponent on the **primary ≤10 K window** (highest r², and a Tⁿ phonon power law is a low-T asymptotic concept), reported with **three** numbers, never the statistical σ alone: `n ± σ_n` (statistical), `n_spread` = max−min of n over a 10/15/20/30 K **window ladder**, and `n_loglog` from a log-log OLS on the *same* primary window with `n_method_delta = |n − n_loglog|`. On the gate file the window moves n by **0.71** (2.0266 → 1.3145) and the method by **0.019**, against σ_n = 0.0062 — and r² is ≥ 0.99 at every rung, so r² cannot warn you. `window_sensitive` fires when `n_spread > max(3σ_n, 0.05)`; the **absolute 0.05 floor is load-bearing** (without it the rule collapses to convergence noise on exact synthetic data). **On real files this flag is EXPECTED to fire — its absence is the informative case.** `n_spread` is `None`, never `0.0`, when fewer than two rungs fitted (`ladder_incomplete`). The curve fitted is the one with the most finite κ_ph > 0 points below 10 K (zero-field breaks ties), not the widest zero-field ramp. Gate file: n = 2.0266 ± 0.0062, B = 3.5341e-3, r² = 0.99927, 163 pts. **The fit DECLINES rather than reporting a number** when the exponent pins at a search bound (`n_at_bound`, bounds [0.5, 6.0]), when the window holds a single distinct T (`degenerate_window`), or when r² ≤ 0 (the power law fits worse than a constant) — a bound is not a measurement, and a flat κ_ph below 10 K (normal wherever κ_e dominates) otherwise returns n = 0.5 with `n_spread` ≈ 1e-16, i.e. reads as a *perfectly window-stable* exponent. The capability then carries the specific reason and its numbers, and every κ_ph CSV cell is blank. `kappa_e_dominant` and `window_sensitive` do NOT decline — they describe a real fit and are spelled out verbatim in the GUI row's `flags:` clause and the CSV's `kappa_ph_flags`. The deferred `boundary_scattering_fit` stub is **distinct** — it names a specific n = 3 claim this free-n fit deliberately does not make.
- **Integrity signals (always on, independent of any plot toggle):**
  - **Thermal-gradient warning** — |ΔT|/T > 5 % on any kept row (raw `Delta Temp. (K)` column, absolute value: the ΔT sign is a wiring convention). κ there is averaged over a wide T window. Gate file: 20 of 976 rows, max 11.72 % at 2.025 K. An absent column and an all-empty column behave identically (no warning, no error).
  - **Seebeck low-T sign-oscillation warning** — ≥ 5 sign changes in S between consecutive finite points below 20 K, packed into a window narrower than 5 K. The trigger is **density**, not count. Gate file: 11 changes in 10.186–11.910 K. It makes **no claim about noise**: `seebeck_std` is the instrument's repeat-scatter on one measurement, and every bracketing point on the gate file is 11.4–45.5σ from zero, so these crossings are **real structure**.
  - **`rrr_std`** — σ propagated from `rho_std` through the median-of-5 endpoints: `σ_endpoint = 1.2533·median(σ_point)/√k` (the √(π/2) is the median's efficiency penalty), then `σ_RRR = RRR·√((σ_hi/ρ_hi)² + (σ_lo/ρ_lo)²)`. Gate file: RRR = 1.4555 ± 0.01742. When the ±1σ band straddles a 1.02/0.98 classification threshold, `classification` becomes `"unknown"` **and** a `classification_uncertain` warning is emitted — that warning is the disambiguator from `_classify`'s own "invalid endpoints" `"unknown"`.
  - **`zt_peak_std`** — the `zt_std` at the peak row, tracked in `_zt_peak`'s own loop (ties keep the FIRST maximum, so it is not recoverable afterwards). Gate file: 1.59828e-5 on a 3.92322e-4 peak (4.07 %).
- **Error bands (opt-in):** `PlotSpec.error_band` (default **False**, so every existing render stays byte-identical) draws a ±1σ `fill_between` band — `alpha=0.20`, `zorder=1.5`, `gid="errband"` — on `tto_kappa_t`, `tto_seebeck_t`, `tto_zt_t` and all three `tto_summary_t` panels. `tto_wf_t` and `tto_lorenz_t` carry none: their quantities are derived and uncertainty propagation through them is deferred. On the stacked headline the ρ-panel band is drawn **after** `_rho_axis_autoscale`, at `yscale = 100·factor`, because that helper rescales `ax.lines` only and a `PolyCollection` would silently be 10⁶× too small. Exposed in the GUI as an "Error band" checkbox on those four kinds.
- **`tto_lorenz_t` plot kind** — L/L₀ vs T with a hard reference line at the Sommerfeld value 1.0. Gate file span 1.874–7.786.
- **RRR** = ρ(T_high)/ρ(T_low) on the widest zero-field (|H| < 50 Oe) ramp, endpoints = median of the 5 physical points nearest each T-extreme — the same convention as the resistivity probe, modulo one documented divergence: TTO ρ is instrument-computed and sentinel-free, so the local endpoint mask is `isfinite & > 0` only (no sentinel guard, no MAD exclusion). Classification thresholds 1.02/0.98 → metallic/insulating/non_monotonic/unknown.
- **Rows carrying a non-zero `Error (code)`** are KEPT (their values are physically continuous), counted into `n_error_rows` and surfaced as a warning — never silently dropped. Rows with κ ≤ 0 ARE dropped (unphysical sentinel) with a counted warning.
- **Real-file behaviour** (measured on a real thermal-transport file, not distributed with the source): one 976-point cooling curve at 0.077 Oe, 6 error rows kept; RRR = 1.4556 → `metallic` (note the raw-extrema ratio 1.476 is NOT the reported value — the 5-point median endpoints are); **L/L₀ is non-monotonic — 1.874 at the LOWEST T (2.03 K) → peak 7.786 at 27.8 K → 2.108 at 301.4 K**, i.e. its minimum sits at the bottom of the range, it does not fall monotonically from 7.8, and it **never reaches 1** anywhere on this file (so 1.87 is *not* "near-Sommerfeld" — the elastic/WF regime is simply not attained even at 2 K). The 27.8 K peak does **not** track a κ maximum (κ peaks at 284.6 K, κ_ph at 155.9 K): this is a heavily disordered alloy (RRR = 1.48) whose ρ rises only ×1.48 across the whole range (2.519e-6 → 3.720e-6 Ω·m), so L/L₀ = κρ/(L₀T) ≈ **κ/T** up to that slow drift: κ/T peaks at 22.72 K and the residual ρ(T) rise carries the L/L₀ maximum out to 27.8 K. (κ_ph/T peaks at the same 22.72 K, so quoting the phonon term instead of κ/T would wrongly suggest it is doing the work.) Phonon-dominated throughout; κ_ph never negative here. ZT **rises monotonically to 3.923×10⁻⁴ at the highest measured T (301.37 K) — no interior maximum in range**; PF at T_high 4.645×10⁻⁶ W·K⁻²·m⁻¹.
- **ZT "peak" honesty flag:** `summary.zt_peak`/`zt_peak_t_k` are the max valid ZT across all curves and its T. When that maximum sits at either end of the measured T range (the sweep simply stopped, as on the gate file) `summary.zt_peak_at_edge` is `True`, the CSV carries a `zt_peak_at_edge` column and the GUI row reads "ZT peak (at T range edge)" — a boundary maximum is not an observed peak.
- **Recognized-but-deferred** (reported in `capabilities[]`, not yet fitted): Callaway phonon model, the boundary-scattering **n = 3 hypothesis test** (distinct from the free-n fit above), diffusive S/T analysis, κ(H) field sweeps; also magnon thermal transport, PF/ZT optimization plots, radiation-loss corrections (the instrument already applies its own), uncertainty **propagation** through the derived quantities (κ_e, κ_ph, L/L₀, PF) and therefore bands on `tto_wf_t`/`tto_lorenz_t`, a `power_factor` plot kind, and any cross-probe uncertainty refactor. **Method sensitivity of the κ_ph exponent is NOT deferred** — two methods are reported (`curve_fit` and log-log) and takes neither as authority; what stays deferred is σ-weighted / robust (Huber) variants and any attempt to pick a "best" method.

### Resistivity

- **Resistivity from geometry**: ρ = R × (A / L)
  - R = measured resistance (Ω)
  - A = cross-sectional area = width × thickness (cm²)
  - L = length between contacts (cm)
- **Field dependence**: R(H) at fixed temperatures
- **Temperature dependence**: R(T) at fixed fields
- **3 channels**: Bridge 1, 2, 3 — independent resistance measurements

**Analysis quantities (capability-gated by present data):**
- **AC Transport (ACT) option:** the `BYAPP,ACTRANSPORT` format is detected as the same `resistivity` probe (multi-token detector). Its resistivity lives in `Res. chN (ohm-cm)` (channels ch1/ch2), already in Ω·cm, so the instrument-column path uses ×1 — vs the QD Resistivity option's `Bridge N Resistivity (Ohm-m)` which uses ×100. The conversion is unit-aware (`Ohm-m`→×100, `Ohm-cm`→×1).
- **ρ source** (one rule for the resistivity probe and both Hall analyzers' ρ_xx): **ρ = R·A/L**, R from `Bridge N Resistance (Ohms)`, A the current-carrying cross-section (`--area-mm2`, or `--width-mm` × `--thickness-mm`; contradictory values are rejected), L the voltage-contact distance (`--length-mm`); `RunConfig.geometry`, mm / mm². Precedence:
  1. **complete user geometry** + a resistance column → ρ = R·A/L, `rho_source: "geometry"` (Hall: `rho_xx_source`), flag `rho_from_resistance_and_geometry`, the geometry echoed in `geometry` (Hall: `rho_xx_geometry`). It wins over the instrument column because that column is R × the *header's* geometry, which is often unset (Cross Section = Length = 1, below) and then scale-arbitrary. Where a recognised column also exists, `rho_column_consistency` = median(ρ_column / (R·A/L)) is reported and flagged `rho_column_geometry_mismatch` (with a warning) beyond ±3 % (`RHO_CONSISTENCY_TOL`): the instrument derives its column from the same R (ratio constant to 10⁻¹²), so a disagreement is a wrong geometry or a wrong header unit, never noise.
  2. else the instrument `Bridge N Resistivity (<unit>)` column × f(unit) (below).
  3. else, when a resistance column carries data: **gated**, `gate[].need = "sample_geometry"`, naming the flags (`--area-mm2 0.25 --length-mm 1.5`). Hall: mobility declines with the existing `rho_xx_unit_unrecognized` / `rho_xx_channel_missing` reasons, whose text names the same flags. A geometry is never guessed, and the header's `SampleN Cross Section` / `Length` are not used as an input (they are what the instrument column already carries).

  Units: the QD header's `SampleN Cross Section` / `Length` are mm² / mm — ρ_column/R equals the header's A/L (to rounding). Hall's `--thickness` (R_H = slope × d, ρ_xy = R_xy·d) is a separate input — the extent along B — and is not taken from, nor replaced by, this geometry. Empty bridges are skipped.
- **Resistivity column units** (KNOWN-ISSUES 43): MultiVu writes `Bridge N Resistivity` and `Bridge N Std. Dev.` in the sample's configured unit (`INFO, <unit>, SampleN Units`) — `Ohm-cm` as readily as `Ohm-m`. The unit is read from each column's own label (raw name, so `µ`/`Ω`/`·` survive) and converted by one table, `io.columns.rho_factor`: ρ[Ω·cm] = f·ρ[unit] with f = 100 (Ω·m), 1 (Ω·cm), 10⁻³ (mΩ·cm), 10⁻⁶ (µΩ·cm), 10⁻¹ (mΩ·m), 10⁻⁴ (µΩ·m); ρ_xx[Ω·m] = f/100·ρ[unit]. The std column is converted by its own label, not assumed to share ρ's. An unrecognised or missing unit has no factor: ρ, ρ_xx and the instrument σ decline rather than assume Ω·m.
- **RRR** (residual resistivity ratio): RRR = ρ(T_high)/ρ(T_low) on the widest zero-field (|H|<50 Oe) ρ(T) ramp; endpoints = median of the 5 physical points nearest each T-extreme. Higher = cleaner sample.
- **Magnetoresistance (legacy, one branch)**: MR% = [ρ(H_max) − ρ(0)] / ρ(0) × 100 per field loop on the widest ramp; ρ(0) interpolated at H=0 over the loop's physical points. Flagged low-confidence when ρ(0) < noise floor. It contains any odd-in-field signal the contacts pick up; `mr_odd_contaminated` says when that odd part is resolved (next item) — the field is kept unchanged, never silently replaced.
- **Field symmetrisation of longitudinal channels: pickup, hysteresis, choice of ρ(0)** (`symmetrization` on every ρ(H) loop; capability `mr_field_symmetrization`; code `analyzers/field_symmetrization.py`).
  - *Why.* Voltage contacts that are not exactly opposite each other pick up a fraction α of the Hall voltage, R = R_xx(B) + α·[R₀B + R_s·M(B)]. In a ferromagnet the pickup is odd under (B, M) → (−B, −M) and hysteretic, so plain field-sorted symmetrisation of one branch does not remove it — at a given B the two branches are in opposite magnetic states. The pickup can therefore reverse the sign of the one-branch MR (`rho_mr_fm_synth.dat` is built that way).
  - *Branch pairing.* `main` = the sweep that runs from one field extreme to the other (+B_max → −B_max in the usual protocol); `comp` = the opposite-direction branch: the return sweep after it, completed — only for fields the return does not reach — by the virgin curve before it (flag `virgin_branch_paired`; below the coercive field the virgin state is not the mirror of the main branch, so the low-field even curve is approximate there, while the MR at saturating fields is exact). Each reading is paired with its time-reversal mirror:
    E(B) = [R_main(B) + R_comp(−B)] / 2,   O(B) = [R_main(B) − R_comp(−B)] / 2,
    with R_comp linearly interpolated at −B (a mirror that misses the comp range by < 0.1 % of max|B| — setpoint jitter at ±B_max — counts as inside; no other extrapolation). Without hysteresis this reduces to ordinary symmetrisation, so one code path serves paramagnets and ferromagnets.
  - *Drift.* Before pairing, a linear time drift is fitted from readings repeated in the same saturated state: R = f_side(B) + k·(t − t̄) on |B| ≥ `mr_drift_bmin_oe` (default 1 T), f_side a quadratic per field sign shared by the ≥ 2 branches that visit that side (degree lowered when under-determined). k (`drift_per_hour` ± `drift_sigma_per_hour`) is removed from every reading; the corrected values are referred to the loop's mean time t̄. No `Time Stamp (sec)` column, or no side visited twice at saturation → `drift_not_estimable`, no correction (never a guessed rate). Raise `mr_drift_bmin_oe` above the closure field of hard magnets.
  - *ρ(0).* **ρ(0) = [R_main(0) + R_return(0)] / 2 from measured zero-field readings** of opposite remanent state, so the odd part cancels (`rho_zero_field_source = "measured"`). A reading counts as zero-field at |B| ≤ tol, where by default **tol = min(½·ΔB₀, 500 Oe)** per loop and ΔB₀ is the median main-branch field step among the readings nearest 0 T. A reading within half a step *is* the sweep's zero-field point. The 500 Oe cap keeps coarse loops honest: a coarse loop whose readings nearest 0 T lie a few hundred Oe away gets 500 Oe. A fine-step soft-magnet loop with 10 Oe steps gets 5 Oe, so a reading already past its coercive field (e.g. +40 Oe at H_c = 20 Oe) cannot pass as a zero-field reading of the opposite remanent state. A number in `mr_zero_field_tol_oe` overrides the rule. The tolerance used is reported per loop as `zero_field_tol_oe`, and `zero_field_tol_source` says whether it is `auto` or `config`. The larger |B| actually used is reported as `rho_zero_field_max_abs_oe`. Fallback when a branch has no such reading: that branch is interpolated to B = 0 **on its own** (each keeps its remanent state), flag `rho0_interpolated`. E(B) is never interpolated across B = 0: between the coarse low-field mirror readings it cuts through the reversal and the low-field cusp (that alone can move the high-field MR noticeably). Neither branch reaching nor bracketing 0 → `rho0_unavailable`: the odd diagnostic stands, the MR is not reported.
  - *MR.* MR(B) = E(B)/ρ(0) − 1 on the measured main-branch fields (`field`, `rho_even`, `rho_odd`, `mr_percent`); `mr_percent_at_max_field` = MR at b = the largest |B| reached on both signs, averaged over +b and −b (`max_abs_field_oe` = b; `one_sided_even_part` when E exists on one sign only).
  - *Odd part as a diagnostic.* `odd_max_abs` = max|O|, `odd_fraction` = max|O|/ρ(0), `noise_fraction` = σ/ρ(0) with σ = 1.4826·MAD(Δ²R_main)/√6 (single-reading scatter from robust second differences along the sweep). The odd part is **resolved** (`odd_significant`, and `mr_odd_contaminated = true` on the legacy MR) when ≥ 2 readings have |O| > 3σ/√2 + ½·(linear-interpolation bound of the comp branch, |f''|/2·(x−a)(b−x)) — so the chord error of a coarse return branch through a curved even MR is not mistaken for pickup.
  - *Gates (decline, never guess).* Unipolar sweep (either polarity below 50 % of max|B|) → `applicable: false`, flags `unipolar`, `odd_not_removed`, `mr_odd_contaminated = null` (unknown, not clean). No return sweep after the full branch (`no_return_branch`): the virgin curve alone is not the mirror. More than one loop in a loop instance (`multiple_loops_in_group`): the branches cannot be paired unambiguously. The separation runs per *loop instance* — the field-sweep Hall rule ("Time gaps and loop instances"): a new instance starts at a time gap, a field sweep at another temperature, or a temperature excursion > `hall.temp_interval` between two sweeps at the setpoint. A setpoint measured in several instances is separated on the instance that holds the widest ramp (the one the legacy one-branch MR comes from), reported as `mr_loop_index` of `n_loops_at_temperature` with flag `repeat_loop_at_temperature`; branches of different instances are never paired. Repeated loops back to back with nothing between them are one instance and still decline. Fewer than 3 mirror pairs (`no_mirror_overlap`).
  - *Checked against an independent implementation of the same formulas;* the remaining differences come from the end-point convention (clamping E(−B_max) to the last strictly paired field of a coarse return branch).
  - *Off switch.* On by default. `resistivity.mr_symmetrization = false` (CLI `--no-mr-symmetrization`) turns it off. Every loop then carries `symmetrization.applicable = false` with flag `disabled_by_user`, `mr_odd_contaminated` is null (unknown), and the capability says the user disabled it. The one-branch MR is unchanged.
  - *Not done here (see ROADMAP):* the butterfly flag (magnon-MR cusp following B·M), dropping the first reading after a temperature change, an MR-vs-T plot of the even value, and per-loop excitation checks.
- **Metal vs insulator**: sign of robust dρ/dT — metallic if ρ(high-T) > ρ(low-T), else insulating.
- **Power-law / Fermi-liquid fit**: ρ = ρ₀ + A·Tⁿ on the metallic low-T (≤30 K) ramp (n≈2 Fermi liquid, n≈5 phonon Bloch-Grüneisen limit); residual ρ₀ = intercept. The fit normalizes ρ before `curve_fit` so it is scale-invariant (geometry vs instrument units give the same n/r²).
- **Generic linear fit**: slope/intercept/r² over the low-T window.
- **Resistive superconducting Tc** (capability-gated, per ρ(T) ramp): normal-state ρ_N = median ρ over the top-20%-of-T plateau (finite ρ>0, ≥5 pts); reported only when min ρ over the bottom 10% of T < 2%·ρ_N and ρ_N > noise floor. Criteria = first upward crossings from the low-T side: T_c^onset (90%·ρ_N), T_c^mid (50%, THE Tc), T_c^zero (10%). Low confidence when the drop spans <5 points or plateau CV > 20%. **Narrowness gate** (integrity): declines (reports nothing) when the onset→zero span exceeds 0.5×T_c^mid — a real transition is narrow, whereas a clean non-SC metal's steep Bloch-Grüneisen falloff (high RRR, low Θ_D) coasts below the 2%·ρ_N floor without one; only applied when the plateau is trustworthy (CV ≤ 20%), so a noisy-plateau transition stays low-confidence rather than being wrongly declined.
- **Robustness**: all computations filter to finite ρ>0 first (raw files contain negative/sentinel rows).
- **Power-law cutoff ladder** (uncertainty honesty, 2026-08-10): the ρ = ρ₀ + A·Tⁿ fit is repeated at cutoffs T ≤ {10, 15, 20, 30} K (primary = the shipped ≤30 K fit, byte-identical); `power_law_ladder` carries per-rung n/σ/r²/n_pts and `power_law_n_spread` = max−min. Spread > max(3σ_n, 0.05 absolute floor) ⇒ `window_sensitive` flag — **window sensitivity, not an error bar** (measured: dc-ρ n moves 0.269 ≈ 20× the pcov σ 0.013 between the 10 K and 30 K cutoffs). `window_sensitive` does **not** revoke the `power_law_fit` capability (`n_at_bound` and `rho0_unresolved` still do). GUI row uses the TTO idiom: `n ≈` to 1 dp when sensitive, no `±`, a `flags:` clause, `σ_stat` last and qualified. `.derived.csv` carries `power_law_n_sigma`, `power_law_n_spread` and `power_law_flags` in the same row as `power_law_n`, so the exported number never travels bare.
- **RRR σ** (2026-08-10): σ_RRR = RRR·√((σ_hi/ρ_hi)² + (σ_lo/ρ_lo)²), endpoint σ = 1.2533·median(instrument ρ-std of the k=5 endpoint rows)/√k (1.2533 = √(π/2), the median-vs-mean standard-error factor). It is **instrument-derived**, not a fit σ — it is labeled as instrument noise wherever it is shown (`RRR ± σ (σ_inst — instrument noise; excludes ramp/endpoint choice)`) and it excludes the dominant systematic, which is *which ramp and which endpoints*. Uses the instrument std columns (`rho_std_bridge{N}` in its header's unit / `rho_std_ch{N}` Ohm-cm) on the same widest-ramp rows as RRR itself; scale-invariance of the ratio makes it valid for geometry-ρ too. `None` (never NaN) when std columns are absent; exported as `rrr_std`.
- **Geometry-unset warning** (2026-08-10): header `SampleN Cross Section = 1` / `Length = 1` means the user never set geometry in the PPMS software, so when `rho_source = "instrument_column"` the ρ column is resistance × an arbitrary factor. The analyzer keeps reporting but warns: **ratios (RRR, MR%) are unaffected** (verified — RRR is 18.5227 under none / partial / full geometry); **absolute ρ and the power-law residual ρ₀ are scale-arbitrary**. Remedy: enter width/thickness/length, which switches `rho_source` to `"geometry"`. Partial geometry still falls back to the instrument column by design.
- **Activated transport (Arrhenius fit)** (2026-09-05, capability `activated_transport`): on an insulating zero-field ρ(T) ramp, OLS of ln ρ vs 1/T gives ρ = ρ₀·exp(E_a/k_BT) with **E_a = k_B × slope, reported in meV as measured**. **The factor-of-two trap is the whole point of this fit's design**: for *intrinsic* conduction ρ ∝ exp(+E_g/2k_BT), so the band gap is **E_g = 2·E_a** — but for *extrinsic* conduction the activation is a donor/acceptor level and the factor is 1 (or ½ under compensation), and **transport data alone cannot tell the regimes apart**. People have published half-gaps as gaps and gaps as half-gaps because a script silently multiplied (or didn't). The analyzer therefore never converts silently: the only gap field anywhere — JSON, CSV, figure, GUI — is named `e_g_assuming_intrinsic_mev`, so the assumption travels with the number. The figure annotation spells it out: `E_g = 2·E_a (only if intrinsic)`.
  - **Window ladder** (same honesty idiom as the power-law/κ_ph ladders): the fit repeats on T ≥ quantile-{0, 25, 50, 75}% windows (activation is a high-T statement; rungs shrink from the low-T side, where freeze-out and hopping curvature live); `arrhenius_ea_spread_mev` = max−min over unflagged rungs; spread > max(3σ, 1 meV floor) ⇒ `window_sensitive`. **On Mott-VRH data the Arrhenius fit still returns a slope on every window — the drift across windows is how it self-identifies as the wrong model** (measured on the VRH control, T₀ = 10⁶ K: E_a runs 24.0 → 45.1 meV across rungs — spread 16.0 meV over unflagged rungs against per-rung σ ≈ 0.2–0.4 meV — while Arrhenius r² is 0.968 on the full window, so **r² cannot warn you; only the window drift does**). The floor is deliberately loose, not tuned: verdicts are identical for any floor 0.5–2 meV (pinned by test, the 1/χ-guard convention).
  - **Declines rather than fabricates** (`ARRHENIUS_DECLINE_FLAGS`): `insufficient_rho_span` — under **one e-fold** of ρ change in the window, an exponential deviates from its chord by < ~12%, indistinguishable from a straight line at instrument scatter. Measured justification: the corpus' one real insulating channel changes ×1.3 over 3–340 K (0.28 e-folds), fits at r² = 0.10, and its "E_a" runs 0.054 → 7.96 meV purely with the window — a bad metal with dρ/dT < 0, not activated conduction; the honest result there is a decline. `ea_unresolved` — σ ≥ |E_a|. Declined ⇒ blank CSV cells, no fit line, no gap, reason in `arrhenius_flags`; `window_sensitive` annotates but never declines.
  - **Model discrimination is not claimed**: `arrhenius_alt_models` reports r² of ln ρ against 1/T (Arrhenius), T^(−1/4) (Mott 3-D VRH) and T^(−1/2) (Efros–Shklovskii) on the same window, *with* the note that r² over one temperature window cannot select a conduction mechanism — discrimination needs a wide range or an independent probe (Hall, thermopower).
  - Plot kind `resistivity_arrhenius`: log ρ vs 1000/T (industry convention), fit line over the fitted window only, E_a ± σ + the intrinsic-labelled gap on the figure; a declined fit draws no line and states why.
- **Recognized-but-deferred** (reported in `capabilities[]`, not yet fitted): Mott VRH ρ∝exp[(T₀/T)^(1/4)] as a *fitted* model (it is currently only an r² comparison in `arrhenius_alt_models`), Kondo ρ=ρ₀−c·ln T, full Bloch-Grüneisen, Kohler's rule.

### Heat Capacity

**Main model — Debye-Einstein (7 parameters):**
- Cp(T) = γT + n·C_Debye(T, θ_D) + m₁·C_Einstein(T, θ_E1) + m₂·C_Einstein(T, θ_E2)
  - γ = electronic coefficient (mJ/mol·K²)
  - n = number of atoms per formula unit
  - θ_D = Debye temperature
  - θ_E1, θ_E2 = Einstein temperatures
  - m₁, m₂ = Einstein mode coefficients

**Low-temperature models (Cp/T vs T² representation):**
1. Electronic + Debye T³: Cp/T = γ + βT²
2. Electronic + Debye T³+T⁵: Cp/T = γ + βT² + δT⁴
3. Spin fluctuation (non-interacting): Cp/T = γ + βT² + AT²·ln(T₀/T)
4. Spin fluctuation (weakly interacting): Cp/T = γ + βT² + AT²·(1 + T²/T₀²)

**Debye temperature from β**: θ_D = (12π⁴nR / 5β)^(1/3)

**Fit window vs drawn curve.** Each fit is judged only on the points inside its temperature
window (low-T: `lowt_fit_min_k`..`lowt_fit_max_k`, default up to 10 K; Debye-Einstein:
`full_fit_min_k`..`full_fit_max_k`, default all points). The curve is evaluated beyond it:
the Debye-Einstein curve from T = 0 (where Cp = 0) to the highest data temperature or a set
limit (`full_curve_max_k`), and each low-T curve from T² = 0 — where Cp/T = γ, the intercept
the fit reports — to the top of its window. Low-T curves are not carried above the window: a
γ + βT² form describes nothing far above it. Outside the window the curve is an
extrapolation of the fitted model, drawn as the same line; the fit range is reported with
every fit (`fit_range`) and each exported curve row carries `in_fit_window`. A
Debye-Einstein fit to a narrow window can leave the data well outside it — on the public
example a 20–60 K fit reaches 147 J/mol·K at 300 K against 76 measured — and showing that
is the point: it is what the fitted parameters imply there.

**Magnetic-entropy Rln match verdict** (uncertainty honesty, 2026-08-10): `suggest_rln` picks the nearest R·ln(2J+1) plateau to the magnetic-entropy saturation, but the suggestion carries a **verdict**, not just a label — `matched` iff |S_sat − Rln(2J+1)|/Rln(2J+1) ≤ 25 % (`rel_err`, `distance`, `tol` all reported). A negative saturation is unphysical and is always unmatched. The nearest ladder value is a nearest-neighbour, **not evidence of a doublet**: an always-on warning says so whenever a suggestion is present and unmatched. GUI reads `R ln3 (matched, 2% off)` vs `R ln2 (NOT matched — S_mag saturation is 113% away)`; the entropy CSV appends `rln_label`/`rln_matched`/`rln_rel_err`. Measured on the four real HC files: `matched = False` on all of them (`rel_err` 1.1265 / 0.7191 / 1.4878 / n/a).

### Hall Effect

**3-stage pipeline:**
- **Stage A** (temp-dependent): R_H from linear fit of R_xy vs H at each temperature
- **Stage B** (field-dependent): Zero-field subtraction → antisymmetrization R_xy(H) = [R(+H) − R(−H)] / 2 → linear fit
- **Stage C** (derived quantities):
  - Hall coefficient: R_H = slope × thickness
  - Carrier concentration: n = 1 / (e · |R_H|)
  - Mobility: μ = |R_H| · σ (requires longitudinal resistivity data)

**As-built (separately-invoked, capability-driven):**
- Hall uses the SAME PPMS Resistivity-option file as plain resistivity (only wiring differs) → detected as `resistivity`; the Hall analyzer is invoked explicitly via `cryosweep hall <file> --hall-channel N --thickness T [--thickness-unit mm|um|nm] [--long-channel M | --long-file F --long-channel M] [--geometry-sign ±1]` or `cryosweep analyze <file> --probe hall …`.
- Transverse signal read from `Bridge N Resistance (Ohms)` (R_xy); field Oe→T = /10000; **R_H = slope(R_xy vs B) × thickness × geometry_sign**.
- **Stage B antisymmetrization is essential** — on real data the Hall (odd-in-H) signal can be ~1% of the even R_xx admixture; `R_asym(H)=[R(+H)−R(−H)]/2` (interpolated, tolerant of non-symmetric sweeps) removes it. Stage A (raw fit) reported for transparency; Stage B is trusted.
- Stage C: n = 1/(e·|R_H|), e = 1.602176634e-19 C, carrier sign = sign(R_H); μ = |R_H|/ρ_xx where ρ_xx(T) comes from a longitudinal channel (same file) or a separate longitudinal file (interpolated over T). Mobility is capability-gated on longitudinal data.
- Units SI: R_H m³/C, n 1/m³, μ m²/(V·s).
- **Excitation current and current density** (2026-09-05): the temp-dep Hall points report the
  instrument's **excitation current I** per temperature (`Bridge N Excitation (uA)`, local
  median over the measured rows near each grid T — never interpolated). I answers the question
  the file can answer alone: was the drive constant across the sweep, and low enough not to
  heat the sample. **Caveat: I is what the instrument reports, which need not equal the
  requested drive.** **Current density J = I/(w·t)** (A/m²; numerically µA/mm²) is a
  capability that activates only when sample width (`--width-mm`, the shared SampleGeometry
  route) AND thickness are both supplied — an ungated J on unset geometry would be
  scale-arbitrary, the exact failure the resistivity geometry-unset warning names. A
  constant-drive file (the shipped real Hall example: 7999.997 µA throughout) draws flat
  I and J lines; that is the correct result.
- **Leading-row skip** (2026-09-10): some PPMS runs write a first data row taken before the
  measurement bridge has settled — not a noisy reading, not a reading at all. Measured on a
  real resistivity-option file: row 0 carries Bridge 2 Resistance = -4.0e6 Ohm against a file
  median of order 1e-4 Ohm (Bridge 1 is corrupted the same way: -1.24e8 Ohm against ~1e-4 Ohm),
  10-11 orders of magnitude off. The field-sweep `hall` analyzer's fit masks on `np.isfinite`
  alone, so the row enters the antisymmetrized fit; on that file it moves the published
  R_H(300 K) from a sound -2.7424e-10 (r² = 0.669, on the trend set by the 200 K neighbour's
  -2.8812e-10, r² = 0.999) to -1.4346e-04 (r² = 0.002) — one row in 5786 moving R_H by a
  factor of 5e5. `HallCfg.skip_rows` (CLI `--skip-rows auto|N`, GUI field; default **"auto"**) controls
  the drop, and applies to EITHER Hall analyzer (both take the flag so it means one thing
  across the probe, though the temp-dep reconstruction was measured byte-identical with and
  without the bad row — it interpolates onto fixed-field curves and the row never reaches a
  reported point there). **"auto" drops leading rows only where they are provably corrupt**,
  by the same 1e6 ratio the reversal warning uses; an explicit integer drops exactly that
  many and turns detection off, because the operator has already decided. The count is
  always reported (`data.skipped_rows`), auto names the evidence and the reversal when it
  acts, and an explicit count still gets the reversal warning when a row it dropped looks
  physical.
  **Why the threshold acts rather than only warning** (2026-09-14): across every
  resistivity-format file available here, row 0 sits between 0.26x and 14.7x the file median
  EXCEPT on the one corrupted file, where it sits at 1.16e12x (channel 1) and 1.32e11x
  (channel 2) — ten empty orders of magnitude between the two populations, with the
  threshold in the middle of the gap. The earlier unconditional default of 1 therefore cost
  a good leading row on every other file to catch a defect no good file comes near: it moved
  R_H by 3.3% at 300 K on the real Hall file (whose own row 0 is ordinary, its reported sigma
  sitting at 0.89x the median) and by 9.6% on `hall_mixed_sweeps.dat`. Under "auto" those
  files are untouched and the corrupted one is still caught. Auto scans at most
  `AUTO_SCAN_CAP` = 10 leading rows, so its blast radius is bounded however broken a file's
  head is; a row that cannot be judged at all — no usable R, no reported sigma — is KEPT,
  since absence of evidence is not evidence.
- **Time gaps and loop instances** (0.8.0-dev). Antisymmetrisation pairs R(+B) with R(−B)
  of **one** measurement; pairing readings from two measurements of the same temperature
  assumes the offset, the excitation and the sample state did not change in between, and
  nothing guarantees that. Two rules enforce it:
  1. **Time-gap guard** (all probes that segment: `segment_sweeps`, the VSM block
     classifier). Two consecutive timed rows more than `StabilityCfg.max_gap_s` apart
     (default 1800 s, `--max-gap-s`, 0 = off; `Time Stamp (sec)` or `Time` column; a
     backwards jump counts) are never in one sweep or block. A file without timing is never
     split. Example: if a few rows logged before the contacts settled end
     mid-sweep and the next loop, hours later, continues in the same direction, the sweep
     would continue across the pause and that loop's Stage B R_H could be off by orders of magnitude; an
     M(H) block interrupted by a re-mount is the same case. The threshold is a trade-off,
     not a constant of nature: PPMS cadence inside a sweep is typically seconds to
     minutes, but slow temperature ramps can pause for several minutes inside one M(T)
     ramp. The default leaves a wide margin over that and still splits gaps of hours.
  2. **One point per loop instance** (field-sweep `hall`). Field segments are clustered by
     held temperature as before, then split into instances: a segment starts a new instance
     of its temperature when a field sweep at another temperature, a time gap, or a
     temperature excursion of more than `HallCfg.temp_interval` (1 K) lies between it and
     the previous segment at that temperature. Exception: two consecutive instances with no
     time gap between them are joined again when at least one does not reach both field
     signs (|B| > 50 Oe each way) — a one-sided piece cannot be antisymmetrised alone, and a
     loop measured as a −B half, other temperatures, then the +B half must still give one
     R_H (flag `one_sided_sweeps_joined`). Each instance is antisymmetrised and fitted
     on its own and carries `loop_index` (0, 1, … in time order), `n_loops_at_temperature`,
     `t_start_h`/`t_end_h` (hours after the file's first timed row) and the flag
     `repeat_loop_at_temperature`. Merging two series measured under different conditions
     (e.g. another excitation current, hours apart) can move R_H by an order of magnitude
     from either instance.
     `--combine-repeat-loops` (opt-in) joins the instances at one temperature only when
     (a) the instrument-reported excitation medians agree within 10 % (where the file has
     the column; else `repeat_loops_excitation_mismatch`) and (b) every pair's even parts
     E(|B|) = [R(+B) + R(−B)]/2 agree within noise: with D = E_i − E_j on the common |B|
     grid (the sample's even magnetoresistance cancels), |mean D| ≤ 3·sd(D)/√n (else
     `repeat_loops_offset_mismatch`). (a) is needed because loops at different
     excitation currents can have even parts that agree within noise, which (b) alone
     would accept. Instances without both field signs have no even part and never combine.
     A combined point carries `repeat_loops_combined`; the test can refuse a combination,
     never alter a loop.

### Anomalous Hall effect (recognized, deferred)

In a magnetic conductor the transverse resistivity has two parts:

**ρ_xy = R₀·B + R_s·μ₀·M(B, T)**

- **R₀** — the ordinary Hall coefficient: the Lorentz-force term, linear in the applied
  field B, carrying the carrier density and sign exactly as in the pipeline above.
- **R_s·μ₀·M** — the anomalous term: proportional to the sample's own magnetization, not
  the field. It grows with M, then **saturates where M saturates**; R_s is typically much
  larger than R₀.

**Separating the two in practice.** Where M is saturated (high field, low enough T), the
anomalous term is a constant offset: a linear fit of the antisymmetrized ρ_xy over the
saturated region gives **R₀ from its slope** and **R_s·μ₀·M_sat from its zero-field
intercept**. Substituting a measured M(B, T) instead lets both terms be fitted over the
full field range. Either way the decomposition leans on M — the first to *demonstrate*
saturation, the second explicitly.

**What partial extraction without M(H) would and would not license.** Reporting the
high-field slope as R₀ is defensible *only when M-saturation is demonstrated there* — and
demonstrating it needs the magnetization data, so without M this claim rests on an
unverifiable assumption. Publishing the zero-field intercept of a high-field fit as "the
anomalous Hall resistivity" without M is **not** defensible: the intercept lumps a real
anomalous term together with ordinary multi-band curvature and magnetoresistance leakage,
and cannot tell them apart. This is why `anomalous_hall` is reported in `capabilities[]`
as `applicable: false` with the missing measurement as the reason, rather than shipped as
a fit that cannot be validated.

**The scaling relation, and why it matters.** R_s is not a constant of the material the
way R₀ is: empirically R_s ∝ ρ_xx (skew scattering) or R_s ∝ ρ_xx² (side-jump and the
intrinsic Berry-phase mechanism). Measuring which power law R_s follows against the
sample's own ρ_xx(T) is how the microscopic mechanism is identified — so a serious AHE
analysis needs ρ_xx(T) alongside ρ_xy and M, and a fitting-model choice (constant R_s vs
the two scalings) that the user must own, because the three conventions give different
numbers.

**The measurement prerequisite** — the part most treatments leave implicit: AHE
decomposition needs **the same sample measured in both configurations** — ρ_xy(B, T) in a
Hall-wired transport setup AND M(B, T) in a magnetometer (VSM/MPMS), on the same field
axis of the same orientation, at matching temperatures, into clear M-saturation. No such
pair exists in this corpus: no magnetization file accompanies any Hall-wired sample.

**Indication from the shipped example's source** (method stated; an indication, not a
settled result): antisymmetrizing the Hall channel of the real measurement behind
`examples/hall_mixed_sweeps.dat` on an interpolated ±B grid and comparing the OLS slope
over |B| ≤ 20 kOe with the slope over |B| ≥ 50 kOe gives low/high ratios of **0.76 at
2 K and 0.74 at 50 K** (an independent re-derivation with different windows gave
0.79/0.93 — the numbers move with window choice, the direction does not). A saturating
anomalous term inflates the *low*-field slope, so its signature is a ratio **above 1**;
this sample stiffens at high field instead. Two temperatures, one sample, raw Bridge-1
signal — an argument that the deferral loses nothing *here*, not a claim about the
material.

### Temperature-dependent Hall: when the odd part is not R₀·B

`hall-tdep` builds R(T) curves at fixed fields and antisymmetrizes ±B pairs at each common
temperature: R_asym(B, T) = [R(+B, T) − R(−B, T)]/2. The antisymmetric resistivity
**ρ_xy,odd(B, T) = R_asym · d · geometry_sign** (Ω·m) is a measurement and is always published,
per |B| (`point.odd_fields_T`, `point.rho_xy_odd_ohm_m`, `point.odd_slopes_ohm_per_T` =
R_asym/B; CSV `<stem>.odd_part.csv`, ρ_xy,odd in Ω·m and, converted by `io.columns.rho_factor`, in Ω·cm), together with R_H = slope × d. The **carrier density
n = 1/(e|R_H|) and the mobility are derived only when two further conditions hold**; otherwise
they are withheld (kept under `point.withheld`) with a machine-readable reason in
`point.derived_flags` (KNOWN-ISSUES 47).

**1. The odd part must be linear in B.** The ordinary Hall term gives R_asym = (R₀/d)·B
exactly, so every per-field slope k_i = R_asym(B_i)/B_i equals the through-origin slope
k₀ = Σ B_i R_asym,i / Σ B_i². The point is **linear** iff, for every i,

**|k_i − k₀| ≤ max(tol · |k₀|, 3 · σ_asym,i / B_i)**

with tol = `hall.tdep_linearity_rel_tol` (default 0.2) and σ_asym,i the instrument sigma of
the antisymmetrized point where the file has a std-dev column (the residual sigma of the same
fit would be circular). `point.odd_slope_rel_spread` = max_i |k_i − k₀| / |k₀| is reported
either way. Fewer than two |B| values, or |B| values less than a factor 1.5 apart, cannot test
linearity: **untested** (the 2point fallback is always untested — R(B) − R(0) keeps the even
part). Decline reasons:

- `odd_part_nonlinear` — this temperature's odd part is not linear in B. In a ferromagnet
  ρ_xy = R₀B + R_s·μ₀M(B, T), and M saturates; in a multi-carrier conductor R_H depends on B.
  Either way the slope is not R₀ and n = 1/(e|R_H|), a one-band formula, does not apply.
- `odd_part_nonlinear_in_file` — this temperature is linear (or untested), but another
  temperature of the same file is not. A sample with an anomalous term keeps it where its odd
  part looks linear: above T_C, M = χ(T)·B, so ρ_xy = (R₀ + R_s·μ₀χ(T))·B is exactly linear
  and its slope is still not R₀. Without M(B, T) the two cannot be separated (see the section
  above), so the file's own evidence of an anomalous term withholds n everywhere.
  `hall.tdep_pointwise_linearity = true` judges each temperature by its own test only (for a
  sample known to be non-magnetic whose non-linearity is multi-band and confined to some
  temperatures).
- `odd_linearity_untested` — only with `hall.tdep_require_linearity = true`: a single |B|
  is withheld even when nothing in the file shows a non-linear odd part. By default such a
  point publishes (one ±B pair cancels the even part exactly, KNOWN-ISSUES 18) and says
  `odd_linearity = "untested"`; the `odd_part_linearity` capability states that R_H is taken
  as R₀ by assumption there.

Multiple |B| values would in principle allow fitting R₀·B + R_s·μ₀M(B, T); that needs M of
the same sample and is not attempted (`anomalous_hall` capability, `applicable: false`).

**2. The ±B readings must be comparable.** Each ±B pair is checked at each temperature
against the ramps its two field curves are built from (`point.pair_checks`, one entry per
pair, and their union `point.pair_flags`):

- `pair_mixes_direction` — one field was measured warming and the other cooling. The
  thermometer lags the sample in opposite directions on the two ramps (a few K is common), so
  R(+B) and R(−B) are compared at different true temperatures, and the even part
  (misalignment pickup of ρ_xx, often ≫ the Hall signal) leaks into R_asym as
  (dR_even/dT)·δT/2. A magnet's M also depends on whether it was field-cooled.
- `pair_excitation_differs` — the instrument-reported drive differs by more than 2 % between
  the ramps (self-heating, contact non-linearity and noise change with it).
- `field_curve_merges_runs` — more than one ramp of the same field covers this temperature
  and was merged into one curve (mean of the duplicates), so the curve is not one run.
- `time_separation_h` — the time between the ±B readings at that temperature (from the file's
  `Time Stamp` column) is reported, not judged: no threshold is generic.

Any of the three flags withholds n with `pair_mixes_runs`, unless
`hall.tdep_allow_mixed_pairs = true` (CLI `--allow-mixed-pairs`), which publishes n while the
flags stay on the point and a warning says how many published densities rest on such pairs.

The `dual_method` combination publishes `n_combined` only where every source it averages
published its own carrier density.

### Fit vs instrument uncertainty

Two σ families ride on Hall quantities, and they answer different questions — they are never
interchangeable and are never reported under a shared name:

- **`*_sigma` (residual σ, "fit scatter")** — the OLS standard error of the fitted slope,
  computed from the residuals of the R_xy-vs-B fit. It measures **fit quality**: how well a
  straight line describes the antisymmetrized points. It exists only with ≥ 3 antisym points
  (2 points have zero residual degrees of freedom → `r_h_sigma = None`, `sigma_zero_dof =
  True`; an honest None, never 0.0).
- **`*_sigma_instrument` (σ_inst, "instrument noise")** — the instrument's per-point repeat
  noise (the file's std-dev columns) propagated exactly through the same estimator. It is a
  **weaker, different claim**: what the slope uncertainty would be if the only noise were the
  instrument's own scatter, saying nothing about whether the line is the right model. In the
  GUI it is always labeled "σ_inst (instrument noise, not fit quality)".

Propagation (through-the-estimator, exact linear):

- **OLS with intercept** (antisym fit, points (B_i, R_asym,i) with instrument σ_asym,i):
  w_i = (B_i − B̄) / Σ_j (B_j − B̄)², var(slope) = Σ_i w_i² σ²_asym,i, σ_inst = √var.
  Antisymmetrization halves-and-sums pair noise: σ²_asym = (σ²_+H + σ²_−H)/4.
- **Through-origin 2-point fallback** (zero-field-subtracted, y_i = R(B_i) − R(0)):
  every y_i shares the **same** R(0), so the y_i are correlated and the shared term does not
  sum independently —
  var(slope) = [ Σ_i B_i² σ²_B,i + (Σ_i B_i)² σ²_B=0 ] / (Σ_i B_i²)², σ_inst = √var.
  Residual σ stays None here — zero residual DOF by construction.
  (On a symmetric ±B pair Σ B_i = 0, so the zero-field noise cancels out of the slope
  entirely — as it must, since a common offset shifts every y_i equally and a
  through-origin slope is blind to it.)
- Both slope σ families convert to R_H by × thickness (thickness and geometry sign carry no
  σ), and to carrier-n by pure relative propagation: σ_n/n = σ_RH/|R_H|.
- The instrument columns arrive in resistivity units; the per-row `Resistance/Resistivity`
  ratio of the file itself bridges them to Ω — internally self-consistent whatever the
  header geometry setting was (it is not a claim about absolute resistivity).
- **Absent evidence never certifies.** An unquantified σ is not evidence of a small one, and
  neither is a σ that is float noise: a zero-residual fit reports σ → 0, which asserts perfect
  certainty, so a **relative** floor declines it (`sigma_degenerate`, distinct from
  `sigma_zero_dof` = fewer than three points). Likewise a confidence ceiling with no surviving
  r² is **dropped from the `min()`** and caps the status at `low_confidence`, rather than being
  scored 1.0 (perfect) or 0.0 (absorbing) — r² is absent by construction for a one-±pair-per-
  temperature protocol, so a zero would erase the informative resolved fraction.
- **A sign claim and a reciprocal are not a symmetric error bar.** `carrier_type` = sign(R_H) is
  a binary claim whose confidence is Φ(|R_H|/σ); at a relative σ of 0.905 — the median on real
  data — that is a 13.5 % chance of the wrong carrier type. `carrier_n` = 1/(e|R_H|) is a
  reciprocal, so the symmetric propagation σ_n/n = σ_RH/|R_H| is a **linearization** valid only
  for σ ≪ |R_H|; it understates the upper bound by exactly **1/(1 − rel²)**. Both the exact
  interval 1/(e(|R_H| ∓ σ)) and the sign confidence are reported alongside it, never merged with
  it. The interval's upper end diverges precisely as σ → |R_H|, which is why the decline
  threshold sits exactly there.
- A ≥ 50 % relative σ on R_H produces an explicit noise warning rather than a silent number,
  and the warning's verdict is **graduated to match what was actually published**. The Sec 4.1
  decline withholds the carrier density only at σ ≥ |R_H| (100 %), so a point between 50 % and
  100 % keeps its number: it is told its uncertainty is elevated. A point the decline has
  already emptied is told its R_H is not a carrier density. The two thresholds are not merged —
  the wording keys on whether a carrier density is present, so the warning can never contradict
  the value printed beside it.

The same discipline holds outside Hall: window-sensitivity spreads (Curie-Weiss θ ladder,
resistivity power-law n ladder, TTO κ_ph ladder) are **not error bars** and are never written
with `±`; the statistical σ is labeled `σ_stat (fit scatter only)` and listed last.

### R_H resolution: the decline rule, zero-field ρ_xx, the field-window ladder, and confidence

**Decline rule (`r_h_unresolved`):** carrier_n, carrier_type, mobility and their own σ
companions are withheld whenever R_H's own uncertainty is not strictly smaller than R_H itself
— **σ ≥ |R_H|**, σ being the instrument sigma where the file supports it, the residual sigma
otherwise, and treated as unresolved when NEITHER family is available (an unquantified
uncertainty is not evidence of a small one). The line is not a convention, it is the point at
which the quantities stop meaning anything: at σ ≥ |R_H| the ±1σ interval on R_H contains zero,
so n = 1/(e·|R_H|) has no finite upper bound, and the carrier sign — sign(R_H), the thing a Hall
measurement exists to determine — is undetermined within that interval. R_H and its σ are always
kept and reported; only the quantities *derived* from R_H are withheld, under a `withheld` field
that keeps them inspectable without publishing them as measurements. A point that never produced
an R_H at all keeps its own `antisym_r_h_missing` reason rather than gaining a second one.

**Zero-field ρ_xx for mobility is per Hall setpoint, not per file and not per loop.** μ =
|R_H|/ρ_xx needs ρ_xx at zero field, at the same temperature as the Hall point. The longitudinal
source is queried at the NEAREST |H| < 50 Oe (`ZERO_FIELD_OE`, `cryosweep_core.units`) row to
each Hall setpoint's own temperature; the query declines rather than interpolating or clamping
across setpoints when the nearest zero-field node lies farther than `HallCfg.temp_interval`
(default 1.0 K) away. Two distinct reasons never get conflated: `rho_xx_channel_missing` — the
longitudinal channel's resistivity column is not in the file at all — versus
`rho_xx_no_zero_field` — the column exists but has no |H| < 50 Oe row within `temp_interval` of
this particular setpoint. A wrong `--long-channel` is a different problem from a channel that
was never held at zero field near this temperature, and the two need different remedies. A
third, `rho_xx_unit_unrecognized`, means the column's header unit is not a resistivity unit
the reader knows; ρ_xx is always carried in Ω·m, converted from the column's own unit (Ω·cm
columns ×10⁻²), and is never assumed to be Ω·m. With complete `RunConfig.geometry` it is
R·A/L from the channel's resistance column instead (same precedence as the resistivity
probe's ρ source).

**Instrument σ_R** (`row_sigma_R`): σ_R = std · f_std→ρ · (R/ρ), where f_std→ρ brings the std
column into the resistivity column's unit and R/ρ is the file's own per-row geometry factor
(declined unless constant to 10⁻⁶). The result is in Ω whichever unit the file uses.

**Field-window ladder.** R_asym vs B is refit over |B| ≤ f·B_max for f ∈ {1.00, 0.75, 0.50,
0.25}; a window is attempted only with ≥ 5 points spanning ≥ 2 distinct field magnitudes. A
rung's own resolution is judged by the SAME `is_resolved()` precedence as the point-level decline
rule above (not a separate, looser criterion) — on the real Hall file the two rules are not
equivalent: an instrument-sigma rule excludes narrower rungs a residual-only rule would have
called resolved. `r_h_spread` = max−min R_H over the resolved rungs, and is `None` (never `0.0`)
whenever fewer than two rungs resolve (`ladder_incomplete` — no spread is reported at all).
Exactly two resolved rungs still reports a spread, but flags it `ladder_thin`: the comparison
rests on only the two widest windows, not the full f = 1.00→0.25 span every other point gets — a
weakly-based answer, distinct from `ladder_incomplete`'s no answer. `window_sensitive` fires when

**spread > max(3·σ_max, 0.05·|R_H(f=1.00)|)**

— 3σ of the noisiest resolved rung, or 5% of the full-window R_H, whichever is larger. The floor
is relative to |R_H| (R_H spans many decades across samples, unlike a dimensionless exponent)
and exists only to backstop the degenerate case where an exactly-linear fit collapses both σ and
spread toward float noise together; on the real Hall file 3σ is the binding term at every
temperature, with spread/(3σ) ratios of 0.003–0.087 — nowhere near either term, so
`window_sensitive` is quiet across the whole file. The ladder is skipped entirely (no rungs, no
flag) when thickness is not supplied: every rung's R_H would then be `None` too, and that is a
missing user input the thickness gate already names, not evidence the data itself was thin.

**Confidence = min(fit quality, resolved fraction)** on both Hall analyzers, shared through one
`hall_confidence()` helper so the rule cannot fork between them. `fit_quality` is the mean r²
over points whose fit has nonzero residual degrees of freedom; `resolved_fraction` is the
fraction of points passing the decline rule's own `is_resolved()` check. **r² is `None` wherever
a fit has zero residual degrees of freedom** — a line through exactly two points fits them
exactly regardless of how noisy the underlying data really is, so r² = 1.0 there is a tautology,
not a measurement — and such points are excluded from the r² mean rather than pulling it toward
1.0. When that exclusion leaves no r² at all (no point has ≥ 3 antisym points), `fit_quality`
defaults to **1.0** — no constraint, not a claim of perfect fit — while `confidence_parts.fit`
itself is reported as `None`, so a reader can still tell "no r² survived" apart from "r² was
measured at 1.0". Each ceiling is independent: a poor R_xy-vs-B fit and an R_H that is not
resolved against its own σ are opposite problems with opposite remedies, and `confidence_parts =
{fit, resolved}` names which one binds.

**CSV parse contract.** A Hall points CSV that carries run-level warnings opens with them as
`#`-prefixed lines before the header row, so a naive reader must be told `comment='#'`
(`pandas.read_csv(path, comment="#")`; `numpy.loadtxt`, Origin and gnuplot already honour `#`
and need nothing). Skipping that no longer risks a silently-wrong read: the block opens with a
short comma-free marker line specifically so a naive `pandas.read_csv(path)` either raises
`ParserError` or returns a single column named by the remedy sentence — never a plausible
multi-column frame of nonsense, which is what an earlier, comma-bearing version of the block
was measured producing (a 10×3 DataFrame, no exception raised, because the warning prose's own
commas split the header into three plausible-looking columns).

### Dilatometry (not yet implemented)

**Thermal expansion:**
- Linear coefficient: α_L = (1/L)(dL/dT) (K⁻¹)
- Volumetric: β = (1/V)(dV/dT) ≈ 3α_L (isotropic)
- Grüneisen parameter: γ_G = βV/(C_V κ_T) = βB_S/(ρC_P), typically ~1–3

**Magnetostriction:**
- Spontaneous: λ_s = ΔL/L at magnetic ordering
- Field-induced: λ_∥ (parallel), λ_⊥ (perpendicular), volume ω = λ_∥ + 2λ_⊥
- Saturation: λ_s = (2/3)(λ_∥ − λ_⊥)

**Phase transitions:**
- Ehrenfest (2nd order): dT_c/dP = V·T_c·Δβ/ΔC_P
- Clausius-Clapeyron (1st order): dT/dP = T·ΔV/ΔH

**Elastic:**
- Debye temperature from sound: θ_D = (ℏ/k_B)(6π²n/V)^(1/3) · v_m


