# Physics reference — cryosweep

The models, fitted quantities and detection criteria this program implements, probe by probe.
Behaviour measured on real measurement files, which are not distributed with the source, is
described qualitatively; numbers quoted come from the shipped examples, synthetic fixtures or
the formulas, and the physics is reproducible from the formulas here.

### Magnetization (VSM)

- **Magnetic susceptibility**: χ = M/H (moment per unit field)
- **Inverse susceptibility**: 1/χ — linear in T for Curie-Weiss behavior
- **Curie-Weiss law**: 1/χ = (T − θ) / C
  - C = Curie constant
  - θ = Weiss temperature (positive = ferromagnetic, negative = antiferromagnetic)
- **Modified Curie-Weiss** (`fit_modified`): χ = χ₀ + C/(T − θ), fitted on the same rows with θ bounded above by T_min and C ≥ 10⁻¹²·s (below). Decline rule (2026-11-15): a parameter whose value or σ is non-finite, or whose σ ≥ |value|, is `<p>_unresolved`; θ within 1 % of T_min (scale floored at 1 K) or C within 1 % of its floor is `<p>_at_bound`, and an at-bound parameter voids the whole fit (the others were fitted against a pinned constraint). Declined parameters are `null` in `params`/`sigma`, the numbers sit under `fit_modified.withheld`, μ_eff is withheld with C, and the 1/χ figure draws the modified curve, and its own labelled annotation block (θ, C, χ₀ of the modified fit, never mixed with the plain CW's θ/C), only when C, θ and χ₀ are all published. On a pure Curie-Weiss sample χ₀ is consistent with zero and is declined. A declined fit also nulls `covariance` (original under `withheld.covariance`). The fit is solved on y = χ/s with s = median|χ| (parameters C/s, θ, χ₀/s; C/s floor 10⁻¹² K) and mapped back exactly (C = s·C′, χ₀ = s·χ₀′, Σ = DΣ′D with D = diag(s, 1, s)), so the result is the same in CGS and SI.
- **Effective moment** (in μ_B): from χ_mol = N_A μ_eff² μ_B² / (3 k_B T) (CGS-emu) or χ_mol = μ₀ N_A μ_eff² μ_B² / (3 k_B T) (SI, m³/mol), μ_eff = √(3 k_B C / (N_A μ_B²)) = 2.82787√C with C in emu·K/(mol·Oe), or μ_eff = √(3 k_B C / (μ₀ N_A μ_B²)) = 797.73√C with C in m³·K/mol. The prefactors are computed in `fitting/models.py` from CODATA 2022 (k_B = 1.380649×10⁻²³ J/K and N_A = 6.02214076×10²³ mol⁻¹ exact; μ_B = 9.2740100657×10⁻²⁴ J/T) with μ₀ = 4π×10⁻⁷ N/A², the factor of the analyzer's own χ_SI = 4π×10⁻⁶ χ_CGS conversion, so one sample gives one μ_eff in both unit systems. Until 2026-11-15 they were the rounded literals 2.827 and 797.8, which put μ_eff 3.07×10⁻⁴ (relative) low in CGS and made SI and CGS disagree by 4.0×10⁻⁴ (SI moves −9.1×10⁻⁵).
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
    θ_mod far outside any physical range, at r² < 0).
  The plain Curie-Weiss fit is held to the same rules: C ≤ 0, θ ≥ T_min of the window, or
  θ < −T_max of it become a quality flag (`C_nonpositive`, `theta_in_window`,
  `theta_out_of_range`) and the result is `low_confidence`; μ_eff = k√C is null for C ≤ 0.
- **Modified-fit parameters that are not measurements are declined**: a parameter pinned at a
  fit bound (C at its positive lower bound — on χ/median|χ|, within three decades of 10⁻¹²; θ
  at its upper bound T_min) or with σ ≥ |value| (also σ = 0, a degenerate covariance) is
  reported null / blank with `<param>_at_bound` or `<param>_unresolved`; μ_eff goes with C, and
  any `_at_bound` voids the whole fit (the rule above). **Any declined parameter — χ₀ included —
  means no modified curve** (merge of 2026-11-19: the stricter 0.8.0 rule, "no line is drawn
  from a declined value", replaced cw-fit-window's "an unresolved χ₀ alone leaves the curve").
  The figure says `modified CW declined (<flag>)` instead.
- **Window ladder inside a window**: the ladder runs on the windowed points, a rung whose cutoff
  is at or below the window's T_min is skipped (it would refit the same points), and one
  surviving rung already gives a spread (primary + rung). A window that leaves no rung reports
  no spread (`ladder_incomplete`). Without a user window a spread needs ≥ 2 distinct rungs.
  A rung (or the primary) whose own line has **C ≤ 0** is not a Curie-Weiss measurement (1/χ
  falls across that window). It stays in `cw_ladder` with `c_nonpositive: true` (`flags` =
  `C_nonpositive` in fit_params.csv) and takes no part in the spread, like the resistivity
  ladder's bound-pinned rungs.
- **T_max ladder** (`vsm.cw_ladder_tmax_k`, CLI `--cw-ladder-tmax 30,50,100,150,200`;
  2026-11-19): the default ladder raises T_min, which asks whether θ moves when low-T rows are
  dropped. A **weak Curie tail on a diamagnetic background** asks the opposite question. With
  χ = χ_dia + C/(T − θ) and C small (a few % of free moments), 1/χ is close to linear only
  where C/(T − θ) ≫ |χ_dia|, i.e. T − θ ≪ C/|χ_dia|. Above that the temperature-independent term
  dominates and 1/χ bends away, so only **low-T windows** carry the Curie term and every T ≥ 25 K
  rung lies in the region the fit cannot describe. With `cw_ladder_tmax_k` set, rung k refits the
  points with **T ≤ cutoff_k** (T_min fixed at the data's or the window's lower edge). A cutoff
  within 20 K of T_min is a sliver and is skipped, as is one at or above T_max (that is the
  primary fit). Rungs selecting the same points are dropped. One surviving rung already gives a
  spread, because the primary is a different, wider window. Spread, `window_sensitive`
  (spread > max(3σ_θ, 2 K)) and `ladder_incomplete` follow the same rules as the T_min ladder,
  and the reported θ is still the primary fit's. Ladder entries add `tmax_k`; `fit_params.csv`
  tags the rows `theta(T<=30K)` and appends a `rung_tmax_k` column only in this mode, so the
  default layout is unchanged. A large spread here is the signal that the plain Curie-Weiss form
  does not hold over the wider windows. The cure is a narrower window, or the modified fit
  (χ₀ = χ_dia) on a low-T window, not a quoted ±.
- **MPMS bare-CSV format:** MPMS M(T) files are a bare CSV (column header on line 0, no QD `[Header]`/`[Data]`/`BYAPP` blocks). The loader recognizes "no `[Header]` and no `[Data]`" as a bare CSV and reads from line 0 (vs the QD `[Data]`-marker path). Detection has no app token, so the VSM detector uses a strong column fingerprint (`Long Moment (emu)` + `Long Scan Std Dev`). Columns `Field (Oe)`/`Long Moment (emu)` canonicalize to field/moment. The file carries no MOLWGHT/MASS, so molar mass + sample mass must be supplied (`--molar-mass`/`--mass-mg`, GUI, or pipeline options → patched onto the header); without them the analyzer returns `status="gated"`.
- **Multi-field M(T) and which ramp is THE Curie-Weiss fit** (2026-08-30): a multi-field M(T) is several temperature ramps at different held fields run back to back. The rolling-activity labeller gives them one label and the span-dominance guard then rejects the merged block (measured: the temperature span was well under the required 5.0 times the field span), so the whole sweep was discarded. `find_blocks` now attempts a **recovery pass** on any block the guard rejects: split it on the plateaus of the confounding (runner-up by span) axis and keep the pieces that pass the same guard, which isolates one held field per block. Recovery only ever examines already-rejected blocks — but note it is NOT behaviour-neutral, because a file whose `find_blocks` was previously EMPTY now gets blocks, which suppresses `segment_sweeps`' whole-frame fallback. Multi-field files therefore need a rule for **which** ramp is the reported CW fit, and neither point count nor field alone is defensible: on a real file a high-field ramp beat a low-field ramp by ONE point and silently moved θ, while the lowest-field ramps on another real file span only a narrow low-temperature range and fit to a θ several times larger in magnitude, at a clearly worse r², than the full-range ramps. The rule is therefore **two-stage**: keep only ramps covering ≥50 % of the file's temperature range (a CW fit over a truncated window is not a CW fit), then take the **lowest |field|** among them (CW wants low-field linear response; 10 T is not), size breaking ties. Single-field files have one candidate class and are unchanged.
- **Multi-field M(T): one physical field, one curve** (2026-08-31): a held-field label is decided ACROSS blocks, not per block. `setpoint_key` bins to the nearest integer regardless of magnitude, so on a real file two blocks of the SAME high-field ramp (masked medians a few parts in 10⁵ apart, on either side of a rounding edge) were labelled with two adjacent integers and drawn as two M(T) curves. `cluster_field_setpoints` (`cryosweep_core/grouping.py`) single-link-clusters the medians actually present — no bin edges to straddle — then labels each cluster with `setpoint_key(cluster median)`: cluster to GROUP, round to LABEL, so legends and CSV cells keep round numbers instead of unrounded medians. `setpoint_key` itself is unchanged (temperature setpoints ride on it). The `t_blocks` ramp split also uses `min_len=5` at this call site (module default 3 untouched): a 3-point "warming" run inside a long cooling ramp near room temperature is a noise turnaround, not a measurement. Measured effect: the gate file loses its spurious extra blocks, its duplicate label and its **only fragment**; a second real file roughly halves its block count; the MPMS oracle file is unchanged. Both defects PRE-DATE the multi-field recovery — they were computed and then discarded by the "no temperature sweep found" early return, so they were invisible rather than absent. **Not fixed by this, and not caused by it:** on that file one high-field branch has χ crossing zero many times at high temperature, so 1/χ swings between large negative and large positive values and the 1/χ panel shows vertical stripes. That is a reciprocal-of-near-zero rendering issue, independent of segmentation, and was initially misattributed to the fragments.
- **1/χ display guard** (2026-08-31): 1/χ is the reciprocal of a measured quantity, so wherever χ passes through zero the inverse diverges and a handful of noise points set the whole axis. Measured on the real multi-field file: one high-field branch has χ crossing zero **many times at high temperature** (its most negative χ a tiny fraction of the sample's typical χ) and 1/χ swings between large negative and large positive values, drawing vertical stripes across the panel and flattening every real curve onto the axis. The `inverse_chi` and `vsm_chi_t` series therefore blank 1/χ wherever |χ| < 10⁻³ × median(|χ|) **over the whole file** — the file, not the block, because the offending block is *mostly* near-zero χ so its own median is already tiny and a per-block rule never fires. **Display only:** `data['inv_chi']` and the CSV still carry every raw value, and the Curie-Weiss fit is unaffected. The threshold is deliberately loose and is NOT finely tuned — the measured drop count is identical for any rel from 10⁻⁴ to 10⁻² (about a tenth of the points on the affected file, **0** on both other real VSM files, so their gallery figures stay byte-identical); a test pins that insensitivity, because if it ever becomes sensitive the noise/signal separation has narrowed and the rule needs rethinking rather than retuning.
- **Re-mounts and repeated sessions** (0.8.0-dev): no M(H) loop or M(T) block spans a time gap longer than `StabilityCfg.max_gap_s` (see "Time gaps and loop instances" under Hall Effect). Without it, an M(H) branch interrupted by a re-mount would be joined to the rows measured after it. Each loop carries `t_start_h`, so repeated loops at one temperature are told apart by when they were measured; a warning names the gaps.
- **Curie-Weiss window ladder** (uncertainty honesty, 2026-08-10): the CW fit is repeated on T≥{25, 50, 100, 150, 200} K rungs (≥10 pts each; a rung is skipped unless its cutoff sits >20 K below T_max, and a rung that selects the same points as the full fit or a lower rung is dropped — it is not a different window); `cw_ladder` carries per-rung θ/μ_eff/σ/r²/n, and `theta_spread_k`/`mu_eff_spread` = max−min across rungs **plus the full fit** (the full fit's displacement from the rungs is the signal). Fewer than two distinct rungs ⇒ both spreads are `null`, never 0.0, and the fit carries `ladder_incomplete`: on a file measured only at 250–320 K every fixed rung used to select the full data set, giving five identical rungs and a spread of exactly 0.0 that read as "window-stable" while an independent T_min scan can move θ substantially. Spread > max(3σ_θ of the full fit, 2 K floor) ⇒ `window_sensitive` quality flag, which also halves the reported confidence. **The spread is window sensitivity, not an error bar** — it is never written with `±`. The **reported θ does not move**: the headline, the plot annotation and every exported number stay the full-window fit's θ; the ladder is context, not a re-window. GUI: `θ = <θ_full> K (full-window fit — REPORTED) — WINDOW-SENSITIVE: θ(full→200 K) = <θ_full>→<θ_200>; T≥25 K rung gives <θ_25>; spread <s> K; σ_stat <σ> K (fit scatter only, not the uncertainty on θ)`. `fit_params.csv` appends `sigma_kind` (`fit_scatter_stat` vs `window_spread`) and `flags` columns, and names the spread rows `theta_window_spread_not_an_error_bar`. Measured on a real MPMS file: every rung sits several kelvin away from θ_full, the spread is more than ten times the statistical σ, and r² stays above 0.99 at every rung — **r² cannot warn you**. A low-T-dominated fit whose rungs drift monotonically also warns that the low-T rows are likely outside the paramagnetic regime.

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
- **κ_ph power law** (capability `kappa_ph_power_fit`): κ_ph = B·Tⁿ fitted with a free exponent on the **primary ≤10 K window** (highest r², and a Tⁿ phonon power law is a low-T asymptotic concept), reported with **three** numbers, never the statistical σ alone: `n ± σ_n` (statistical), `n_spread` = max−min of n over a 10/15/20/30 K **window ladder**, and `n_loglog` from a log-log OLS on the *same* primary window with `n_method_delta = |n − n_loglog|`. On a real file the window moves n by **several tenths** and the method by **about two hundredths**, against a σ_n of well under one hundredth — and r² stays high at every rung, so r² cannot warn you. `window_sensitive` fires when `n_spread > max(3σ_n, 0.05)`; the **absolute 0.05 floor is load-bearing** (without it the rule collapses to convergence noise on exact synthetic data). **On real files this flag is EXPECTED to fire — its absence is the informative case.** `n_spread` is `None`, never `0.0`, when fewer than two rungs fitted (`ladder_incomplete`). The curve fitted is the one with the most finite κ_ph > 0 points below 10 K (zero-field breaks ties), not the widest zero-field ramp. On a real file n resolves to well under one percent of its value, at r² above 0.99. **The fit DECLINES rather than reporting a number** when the exponent pins at a search bound (`n_at_bound`, bounds [0.5, 6.0]), when the window holds a single distinct T (`degenerate_window`), or when r² ≤ 0 (the power law fits worse than a constant) — a bound is not a measurement, and a flat κ_ph below 10 K (normal wherever κ_e dominates) otherwise returns n = 0.5 with `n_spread` ≈ 1e-16, i.e. reads as a *perfectly window-stable* exponent. The capability then carries the specific reason and its numbers, and every κ_ph CSV cell is blank. `kappa_e_dominant` and `window_sensitive` do NOT decline — they describe a real fit and are spelled out verbatim in the GUI row's `flags:` clause and the CSV's `kappa_ph_flags`. The deferred `boundary_scattering_fit` stub is **distinct** — it names a specific n = 3 claim this free-n fit deliberately does not make.
- **Integrity signals (always on, independent of any plot toggle):**
  - **Thermal-gradient warning** — |ΔT|/T > 5 % on any kept row (raw `Delta Temp. (K)` column, absolute value: the ΔT sign is a wiring convention). κ there is averaged over a wide T window. On a real file it fires on a small fraction of the rows, the largest gradient at the lowest temperature. An absent column and an all-empty column behave identically (no warning, no error).
  - **Seebeck low-T sign-oscillation warning** — ≥ 5 sign changes in S between consecutive finite points below 20 K, packed into a window narrower than 5 K. The trigger is **density**, not count. On a real file: a dense cluster of sign changes within a couple of kelvin. It makes **no claim about noise**: `seebeck_std` is the instrument's repeat-scatter on one measurement, and every bracketing point on that file is more than ten σ from zero, so these crossings are **real structure**.
  - **`rrr_std`** — σ propagated from `rho_std` through the median-of-5 endpoints: `σ_endpoint = 1.2533·median(σ_point)/√k` (the √(π/2) is the median's efficiency penalty), then `σ_RRR = RRR·√((σ_hi/ρ_hi)² + (σ_lo/ρ_lo)²)`. On a real file σ_RRR is about one percent of RRR. When the ±1σ band straddles a 1.02/0.98 classification threshold, `classification` becomes `"unknown"` **and** a `classification_uncertain` warning is emitted — that warning is the disambiguator from `_classify`'s own "invalid endpoints" `"unknown"`.
  - **`zt_peak_std`** — the `zt_std` at the peak row, tracked in `_zt_peak`'s own loop (ties keep the FIRST maximum, so it is not recoverable afterwards). On a real file it is a few percent of the peak.
- **Error bands (opt-in):** `PlotSpec.error_band` (default **False**, so every existing render stays byte-identical) draws a ±1σ `fill_between` band — `alpha=0.20`, `zorder=1.5`, `gid="errband"` — on `tto_kappa_t`, `tto_seebeck_t`, `tto_zt_t` and all three `tto_summary_t` panels. `tto_wf_t` and `tto_lorenz_t` carry none: their quantities are derived and uncertainty propagation through them is deferred. On the stacked headline the ρ-panel band is drawn **after** `_rho_axis_autoscale`, at `yscale = 100·factor`, because that helper rescales `ax.lines` only and a `PolyCollection` would silently be 10⁶× too small. Exposed in the GUI as an "Error band" checkbox on those four kinds.
- **`tto_lorenz_t` plot kind** — L/L₀ vs T with a hard reference line at the Sommerfeld value 1.0. On a real disordered alloy the curve never reaches it (see the real-file behaviour below).
- **RRR** = ρ(T_high)/ρ(T_low) on the widest zero-field (|H| < 50 Oe) ramp, endpoints = median of the 5 physical points nearest each T-extreme — the same convention as the resistivity probe, modulo one documented divergence: TTO ρ is instrument-computed and sentinel-free, so the local endpoint mask is `isfinite & > 0` only (no sentinel guard, no MAD exclusion). Classification thresholds 1.02/0.98 → metallic/insulating/non_monotonic/unknown.
- **Rows carrying a non-zero `Error (code)`** are KEPT (their values are physically continuous), counted into `n_error_rows` and surfaced as a warning — never silently dropped. Rows with κ ≤ 0 ARE dropped (unphysical sentinel) with a counted warning.
- **Real-file behaviour** (measured on a real thermal-transport file, not distributed with the source): one long zero-field cooling curve, a few error rows kept; a low RRR → `metallic` (the reported RRR uses the 5-point median endpoints — the raw-extrema ratio differs and is NOT the reported value); **L/L₀ is non-monotonic — moderate at the LOWEST T, a pronounced peak at a few tens of kelvin, lower again at room temperature**, i.e. its minimum sits at the bottom of the range, it does not fall monotonically from the peak, and it **never reaches 1** anywhere on this file (so the lowest-T value is *not* "near-Sommerfeld" — the elastic/WF regime is simply not attained even at the lowest temperature). The L/L₀ peak does **not** track a κ maximum (κ and κ_ph peak at much higher temperatures): this is a heavily disordered alloy (low RRR) whose ρ rises only weakly across the whole range, so L/L₀ = κρ/(L₀T) ≈ **κ/T** up to that slow drift: κ/T peaks a few kelvin below the L/L₀ maximum and the residual ρ(T) rise carries the maximum up to where it is observed. (κ_ph/T peaks at the same temperature as κ/T, so quoting the phonon term instead of κ/T would wrongly suggest it is doing the work.) Phonon-dominated throughout; κ_ph never negative here. ZT **rises monotonically to its largest value at the highest measured T — no interior maximum in range**; PF is reported at T_high.
- **ZT "peak" honesty flag:** `summary.zt_peak`/`zt_peak_t_k` are the max valid ZT across all curves and its T. When that maximum sits at either end of the measured T range (the sweep simply stopped, as on a real file) `summary.zt_peak_at_edge` is `True`, the CSV carries a `zt_peak_at_edge` column and the GUI row reads "ZT peak (at T range edge)" — a boundary maximum is not an observed peak.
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
- **Resistivity column units** (KNOWN-ISSUES 52): MultiVu writes `Bridge N Resistivity` and `Bridge N Std. Dev.` in the sample's configured unit (`INFO, <unit>, SampleN Units`) — `Ohm-cm` as readily as `Ohm-m`. The unit is read from each column's own label (raw name, so `µ`/`Ω`/`·` survive) and converted by one table, `io.columns.rho_factor`: ρ[Ω·cm] = f·ρ[unit] with f = 100 (Ω·m), 1 (Ω·cm), 10⁻³ (mΩ·cm), 10⁻⁶ (µΩ·cm), 10⁻¹ (mΩ·m), 10⁻⁴ (µΩ·m); ρ_xx[Ω·m] = f/100·ρ[unit]. The std column is converted by its own label, not assumed to share ρ's. An unrecognised or missing unit has no factor: ρ, ρ_xx and the instrument σ decline rather than assume Ω·m.
- **RRR** (residual resistivity ratio): RRR = ρ(T_high)/ρ(T_low) on the widest zero-field (|H|<50 Oe) ρ(T) ramp; endpoints = median of the 5 physical points nearest each T-extreme. Higher = cleaner sample. Two rules (2026-11-14, owner decisions on the CLI review):
  - **Superconductor:** when the ramp carries a detected resistive transition the denominator is the **normal state just above it**, ρ_N = median of the 5 lowest points with T ≥ T_c^onset + (T_c^onset − T_c^zero) (one transition width above onset; 1.1·T_c^onset when the zero crossing is unresolved). Dividing by the zero-resistance floor gave RRR = 86.7 on the superconductor example, a ratio to noise; against ρ_N at 10.8 K it is 1.08. `rrr_basis` says which: `lowest_t` or `normal_state_above_tc`; `rrr_t_low` is the denominator's temperature.
  - **Partial ramps decline:** the ratio is an RRR only when the ramp reaches T ≤ 20 K and T ≥ 250 K. Otherwise `rrr` and `rrr_std` are null, `rrr_declined = "partial_ramp"`, and the endpoint ratio is reported under its own name, `rho_ratio` = ρ(`rho_ratio_t_high`)/ρ(`rho_ratio_t_low`) (figure annotation: "ρ(298 K)/ρ(82 K) = …"). The RRR capability is then not applicable and names the ramp.
- **Magnetoresistance (legacy, one branch)**: MR% = [ρ(H_max) − ρ(0)] / ρ(0) × 100 per field loop on the widest ramp; ρ(0) interpolated at H=0 over the loop's physical points. Flagged low-confidence when ρ(0) < noise floor. It contains any odd-in-field signal the contacts pick up; `mr_odd_contaminated` says when that odd part is resolved (next item) — the field is kept unchanged, never silently replaced.
- **Field symmetrisation of longitudinal channels: pickup, hysteresis, choice of ρ(0)** (`symmetrization` on every ρ(H) loop; capability `mr_field_symmetrization`; code `analyzers/field_symmetrization.py`).
  - *Why.* Voltage contacts that are not exactly opposite each other pick up a fraction α of the Hall voltage, R = R_xx(B) + α·[R₀B + R_s·M(B)]. In a ferromagnet the pickup is odd under (B, M) → (−B, −M) and hysteretic, so plain field-sorted symmetrisation of one branch does not remove it — at a given B the two branches are in opposite magnetic states. The pickup can therefore reverse the sign of the one-branch MR (`rho_mr_fm_synth.dat` is built that way).
  - *Branch pairing.* `main` = the sweep that runs from one field extreme to the other (+B_max → −B_max in the usual protocol); `comp` = the opposite-direction branch: the return sweep after it, completed — only for fields the return does not reach — by the virgin curve before it (flag `virgin_branch_paired`; below the coercive field the virgin state is not the mirror of the main branch, so the low-field even curve is approximate there, while the MR at saturating fields is exact). Each reading is paired with its time-reversal mirror:
    E(B) = [R_main(B) + R_comp(−B)] / 2,   O(B) = [R_main(B) − R_comp(−B)] / 2,
    with R_comp linearly interpolated at −B (a mirror that misses the comp range by < 0.1 % of max|B| — setpoint jitter at ±B_max — counts as inside; no other extrapolation). Without hysteresis this reduces to ordinary symmetrisation, so one code path serves paramagnets and ferromagnets.
    The zero-field baseline is the same pairing at B = 0 (0.8.0, R9; `resistivity.mr_rho0_baseline`, CLI `--mr-rho0`):
    **ρ(0) = [R_down(0) + R_return(0)] / 2** (default `remanent_pair`) — the time-reversal pair of remanent states. For the loop 0 → +B_max → −B_max → 0, R_down(0) is the descending branch (+B_max → −B_max) at B = 0, and R_return(0) is the return branch (−B_max → 0) at its arrival at B = 0: its first measured reading at |B| ≤ tol, i.e. the end of the sweep. **R_down(0) by interpolation** (default, `resistivity.mr_rho0_down = "interpolate"`, CLI `--mr-rho0-down`): with B_a > 0 > B_b the two consecutive down-branch readings that bracket 0,
    R_down(0) = R(B_a) + (0 − B_a)/(B_b − B_a) · [R(B_b) − R(B_a)],
    where B_a, B_b are **consecutive** readings in time order, accepted when |B_a − B_b| ≤ 1.5·ΔB₀ (ΔB₀ = the local main-branch field step near 0 T, the same step the auto tolerance uses) (`rho0_readings[].how = "bracket"`, with `between_fields_oe`, `between_values`, `between_times_s`); a reading at exactly 0 T is used as is. One method, no switch: when the nearer reading lies within tol the interpolation is nearly that reading and ρ(0) counts as measured; when neither does (a coarse grid that misses 0 T) ρ(0) is still interpolated, `rho_zero_field_source = "interpolated"` with flag `rho0_interpolated`. Declined only when there is no such pair: a gap around 0 wider than 1.5 steps (`rho0_down_gap_at_zero`; never bridged) or no sign change on the branch (`rho0_down_no_bracket`); never extrapolated. Why: below the ordering temperature the down reading nearest 0 T can already sit past zero (e.g. −0.04 T) where ρ(B) on the down branch is steep, so taking it as R_down(0) biases ρ(0) and every MR value. `"nearest"` keeps that reading (with the flagged per-branch interpolation when none is within tol). Where a down reading sits at 0 T, or ρ(B) is flat near 0 (above the ordering temperature), the two agree. `rho0_down_method` names the method used. For a loop that starts towards −B_max the full branch is the ascending one and the return descends; the pair is the same two remanent states. **The virgin branch is never used for ρ(0)** (it starts demagnetised, not remanent). Readings at |B| ≤ tol after the return's arrival (a dwell at 0 T, while the remanence relaxes) are not the mirror of the down branch's mid-sweep reading and are not used. The option `main_post_mean` keeps the pre-0.8.0 rule: on each of the two branches the reading nearest 0 Oe. On a loop that sweeps through 0 T without a dwell the two rules pick **the same two readings** and give the same ρ(0); they differ when a branch has several readings within tol (a dwell, or a finer approach step than the main branch's). Through the analyzer a hold at 0 T after the return is cut off by the sweep segmentation, so on files with the usual protocol the two baselines agree. Both values are reported per loop, side by side and never merged: `rho0_remanent_pair`, `rho0_main_post_mean`; the one used is `rho_zero_field`, named by `rho0_baseline`, with the readings behind it in `rho0_readings` (`branch`, `time_s`, `field_oe`, drift-corrected `value`, `value_uncorrected`, `how` = `measured` | `interpolated` | `bracket` | `held`). **return(0) is the return SWEEP's reading (main value) and the 0 T end reading gives a band** (owner decision: both, swept is main). A return scan often ends with its last swept reading a little short of 0 T and then one reading at 0 T taken after the magnet stopped. That end reading is recognised by its field step: a sweep at constant rate and reading cadence advances by its own step ΔB_r (median of the return's last steps); an arrival at |B| ≤ tol whose step from the previous reading differs from ΔB_r by more than 25 % came after the stop. Then return(0) = the last swept reading, **held** (not extrapolated; `how = "held"`, its field in `field_oe` and in `rho_zero_field_max_abs_oe`), accepted at most 1.5·ΔB₀ from 0 (the down(0) bracket rule) or declined (`rho0_return_swept_beyond_bracket`). The second value ρ₀,end0 = [R_main(0) + R_end(0 T)]/2 is reported beside it: `rho0_end0`, `rho0_band_min`/`rho0_band_max`, `rho0_end_reading_rel_diff` = ρ₀,end0/ρ₀ − 1 (flag `rho0_end_reading_differs` above 0.5 %), `rho0_end_reading`, `mr_percent_end0`, `mr_percent_at_max_field_end0`, and per loop `mr_percent_at_common_field_end0`. Figures, the common-field scalar, MR(T) and Kohler use the main value. Like a dwell reading, the end reading is not the mirror of a swept reading and is left out of the pairing. When the return reaches 0 T on its own step there is no end reading: the two coincide (band zero). Why both: below the ordering temperature the stopped reading can sit several % above the swept curve (a stop transient or a sweep offset; not settled).
  - *Drift.* Before pairing, a linear time drift is fitted from readings repeated in the same saturated state: R = f_side(B) + k·(t − t̄) on |B| ≥ `mr_drift_bmin_oe` (default 1 T), f_side a quadratic per field sign shared by the ≥ 2 branches that visit that side (degree lowered when under-determined). k (`drift_per_hour` ± `drift_sigma_per_hour`) is removed from every reading; the corrected values are referred to the loop's mean time t̄. No `Time Stamp (sec)` column, or no side visited twice at saturation → `drift_not_estimable`, no correction (never a guessed rate). Raise `mr_drift_bmin_oe` above the closure field of hard magnets.
  - *ρ(0).* **ρ(0) = [R_main(0) + R_return(0)] / 2 from measured zero-field readings** of opposite remanent state, so the odd part cancels (`rho_zero_field_source = "measured"`). A reading counts as zero-field at |B| ≤ tol, where by default **tol = min(½·ΔB₀, 500 Oe)** per loop and ΔB₀ is the median main-branch field step among the readings nearest 0 T. A reading within half a step *is* the sweep's zero-field point. The 500 Oe cap keeps coarse loops honest: a coarse loop whose readings nearest 0 T lie a few hundred Oe away gets 500 Oe. A fine-step soft-magnet loop with 10 Oe steps gets 5 Oe, so a reading already past its coercive field (e.g. +40 Oe at H_c = 20 Oe) cannot pass as a zero-field reading of the opposite remanent state. A number in `mr_zero_field_tol_oe` overrides the rule. The tolerance used is reported per loop as `zero_field_tol_oe`, and `zero_field_tol_source` says whether it is `auto` or `config`. The larger |B| actually used is reported as `rho_zero_field_max_abs_oe`. Fallback when a branch has no such reading: that branch is interpolated to B = 0 **on its own** (each keeps its remanent state), flag `rho0_interpolated`. E(B) is never interpolated across B = 0: between the coarse low-field mirror readings it cuts through the reversal and the low-field cusp (that alone can move the high-field MR noticeably). A branch neither reaching nor bracketing 0 (e.g. a return that stops at −0.6 T), or a down bracket declined as above → `rho0_unavailable`, and with the default baseline also `rho0_remanent_pair_missing`; `rho0_readings` lists the reading that was found and `reason` names the missing branch. The odd diagnostic stands, the MR is not reported. **There is no fallback to `main_post_mean`**: it needs a zero-field value on the same two branches, so it is missing whenever the remanent pair is, and the virgin branch is not a substitute (gate, never guess). **One exception, owner decision: the pre-loop fallback.** Where the remanent pair is missing (default baseline only), ρ(0) of THAT loop = the mean of the zero-field reading(s) taken before the loop: the readings that lead the loop's acquisition at |B| ≤ tol, before the field first leaves zero (on a 0 → +B → −B → 0 loop, the zero-field-cooled reading the virgin sweep starts from). Guard: each must be at the loop's held temperature (median of the full branch) within the loop's own temperature tolerance (`hall.temp_interval`, the loop-instance rule), else declined with `rho0_preloop_off_temperature`. Flags `rho0_preloop_fallback` and `rho0_remanent_pair_missing` (no `rho0_unavailable`); `rho0_readings` holds the reading(s) with `branch = "pre_loop"`, `how = "measured"` and `temperature_k`; drift-corrected like every other reading (`value`; `value_uncorrected` beside it). The loop then counts as an even-basis point (scalar, MR(T), Kohler), flagged. Its band is the one value (`rho0_end0` = ρ(0), no end reading). The figure note names such loops in one clause, "ρ(0) pre-loop for 2 K". Caveat: the pre-loop state is the demagnetised (virgin) one, not a remanent state, so below the ordering temperature it need not equal the remanent pair; no such reading, or no temperatures → declined as above. Every other loop keeps the remanent pair. **Drift extrapolation (owner decision "Corrected, band + flag").** The drift is fitted on the saturated readings (|B| ≥ b_sat, default 1 T); their time span is the drift-fit window. A ρ(0) reading taken outside that window by MORE than its own branch's sweep time from b_sat to 0 (b_sat / median |dB/dt| of that branch: down, return or the pre-loop's virgin run) carries an extrapolated drift correction. ρ(0) keeps the corrected value; `rho0_uncorrected` is the same ρ(0) with those readings uncorrected (in-window readings stay corrected), the band `rho0_band_min`/`rho0_band_max` spans both, flag `rho0_drift_extrapolated`, `rho0_drift_rel_shift` = ρ₀,uncorr/ρ₀ − 1, and the MR by it: `mr_percent_at_max_field_uncorrected`, per loop `mr_percent_at_common_field_uncorrected`. Why the threshold: a normal return(0) comes after the last saturated reading by just the continuing sweep from −b_sat to 0, so it is not flagged; a pre-loop reading before a hold, or a reading after a long stop, is.
  - *Gross readings in the drift fit, and the backstop.* The drift fit is an unweighted least-squares fit, so a few gross readings (spikes hundreds of times the median, or a run of consecutive high readings) can steer the fitted k, and with it every corrected reading, ρ(0) and E(B). The fit is therefore clipped with cryosweep's outlier rule (median ± k·1.4826·MAD, k = `quality.outlier_k`, the rule of `quality.exclude_outliers`) applied to the fit's **relative** residuals r = (R − R_fit)/|R_fit|: readings with |r − median(r)| > k·1.4826·MAD(r) are left out and the fit is repeated until the marked set is stable (at most 30 fits). A fit on fewer than 8 readings is not clipped (MAD too unstable, as for `exclude_outliers`). Relative, because the scatter of a resistance grows with ρ: in absolute units a large-MR loop's high-field readings would look like outliers. **The marked readings leave the drift fit only**: E(B), O(B), ρ(0) and the drawn loop keep them, so a spike stays visible in the MR curve. They also leave the drift-fit window that decides `rho0_drift_extrapolated` (the window is the time span of the readings the fit keeps), so marked readings at an end of the window narrow it. When the clip leaves a degree's fit under-determined (too few kept readings, or rank-deficient), the next lower degree is fitted, as for an under-determined unclipped fit, and `reason` names the clip and its count; with no degree left the drift is `drift_not_estimable` with `drift_fit_outliers_excluded` and the count, no correction (sparse loops only). The loop then carries the flag `drift_fit_outliers_excluded` and the count in `drift_fit_outliers_excluded`; `reason` names it. Caveat: the clip rests on the drift model; where the drift is not linear in time, or a loop is hysteretic above b_sat, it can also mark good saturated readings (the fit then follows the majority). Nor does it catch a long run of high readings at the late end of the window: the linear time term absorbs such a run as drift, so its residuals stay inside the band. Backstop: raw readings are > 0 after the physical mask, so a drift-corrected value ≤ 0 means the drift correction failed. When a drift-corrected reading behind ρ(0), the 0 T end reading (behind `rho0_end0` and the end0 MRs) or E(B) at any field (the top field, any common field) is ≤ 0, ρ(0) and every even-basis MR are declined (null, flag `mr_nonpositive_declined`, with `rho0_unavailable`); `rho0_readings` keeps the readings as evidence. Only when the backstop fires is an alternative baseline (`rho0_remanent_pair` / `rho0_main_post_mean`) built on a non-positive reading null too; otherwise an alternative baseline is not checked on its own. The separation and its odd diagnostic stand, and so do the raw one-branch values (`mr_percent_at_max_field`, and the common-field MR with `mr_common_field_basis` = `raw`), which are not built on the drift-corrected readings. No other value is put in the place of the declined ones.
  - *MR.* MR(B) = E(B)/ρ(0) − 1 on the measured main-branch fields (`field`, `rho_even`, `rho_odd`, `mr_percent`); `mr_percent_at_max_field` = MR at b = the largest |B| reached on both signs, averaged over +b and −b (`max_abs_field_oe` = b; `one_sided_even_part` when E exists on one sign only).
  - *Odd part as a diagnostic.* `odd_max_abs` = max|O|, `odd_fraction` = max|O|/ρ(0), `noise_fraction` = σ/ρ(0) with σ = 1.4826·MAD(Δ²R_main)/√6 (single-reading scatter from robust second differences along the sweep). The odd part is **resolved** (`odd_significant`, and `mr_odd_contaminated = true` on the legacy MR) when ≥ 2 readings have |O| > 3σ/√2 + ½·(linear-interpolation bound of the comp branch, |f''|/2·(x−a)(b−x)) — so the chord error of a coarse return branch through a curved even MR is not mistaken for pickup.
  - *Gates (decline, never guess).* Unipolar sweep (either polarity below 50 % of max|B|) → `applicable: false`, flags `unipolar`, `odd_not_removed`, `mr_odd_contaminated = null` (unknown, not clean). No return sweep after the full branch (`no_return_branch`): the virgin curve alone is not the mirror. More than one loop in a loop instance (`multiple_loops_in_group`): the branches cannot be paired unambiguously. The separation runs per *loop instance* — the field-sweep Hall rule ("Time gaps and loop instances"): a new instance starts at a time gap, a field sweep at another temperature, or a temperature excursion > `hall.temp_interval` between two sweeps at the setpoint. A setpoint measured in several instances is separated on the instance that holds the widest ramp (the one the legacy one-branch MR comes from), reported as `mr_loop_index` of `n_loops_at_temperature` with flag `repeat_loop_at_temperature`; branches of different instances are never paired. Repeated loops back to back with nothing between them are one instance and still decline. Fewer than 3 mirror pairs (`no_mirror_overlap`).
  - *Checked against an independent implementation of the same formulas;* the remaining differences come from the end-point convention (clamping E(−B_max) to the last strictly paired field of a coarse return branch).
  - *Off switch.* On by default. `resistivity.mr_symmetrization = false` (CLI `--no-mr-symmetrization`) turns it off. Every loop then carries `symmetrization.applicable = false` with flag `disabled_by_user`, `mr_odd_contaminated` is null (unknown), and the capability says the user disabled it. The one-branch MR is unchanged.
  - *Not done here (see ROADMAP):* the butterfly flag (magnon-MR cusp following B·M), dropping the first reading after a temperature change, an MR-vs-T plot of the even value, and per-loop excitation checks.
- **MR at a common field** (0.8.0; `resistivity.mr_field_T`, CLI `--mr-field TESLA`). MR(H_max) of loops that reach different fields (±8 T at low T, ±5 T above) is not comparable across temperature: for MR ∝ B² it changes by (8/5)² = 2.56× where H_max changes. Every loop's MR is therefore also evaluated at one field B_c:
  - B_c = `mr_field_T`, or by default **B_c = min over loops of b_reach**, b_reach = the largest |B| the loop's basis reaches (the even part's `max_abs_field_oe` — reached on both signs — when the loop was separated, else the one-branch `max_abs_field_oe`). Result: `data.mr_common_field_T`, `mr_common_field_source` (`auto` | `config`).
  - A loop with b_reach ≥ (1 − 0.05)·B_c (the Hall `fit_bmax` tolerance) is evaluated at **b = min(B_c, b_reach)**, reported per loop as `mr_common_field_T`. Below that it is **declined**: `mr_percent_at_common_field = null`, `mr_flags = ["mr_field_short"]`, and a warning. Nothing is extrapolated: b must lie inside the readings on every side used (a reading within 0.1 % below b counts, setpoint jitter).
  - Even basis (`mr_common_field_basis = "even"`; owner decision R9): **MR_c is the even value of the genuine time-reversal pair(s) only.** On 0 → +B → −B → 0: MR_c = E(+b)/ρ(0) − 1 with E(+b) = ½[R_down(+b) + R_return(−b)] (`mr_common_field_pairing = "down+return"`; `up+return` for a loop run the other way). The −b side, whose mirror at +b comes from the virgin curve (`symmetrization.pair_source = "virgin"`), is never used. A closed loop +B → −B → +B has a genuine pair on both signs and averages them, MR_c = ½[MR(+b) + MR(−b)] (`both_pairs`). No genuine pair reaching b → declined, `null` with flag `mr_no_time_reversal_pair` and a warning. Each side is linearly interpolated in |B| over the genuine points of `symmetrization` (`field`, `mr_percent`, `pair_source`) and divides by `symmetrization.rho_zero_field`, the ρ(0) of the array. Before this rule the scalar was the ±b average including the virgin-paired side; below B_max that differed from the one-pair value (above T_c, or at b = B_max where both sides pair the same turning-point readings, the two agree). The MR(T) figure draws this scalar; the odd value `mr_odd_percent_at_common_field` is still ½[O(+b) − O(−b)].
  - Two ρ(0) per loop, never mixed: `rho_h_curves[].rho_zero_field` (`rho_zero_field_basis = "one_branch"`) is the one-branch baseline — ρ interpolated at H = 0 on the widest ramp, carrying that branch's remanent odd pickup — used by `mr_percent_at_max_field`, the raw MR(H) curve and `mr_raw_percent_at_common_field`; `symmetrization.rho_zero_field` is the even baseline used by `symmetrization.mr_percent`, `mr_percent_at_common_field` (even basis) and `mr_odd_percent_at_common_field`. Raw basis (`"raw"`, loop not separated): MR_c = [ρ(s·b) − ρ(0)]/ρ(0)·100 on the widest ramp, s = the sign of the field the one-branch MR is taken at, ρ(0) as for the one-branch MR. At b = H_max the raw value equals `mr_percent_at_max_field`.
  - Also reported at the same b, for display: `mr_raw_percent_at_common_field` (the raw formula) and, on separated loops, `mr_odd_percent_at_common_field` = ½[O(+b) − O(−b)]/ρ(0)·100 (the odd pickup as a percentage of ρ(0)). `mr_percent_at_max_field` is unchanged.
- **MR(T) at fixed fields** (R14, display; `PlotSpec.mr_fields_T`, CLI `--mr-fields 1,3,5`): on `resistivity_mr_pct_t`, one series per field b, MR_b(T) is **the common-field scalar evaluated at b** (`resistivity._mr_even_at`, above: the genuine time-reversal pair(s) only, both pairs averaged on a closed loop, never the virgin curve), but with no 5 % tolerance: a loop with no genuine pair reaching b (within 0.1 % setpoint jitter) gives no point. At b = B_c it equals `mr_percent_at_common_field`. Loops without an even part (not separated, or no ρ(0)) give none.
- **Kohler plot** (R14, display; plot kind `resistivity_kohler`): Kohler's rule states that for a single band with one scattering time the MR depends on field and temperature only through ωτ ∝ B/ρ(0):
  Δρ/ρ(0) = F(B/ρ(0)),
  so MR curves taken at different temperatures collapse onto one curve when plotted against B/ρ(0). The figure plots the even MR (%) against B/ρ(0) in T/(μΩ·cm), one series per loop: at each |B| of a genuine pair the same scalar as MR(T) at fixed fields (both pairs averaged on a closed loop), ρ(0) = the loop's even zero-field baseline (`symmetrization.rho_zero_field`, the remanent pair by default). **Caveat: Kohler scaling assumes one carrier type with one scattering rate.** Two or more carrier types (compensated or multiband metals, semimetals), a temperature-dependent carrier density, or field-dependent magnetic scattering violate it, so a failure to collapse is a statement about the band structure or scattering, not a defect of the data; nor does a collapse over a narrow B/ρ(0) range prove a single band. Virgin-paired points (below) are never plotted. No scaling fit is made.
- **Display binning of field loops** (R11, `field_grid`): each sweep branch is averaged into bins centred on one grid c = 0, ±s, ±2s, … (steps per |B| segment) shared by both field signs; a reading on a bin edge goes to the smaller |c| on both signs. An even/odd part drawn at the main-branch fields B pairs down(B) with return(−B), so its bin at +c averages the pairs down(+c′)/return(−c′) with c′ in that bin — the same cut as at −c. Each point is drawn at the **mean measured |B|** of its bin (over all readings of the curve in that |B| bin, both signs), with the sign of its side, so the +B and −B points of a pair share one |B| and a bin holding a single reading 0.04 T below the grid value is not moved onto the grid value (that would shift a steep low-field feature). A reading at exactly B = 0 stays its own point. A grid step finer than the measured step is raised to it. Display only: fits and exports keep every reading.
- **MR(H) display: how the mirrored points are made** (R13, owner default 2026-11-21; `PlotSpec.mr_display`, CLI `--mr-display`). The even part is computed at the main-branch fields B as E(B) = ½[R_main(B) + R_comp(−B)] (above). Only some of those pairs are genuine time-reversal pairs. With the usual protocol (virgin 0 → +B_max, down +B_max → −B_max, return −B_max → 0) the return branch covers −B_max ≤ B ≤ 0, so the pair down(+B)/return(−B) exists for every B ≥ 0, while down(−B) can only be paired with the virgin curve at +B, which is not the mirror state below the coercive field (`virgin_branch_paired`). The figure therefore marks a point *genuine* when the analyzer's `symmetrization.pair_source` is `return` (older JSON without it: when −B lies on the return run, same run rule as the separation). **Coarse return branch** (`pair_source = "return_gap"`, flag `return_gap_pairs_declined`): a mirror value interpolated between two consecutive opposite-branch readings more than 1.5 of that branch's own local steps apart — the down(0) bracket rule — is not a measured pair and is never used (scalar, MR(T), Kohler, every display), unless the mirror field is itself a reading. A *uniformly* coarse return is not a hole: its pairs are genuine and kept (see the switching flag under both_pairs below). Loops without an even part follow the round-6 rule in every display mode: left out and named in the note above the figure, or drawn hollow + dashed with `mr_raw_fallback`.
  - **mirrored** (default where a loop was separated and `mr_parts` is the default): the genuine points E(b), b = |B|, are drawn at +b **and copied to −b**: E(−b) := E(+b). The curve includes the vertex B = 0: the zero-field pair of the ρ(0) baseline (down(0) with the return's arrival at 0), whose even value is ρ(0) itself, so MR_even(0) = 0 by definition — added when no main-branch reading sits at exactly 0 T (e.g. down(0) interpolated). The −B half is therefore not a second measurement; the figure says so in a caption under the plot ("Points at −B are mirrored from +B: the even part is symmetric by construction (one measured pair, down(+B) and return(−B), per |B|)", shortened on narrow canvases, never dropped). With one measured pair per |B| the even part is defined once per |B|; drawing it at −B is its extension as an even function, not a second measurement, so the mirror adds no information (and the mirrored half cannot show drift or noise between the two signs — use `both_pairs` on a closed loop for that).
  - **half**: the same genuine points on B ≥ 0 only, no copies and no caption.
  - **both_pairs**: on a closed loop (+B_max → −B_max → +B_max) the return run covers every −B, both pairs down(+B)/return(−B) and down(−B)/return(+B) exist, and E is drawn as measured on both signs (two independent pairs per |B|; their difference is the residual drift/noise). A loop with only one pair per |B| is drawn mirrored, with the caption, and the figure carries the flag `both_pairs_one_pair_mirrored` (and a warning).
    - **Pairs interpolated across the switching** (flag `both_pairs_interp_across_switch`, owner decision 2026-11-22: flag, do not drop). The mirror value R_comp(−B) is linearly interpolated between the two opposite-branch readings that bracket −B. When that bracket is the opposite branch's switching — its steepest step, |ΔR_j| = max over consecutive readings, counted as a switching only when |ΔR_j| ≥ 4 × the branch's median |ΔR| (a smooth, non-hysteretic branch has none) — and −B is not itself a reading, the interpolation cuts through the reversal and the even value carries the uncancelled odd (Hall pickup) part of the jump. Example: a 0.625 T return against a 0.25 T down branch; the mirrors of −0.5 and −0.25 T sit between the return readings at 0 and +0.625 T, across +H_c, and the even part shows a spike of ≈ +1 % where the truth is −0.5 %. These are genuine pairs on a coarse return, not a hole, so they are kept; the analyzer names them per curve (`symmetrization.interp_across_switch_oe`, the main-branch fields, and the flag in `symmetrization.flags` / the `symmetrization_flags` CSV column), and the both_pairs figure draws an × over them with a note ("×: mirror interpolated across the return's switching") plus a `MR display:` warning. Only `pair_source = "return"` points are flagged. Remedy: measure the return finely through ±H_c.
  - **lines_even** / **stacked**: the genuine even (and odd) points at their measured sign, with the raw branches as thin lines, or the odd part / ρ(0) in a second panel sharing B. **measured**: the pre-R13 figure (every main-branch point, virgin-paired ones included).
  Display only: exports and the JSON keep every main-branch value of `symmetrization`.
- **Metal vs insulator**: sign of robust dρ/dT — metallic if ρ(high-T) > ρ(low-T), else insulating.
- **Power-law / Fermi-liquid fit**: ρ = ρ₀ + A·Tⁿ on the metallic low-T (≤30 K) ramp (n≈2 Fermi liquid, n≈5 phonon Bloch-Grüneisen limit); residual ρ₀ = intercept. The fit normalizes ρ before `curve_fit` so it is scale-invariant (geometry vs instrument units give the same n/r²).
- **Generic linear fit**: slope/intercept/r² over the low-T window.
- **Resistive superconducting Tc** (capability-gated, per ρ(T) ramp): normal-state ρ_N = median ρ over the top-20%-of-T plateau (finite ρ>0, ≥5 pts); reported only when min ρ over the bottom 10% of T < 2%·ρ_N and ρ_N > noise floor. Criteria = first upward crossings from the low-T side: T_c^onset (90%·ρ_N), T_c^mid (50%, THE Tc), T_c^zero (10%). Low confidence when the drop spans <5 points or plateau CV > 20%. **Narrowness gate** (integrity): declines (reports nothing) when the onset→zero span exceeds 0.5×T_c^mid — a real transition is narrow, whereas a clean non-SC metal's steep Bloch-Grüneisen falloff (high RRR, low Θ_D) coasts below the 2%·ρ_N floor without one; only applied when the plateau is trustworthy (CV ≤ 20%), so a noisy-plateau transition stays low-confidence rather than being wrongly declined.
- **Robustness**: all computations filter to finite ρ>0 first (raw files contain negative/sentinel rows).
- **User power-law window** (0.8.0, `resistivity.power_law_fit_min_k` / `power_law_fit_max_k`, CLI `--rho-fit-tmin` / `--rho-fit-tmax`, GUI "Power-law window"): the low-T fits use only T_min ≤ T ≤ T_max of the zero-field ramp (a bound left unset keeps its automatic value: no lower bound, 30 K). The resistive-transition gate (T ≥ T_c^onset) still applies inside it. The cutoff ladder then runs inside the window: rungs T ≤ T_lo + f·(T_hi − T_lo), f ∈ {0.25, 0.5, 0.75}, plus the primary T ≤ T_max, where T_lo/T_hi are the lowest/highest fitted temperatures. Unset, the automatic window and absolute rungs are unchanged. Use it when an artefact (a contact step, a thermometry glitch, an upturn) sits inside the automatic window. A window that is not a valid range is ignored with a warning; one that leaves < 4 points gives no power law and a warning naming the keys. `power_law.fit_range` says which temperatures were fitted.
- **Power-law cutoff ladder** (uncertainty honesty, 2026-08-10): the ρ = ρ₀ + A·Tⁿ fit is repeated at cutoffs T ≤ {10, 15, 20, 30} K (primary = the shipped ≤30 K fit, byte-identical); `power_law_ladder` carries per-rung n/σ/r²/n_pts and `power_law_n_spread` = max−min. Spread > max(3σ_n, 0.05 absolute floor) ⇒ `window_sensitive` flag — **window sensitivity, not an error bar** (measured: dc-ρ n moves 0.269 ≈ 20× the pcov σ 0.013 between the 10 K and 30 K cutoffs). `window_sensitive` does **not** revoke the `power_law_fit` capability (`n_at_bound` and `rho0_unresolved` still do). **A declined fit (`n_at_bound` / `n_unresolved`) publishes nothing** (2026-11-14): `power_law.params` and `power_law.sigma` are null in JSON and the fitted numbers sit under `power_law.withheld` (the Hall pattern); `report` prints the reason, never n. GUI row uses the TTO idiom: `n ≈` to 1 dp when sensitive, no `±`, a `flags:` clause, `σ_stat` last and qualified. `.derived.csv` carries `power_law_n_sigma`, `power_law_n_spread` and `power_law_flags` in the same row as `power_law_n`, so the exported number never travels bare.
- **RRR σ** (2026-08-10): σ_RRR = RRR·√((σ_hi/ρ_hi)² + (σ_lo/ρ_lo)²), endpoint σ = 1.2533·median(instrument ρ-std of the k=5 endpoint rows)/√k (1.2533 = √(π/2), the median-vs-mean standard-error factor). It is **instrument-derived**, not a fit σ — it is labeled as instrument noise wherever it is shown (`RRR ± σ (σ_inst — instrument noise; excludes ramp/endpoint choice)`) and it excludes the dominant systematic, which is *which ramp and which endpoints*. Uses the instrument std columns (`rho_std_bridge{N}` in its header's unit / `rho_std_ch{N}` Ohm-cm) on the same widest-ramp rows as RRR itself; scale-invariance of the ratio makes it valid for geometry-ρ too. `None` (never NaN) when std columns are absent; exported as `rrr_std`.
- **Geometry-unset warning** (2026-08-10): header `SampleN Cross Section = 1` / `Length = 1` means the user never set geometry in the PPMS software, so when `rho_source = "instrument_column"` the ρ column is resistance × an arbitrary factor. The analyzer keeps reporting but warns: **ratios (RRR, MR%) are unaffected** (verified — RRR is 18.5227 under none / partial / full geometry); **absolute ρ and the power-law residual ρ₀ are scale-arbitrary**. Remedy: enter width/thickness/length, which switches `rho_source` to `"geometry"`. Partial geometry still falls back to the instrument column by design.
- **Activated transport (Arrhenius fit)** (2026-09-05, capability `activated_transport`): on an insulating zero-field ρ(T) ramp, OLS of ln ρ vs 1/T gives ρ = ρ₀·exp(E_a/k_BT) with **E_a = k_B × slope, reported in meV as measured**. **The factor-of-two trap is the whole point of this fit's design**: for *intrinsic* conduction ρ ∝ exp(+E_g/2k_BT), so the band gap is **E_g = 2·E_a** — but for *extrinsic* conduction the activation is a donor/acceptor level and the factor is 1 (or ½ under compensation), and **transport data alone cannot tell the regimes apart**. People have published half-gaps as gaps and gaps as half-gaps because a script silently multiplied (or didn't). The analyzer therefore never converts silently: the only gap field anywhere — JSON, CSV, figure, GUI — is named `e_g_assuming_intrinsic_mev`, so the assumption travels with the number. The figure annotation spells it out: `E_g = 2·E_a (only if intrinsic)`.
  - **Window ladder** (same honesty idiom as the power-law/κ_ph ladders): the fit repeats on T ≥ quantile-{0, 25, 50, 75}% windows (activation is a high-T statement; rungs shrink from the low-T side, where freeze-out and hopping curvature live); `arrhenius_ea_spread_mev` = max−min over unflagged rungs; spread > max(3σ, 1 meV floor) ⇒ `window_sensitive`. **On Mott-VRH data the Arrhenius fit still returns a slope on every window — the drift across windows is how it self-identifies as the wrong model** (measured on the VRH control, T₀ = 10⁶ K: E_a runs 24.0 → 45.1 meV across rungs — spread 16.0 meV over unflagged rungs against per-rung σ ≈ 0.2–0.4 meV — while Arrhenius r² is 0.968 on the full window, so **r² cannot warn you; only the window drift does**). The floor is deliberately loose, not tuned: verdicts are identical for any floor 0.5–2 meV (pinned by test, the 1/χ-guard convention).
  - **Declines rather than fabricates** (`ARRHENIUS_DECLINE_FLAGS`): `insufficient_rho_span` — under **one e-fold** of ρ change in the window, an exponential deviates from its chord by < ~12%, indistinguishable from a straight line at instrument scatter. Measured justification: the corpus' one real insulating channel changes by well under one e-fold over its whole temperature range, fits at a very low r², and its "E_a" moves by orders of magnitude purely with the window — a bad metal with dρ/dT < 0, not activated conduction; the honest result there is a decline. `ea_unresolved` — σ ≥ |E_a|. Declined ⇒ blank CSV cells, no fit line, no gap, reason in `arrhenius_flags`; `window_sensitive` annotates but never declines.
  - **Model discrimination is not claimed**: `arrhenius_alt_models` reports r² of ln ρ against 1/T (Arrhenius), T^(−1/4) (Mott 3-D VRH) and T^(−1/2) (Efros–Shklovskii) on the same window, *with* the note that r² over one temperature window cannot select a conduction mechanism — discrimination needs a wide range or an independent probe (Hall, thermopower).
  - Plot kind `resistivity_arrhenius`: log ρ vs 1000/T (industry convention), fit line over the fitted window only, E_a ± σ + the intrinsic-labelled gap on the figure; a declined fit draws no line and states why.
- **Recognized-but-deferred** (reported in `capabilities[]`, not yet fitted): Mott VRH ρ∝exp[(T₀/T)^(1/4)] as a *fitted* model (it is currently only an r² comparison in `arrhenius_alt_models`), Kondo ρ=ρ₀−c·ln T, full Bloch-Grüneisen, a Kohler's-rule scaling test (the Kohler *plot* exists, above; no collapse is fitted or scored).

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

**Debye temperature from β**: θ_D = (12π⁴nR / 5β)^(1/3), σ(θ_D) = θ_D·σ(β)/(3β) (delta method).

**Low-T fit-window ladder** (2026-11-14; default-on, like the Curie-Weiss ladder).
Cp/T = γ + βT² holds only for T ≪ θ_D: a dispersive βT⁵ lattice term (Cp/T gains δT⁴) bends the
top of the window, a nuclear-Schottky tail α/T² (Cp/T gains α/T³) lifts the bottom, and either
makes γ and β depend on where the window ends. The chosen low-T model is therefore re-fitted on
T ≤ f·T_top for f ∈ {1.00, 0.85, 0.70, 0.55} (T_top = top of the published window; rung 0 IS the
published fit; a rung needs ≥ 6 points and n_params + 2; a rung selecting the same points as the
one above it is dropped). Each rung is judged by the same decline rule as the fit itself; a
withheld value is `null` on the rung and stays out of the spread. `lowt_ladder` carries per-rung
`t_max_k`/`t_min_k`/`n_points`/γ/β/θ_D with σ_stat, r² and `declined`; `gamma_spread` and
`theta_D_spread_k` = max−min over resolved rungs, `null` (never 0.0) with fewer than two
(`lowt_ladder_incomplete`; exactly two ⇒ `lowt_ladder_thin`). θ_D spread is `null` for a
spin-fluctuation model (its β is not a lattice term). `gamma_window_sensitive` /
`theta_D_window_sensitive` fire when (owner decision 2026-12-03)

  spread > 3·σ_max                         if σ_max is reliable,
  spread > max(3·σ_max, 0.05·|p₀|)         if σ_max is degenerate,

where σ_max = the largest resolved-rung σ, p₀ = the rung-0 value, and *degenerate* is the Hall
rule (`degenerate_residual_sigma`: σ_max non-finite, or σ_max/|p₀| < 10⁻⁶ — in practice exact
data, where σ and spread collapse to float noise together). The 5 % floor exists only for that
case. This differs on purpose from the Hall and AHE ladders, which keep max(3σ, 5 %)
unconditionally. **The spread is window sensitivity, not an error bar**: it is never written with ±, and the
published γ/θ_D stay the full-window fit's. The warning and the report state the verdict with
the σ the test used, so it can be reproduced from the text: "spread X = N σ_max (σ_max = Y,
largest resolved-rung σ; the flag needs > 3 σ_max)", or, with a degenerate σ_max, the spread as a
percentage of the value and the 5 % floor named (`lowt_ladder_verdict` / `lowt_verdict_phrase`).
The fit's own σ_stat (rung 0) stays in the fit table, labelled. The figure annotation quotes
the value ± the fit's σ_stat and the window spread beside it. On a canvas too small for the block below the
axes (the plot would keep < 30 % of the height), it gives the values and the WINDOW-SENSITIVE verdict with
"σ and window spread: see JSON" -- never a σ without its spread -- and, smaller still, the `--no-annotation`
one-liner. Flags annotate and warn; status and confidence are unchanged — the same as the Hall
and AHE ladders, whose `*_window_sensitive` flags never enter the confidence (only the
Curie-Weiss ladder halves it), and as a policy that HC quality issues warn while status stays. Measured on synthetic 2–10 K data (γ = 0.010, β = 5.0e-4,
n = 3, 0.2 % noise): clean T³ ⇒ θ_D spread 0.15 K against a largest-rung σ of 0.15 K, quiet; + 2e-6·T⁵ ⇒ θ_D moves
14.1 K (σ_stat 0.90 K) and γ 2.5e-3 (σ_stat 4.6e-4), both flagged, while debye_t3 r² = 0.995 —
**r² cannot warn you**; + 0.04/T² ⇒ γ moves 1.7e-3, θ_D 20.5 K, both flagged; + 5e-7·T⁵ ⇒ θ_D
moves 4.35 K (≈ 14 × the largest-rung σ of 0.31 K, but only 2.0 % of the value) and is flagged —
under the earlier max(3σ, 5 %) rule it was not. **False-flag rate of the 3σ rule:** on clean
synthetic γT + βT³ data fitted with the right model (debye_t3), θ_D is flagged in about 5 % of
noise realisations (2–10 K, 0.25 K steps, n = 3: 10/200 and 9/200 seeds at 0.2 % and 2 % noise
in an independent check, 12/200 at both with seeds 0–199; spread/σ_max median ≈ 1.35–1.4,
95th percentile ≈ 3.0–3.3), γ in none of them. The spread across windows does not scale like a
Gaussian σ: the rungs are nested, so their fits share points and are correlated, and σ_max
is the σ of the NARROWEST window, while the spread of a few correlated values is not a
multiple of any one rung's σ — the 3σ_max test therefore behaves roughly like a 2σ test
on clean data. The 5 % floor kept all of these quiet; the owner accepted the 3σ rule
(2026-12-03) and whether to raise the multiple is a separate decision. Read a lone
`theta_D_window_sensitive` with a spread near 3σ_max accordingly. The clean example above
(spread ≈ 1 σ_max) is one seed, not a margin. The spread is always published beside σ in
`theta_D_spread_k`, the report and `<stem>.hc_ladder.csv`, never merged into it. The ladder runs on the primary (lowest-field) group only; per-field
groups have none yet. Export: `<stem>.hc_ladder.csv`, one row per rung (declined values blank,
named in `declined`).

**Uncertainty and declines** (2026-11-14, owner: heat capacity is no exception to the
decline rule). Every low-T fit carries σ from its covariance — the single-field fit used to
publish γ and θ_D with `sigma = {}` — and the Debye-Einstein fit carries σ for every free
parameter. A parameter is **declined** when σ ≥ |value| (`identifiability_rel_sigma`, default
1), σ is not finite, or it sits within `bound_rail_frac` of a search bound; θ_D falls with β,
and an Einstein temperature falls with its weight (`theta_Ei_no_weight`: a mode with m_i at
the zero bound contributes nothing the data can see — the example's θ_E1 = 127 K and
θ_E2 = 319 K at m ≈ 10⁻⁵ / 10⁻¹⁵ were not measurements). A declined parameter is null in
`params`/`sigma`, kept under `withheld`, blank in every CSV and not drawn (θ_D = 206 ± 326 K
at 50 kOe is gone from θ_D(H)). The analyzer itself keeps the full parameter set: the
entropy extrapolation and the lattice subtraction evaluate the model, they do not publish
it. γ < 0 and a θ_D drift across fields stay **warnings** and do not lower the status.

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

**Magnetic-entropy Rln match verdict** (uncertainty honesty, 2026-08-10): `suggest_rln` picks the nearest R·ln(2J+1) plateau to the magnetic-entropy saturation, but the suggestion carries a **verdict**, not just a label — `matched` iff |S_sat − Rln(2J+1)|/Rln(2J+1) ≤ 25 % (`rel_err`, `distance`, `tol` all reported). A negative saturation is unphysical and is always unmatched. The nearest ladder value is a nearest-neighbour, **not evidence of a doublet**: an always-on warning says so whenever a suggestion is present and unmatched. GUI reads `R ln3 (matched, 2% off)` vs `R ln2 (NOT matched — S_mag saturation is 113% away)`; the entropy CSV appends `rln_label`/`rln_matched`/`rln_rel_err`. Measured on the real HC files available: `matched = False` on all of them (`rel_err` of order 1, or n/a).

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
  constant-drive file (the shipped real Hall example: one drive current throughout) draws flat
  I and J lines; that is the correct result.
- **Leading-row skip** (2026-09-10): some PPMS runs write a first data row taken before the
  measurement bridge has settled — not a noisy reading, not a reading at all. Measured on a
  real resistivity-option file: row 0 carries a Bridge 2 resistance of the wrong sign, ten or more
  orders of magnitude off the file median (Bridge 1 is corrupted the same way). The field-sweep `hall` analyzer's fit masks on `np.isfinite`
  alone, so the row enters the antisymmetrized fit; on that file it moves the published
  room-temperature R_H from a sound value (on the trend set by its well-fitted lower-temperature
  neighbour) to one nearly six orders of magnitude larger, with r² near zero — one row in several
  thousand moving R_H that far. `HallCfg.skip_rows` (CLI `--skip-rows auto|N`, GUI field; default **"auto"**) controls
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
  resistivity-format file available here, row 0 sits within about an order of magnitude of the file
  median EXCEPT on the one corrupted file, where it sits eleven to twelve orders of magnitude
  above it on both channels — ten empty orders of magnitude between the two populations, with the
  threshold in the middle of the gap. The earlier unconditional default of 1 therefore cost
  a good leading row on every other file to catch a defect no good file comes near: it moved
  the room-temperature R_H by a few percent on the real Hall file (whose own row 0 is ordinary,
  its reported sigma close to the median) and by 9.6% on `hall_mixed_sweeps.dat`. Under "auto" those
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
as `applicable: false` with the missing measurement as the reason **by default**, rather
than shipped as a fit that cannot be validated. The opt-in branch-resolved path below lifts
that only when the user asserts saturation (`--ahe-branch --ahe-bmin B`), and says so in the
capability's reason.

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
over |B| ≤ 20 kOe with the slope over |B| ≥ 50 kOe gives low/high ratios **below 1 at
both a low and an intermediate temperature** (an independent re-derivation with different
windows gave different values — the numbers move with window choice, the direction does not). A saturating
anomalous term inflates the *low*-field slope, so its signature is a ratio **above 1**;
this sample stiffens at high field instead. Two temperatures, one sample, raw Bridge-1
signal — an argument that the deferral loses nothing *here*, not a claim about the
material.

### Branch-resolved anomalous Hall (opt-in: `--ahe-branch`)

Stage B antisymmetrizes by sorting every reading of a loop by field and interpolating, so
where the same |B| was measured on the up and the down branch the two are **averaged**. That
is exact without hysteresis. In a ferromagnet M — and with it R_s·μ₀·M — depends on the
sweep history, the averaged curve is not a ρ_xy(B) loop, and a straight line through it is
not R₀ (on the synthetic fixture with a 50 µΩ·cm step, Stage B's R_H is 5× the true R₀).
`HallCfg.ahe_branch` (CLI `--ahe-branch`, default **off**) adds a branch-resolved analysis
per held temperature, stored in `point.ahe`; Stage B, R_H and everything derived from it are
left untouched. It is opt-in rather than automatic because its fit window rests on a
saturation the user has to assert, and because on non-hysteretic data the two paths agree.

1. **Branches.** The loop's sweeps (from the shared segmenter) are split by direction:
   *down* = every decreasing sweep, *up* = every increasing one. For the usual sequence —
   virgin 0 → +B_max (coarse), down +B_max → −B_max (fine), return −B_max → 0 (coarse) — the
   up branch is return (B < 0) + virgin (B > 0). A turning point belongs to both adjacent
   sweeps. The first reading after the temperature change is a settling outlier and is
   dropped (`ahe_drop_first`, default on; `--ahe-keep-first`). A sweep is **virgin** when it
   is the first of its temperature and starts within 0.1·B_max of zero.
2. **Coercive field and window.** |H_c| comes from `ahe_coercive_field_T` (temperature →
   |H_c|, e.g. from M(H) of the same sample; CLI `--ahe-hc 150:0.1,100:0.95`, matched within
   `temp_interval`) or, failing that, from the **raw down sweep** (`hc_detected_T`, always
   tried). A candidate is an interval at B < 0 whose gradient departs from the sweep's
   median gradient — the ordinary-Hall background, whatever its sign — by ≥ 5× the median
   departure. (Comparing with the median |dR/dB| instead made detection depend on the sign
   of R₀: a slope opposing the switch hid it.) It is accepted only if R also **changes
   level** across it: the step estimator's common-slope window fit (item 5), applied to
   the raw sweep and centred there, must give a step at ≥ 5σ. One outlier reading makes
   two steep gradients but no level change, so it is not a switch. Candidates are tried in
   order of departure (`hc_not_detected` when none persists). A virgin sweep is never
   searched: it starts demagnetised and has no coercive field, and on a loop measured
   mirrored (virgin to −B_max first) it is the only down sweep below 0 T, where a broad
   rise of the magnetisation would pass for a switch. "Virgin" is read from the field
   alone: the loop's first sweep when it starts near 0 T. The sample's magnetic history
   is not checked, so a first sweep from 0 T on a sample that was not demagnetised is
   skipped all the same; on a mirrored loop the switch is then not found and the loop is
   declined (`hc_not_detected`). Not from the zero crossing
   of ρ_down: with the virgin sequence that crossing needs the up branch at +B, which only
   the virgin sweep measured, and it lands at about half the true H_c. **A supplied H_c is
   cross-checked**: where the data show a switch more than 0.3 T + one field step away from
   it, `hc_config_disagrees_with_switch` fires and the step is withheld
   (`step_hc_disagrees` — the step at a field where nothing reverses measures nothing).
   The supplied value still sets the fit window. The fit and drift window is

   **|B| ≥ B_fit = max(B_min, H_c + margin)**   (`--ahe-bmin`, default 1 T; `--ahe-hc-margin`, default 0.5 T)

   because unswitched readings between B_min and H_c bias both the drift rate and ρ_AHE.
3. **Drift** (`ahe_drift`, default on; `--no-ahe-drift`; needs a non-constant `Time Stamp`
   column). Readings at |B| ≥ B_fit are in the same saturated state whenever they are
   visited, and each field side is visited twice (virgin and down for +B, down and return
   for −B; down and up for a full loop). One linear least-squares fit

   **R = f₊(B)·[B > 0] + f₋(B)·[B < 0] + k·(t − ⟨t⟩)**,  f± = a± + b±B + c±B²

   over every such reading gives the drift rate k (Ω/s) and its σ; a side is used only if it
   was measured in ≥ 2 sweeps. R → R − k(t − ⟨t⟩) on every reading. Flags:
   `drift_no_time_column`, `drift_not_estimable`, `drift_unresolved` (σ_k ≥ |k|; the
   correction is still applied — k is a nuisance parameter and its estimate is unbiased).
   Real drifts of 0.04–1.5 mΩ/h are comparable to the anomalous step at some temperatures.
4. **Branch-paired antisymmetrization**, the up branch interpolated at −B inside its range:

   **ρ_down(B) = [R_down(B) − R_up(−B)] / 2**

   The even part (offset, magnetoresistance) cancels as in Stage B, but this is a true
   ρ_xy(B) branch through B = 0. Its mirror ρ_up(B) = [R_up(B) − R_down(−B)]/2 is
   **identically −ρ_down(−B)** — it carries no independent information, so it is not
   reported and no "branch agreement" is computed from it. A point whose −B interpolation
   would bridge two different sweeps (the return ending at 0 T and the virgin resuming at
   +0.5 T) is dropped: that value is a reading of neither. A virgin reading stands in for the
   up branch only at |B| ≥ H_c + 0.2 T, where both are switched; below that (or with H_c
   unknown, everywhere) values that use one are marked `virgin_derived`.
5. **Two estimators of the anomalous step**, reported side by side and never merged:
   - **fit** — on |B| ≥ B_fit, **R_xy = R₀/d · B + ρ_AHE/d · sign(B)**, giving R₀ and
     ρ_AHE = R_s·μ₀·M_s with residual σ. Assumes M saturated and the high-field part linear.
   - **step** — the jump of ρ_down across its reversal field B_c = −H_c. The readings in
     the windows (B_c+0.2, B_c+1.0) and (B_c−1.0, B_c−0.2) T are fitted together as

     **ρ_down = c + m·(B − B_c) + (ρ_AHE/d)·w**,  w = +1 above B_c, −1 below

     so the ordinary slope is removed locally. (A plain difference of the two window means
     carries R₀·0.6 T on top of the step, since the window centres sit 1.2 T apart; with an
     ordinary slope comparable to the step that was a 24–72 % error.) σ is the fit's
     covariance, scaled by the larger of the windows' own residual sd and the whole branch's
     noise (1.4826·MAD of second differences / √6) — a window holds a handful of readings,
     and its residual alone rests on 1–5 dof. No saturation assumption and no high-field
     model, so it is the more robust one where reversible features near the ±B_max turning
     points distort the fit. **Background check:** the local slope m is compared with the
     fit's R₀; if they differ by > 3σ and swapping one for the other would move the step by
     > 5 %, the windows sit on something other than the ordinary-Hall line — a switch broader
     than the windows, or curvature — and the step is withheld
     (`step_background_not_ordinary_hall`). Without a resolved R₀ the check cannot run
     (`step_background_unchecked`). Virgin-derived readings are excluded from the windows;
     if that empties a window the step is withheld (`step_window_virgin_derived`) — on the
     virgin sequence with H_c above ~0.2 T the upper window would pair the down branch with
     the virgin curve below H_c, which is not the branch, and report roughly zero.
   - **scan** — the same step evaluated at every trial B_c in 0.1 T steps across the down
     branch, needing no H_c. The largest step that passes the background check **and is
     significant at ≥ 5σ** is reported as `rho_ahe_step_scan_ohm_m` (± σ) at
     `step_scan_bc_T`. The 5σ threshold replaces the 1σ decline rule here because the scan
     picks the largest of ~40 trials; otherwise noise would be reported
     (`step_scan_not_significant`). **It is not a bound**: like the step, it under-reads a
     switch broader than the windows.

   Every value is ×d (thickness) and the geometry sign; without a thickness only the Ω-level
   numbers are reported and the result is gated like R_H. Decline rule as everywhere:
   σ ≥ |value|, or a missing/non-finite σ ⇒ `null` plus `r0_unresolved` /
   `rho_ahe_unresolved` / `step_unresolved`. A finite σ at the float-noise floor (exact
   input, relative σ < 1e-6) is published with `*_sigma_degenerate` and a run-level
   warning that it is not an uncertainty — the same rule as R_H and every other probe.
   The scan and the H_c detection never count a float-noise σ as significance: on exact
   data with no anomalous term they must not find a step of 1e-18 Ω.
6. **Coercive field** = the zero crossing of the **anomalous part** ρ_down − R₀·B nearest
   B = 0 (R₀ removed where the fit resolved it — with a steep ordinary slope the zero of
   ρ_down itself sits ~0.05 T away from the reversal), linear between the bracketing
   readings; **remanence** = ρ_down at B = 0. Both describe a reversal, so both are reported
   only where the fit or the step sees one at **≥ 5σ**
   (`coercive_field_no_significant_step` / `remanence_no_significant_step`). Each carries a
   σ: for the coercive field, the reading noise propagated through the interpolation,
   in quadrature with bracket/√12 (a switch sharper than the grid can sit anywhere between
   the two readings); for the remanence, the reading noise through the interpolation
   weights. The reading noise is the fit's residual sd (or the step windows' residual sd
   where the fit did not run). Withheld, with a flag, where σ ≥ |value|
   (`*_unresolved`); where either rests on a virgin-derived reading
   (`coercive_field_virgin_derived` / `remanence_virgin_derived`); where the bracketing
   readings sit more than 2.5 median field steps apart (`coercive_field_unbracketed` — an
   interpolation across a gap, not a measured crossing); and where the crossing lies at
   B ≥ 0 (`coercive_field_positive` — the down branch reverses at negative field). With the
   virgin sequence the coercive field is always withheld; remanence survives (the return
   sweep ends at B = 0). A full saturated loop (+B_max → −B_max → +B_max) measures both.
7. **Repeated temperatures.** One loop visits each field once per direction (the virgin
   0 → +B_max and the return −B_max → 0 only touch at 0 T). If two sweeps of the same
   direction cover a common interval wider than max(2 field steps, 0.1 T), the temperature
   was measured again — a separate run, or an aborted sweep and a restart — and the
   group is declined (`multiple_loops_pooled`, every value `null`), not pooled: pairing
   readings across runs and fitting one drift across the gap between them measure nothing.
8. **Fit-window ladder** (a spread is not an error bar). The fit is re-run with the
   window's lower edge at B_fit + {0, 0.5, 1.0, 1.5, 2.0} T; rung 0 is the published fit,
   so nothing published changes. Raising the edge tests the fit's own assumption: an
   unsaturated tail or high-field curvature biases the intercept less the further out the
   window starts, so ρ_AHE drifts across the rungs. `rho_ahe_spread_ohm_m` and `R0_spread`
   are max − min over the rungs where that quantity resolved (σ < |value|), reported beside
   σ and never merged with it; `None` (never 0.0) with fewer than two
   (`fit_ladder_incomplete`), and `fit_ladder_thin` with exactly two. `rho_ahe_window_sensitive`
   / `r0_window_sensitive` fire when the spread exceeds max(3 × the largest rung σ, 5 % of
   the first resolved rung) — the Stage B ladder's rule. Measured on a synthetic 3 T-wide
   switch: the fit reads 0.26 × the truth at ~13σ, the spread is ~13σ and the flag fires; on a saturated loop it
   stays quiet. Rungs: `fit_ladder` in JSON, `<stem>.hall_ahe_ladder.csv` on export.

**What it assumes, and what it does not license.** The fit and the drift estimate assume M
saturated and non-hysteretic for |B| ≥ B_fit; supply H_c from M(H) where possible and read
the fit-window spread (item 8) before quoting the fit. Without M(H) the fit intercept can
still absorb high-field curvature (multi-band, unsaturated M); the capability reason says
"assuming M saturated there (not verified without M(H))" for that reason, and the step
estimator exists so a reader has a number that does not lean on it. When a step is resolved,
a warning tells the reader that Stage B's R_H is not R₀ at that temperature.

Output: `point.ahe` (`HallAHE`: `b_min_T`, `hc_T`/`hc_source`, `fit_window_min_T`, drift k/σ,
`dropped_first_reading`, fit `R0`/`rho_ahe_ohm_m`, step `rho_ahe_step_ohm_m` at `step_bc_T`,
scan `rho_ahe_step_scan_ohm_m` at `step_scan_bc_T`, each with σ and its Ω-level
counterpart, `flags`, and `down` with the ρ_down arrays, `virgin_derived`, coercive field
and remanence with their σ, and the fit-window ladder `fit_ladder` with
`rho_ahe_spread_ohm_m` / `R0_spread`), a sibling `<stem>.hall_ahe.csv` (one row per
temperature) and `<stem>.hall_ahe_ladder.csv` (one row per temperature × rung).

### Temperature-dependent Hall: when the odd part is not R₀·B

`hall-tdep` builds R(T) curves at fixed fields and antisymmetrizes ±B pairs at each common
temperature: R_asym(B, T) = [R(+B, T) − R(−B, T)]/2. The antisymmetric resistivity
**ρ_xy,odd(B, T) = R_asym · d · geometry_sign** (Ω·m) is a measurement and is always published,
per |B| (`point.odd_fields_T`, `point.rho_xy_odd_ohm_m`, `point.odd_slopes_ohm_per_T` =
R_asym/B; CSV `<stem>.odd_part.csv`, ρ_xy,odd in Ω·m and, converted by `io.columns.rho_factor`, in Ω·cm), together with R_H = slope × d. The **carrier density
n = 1/(e|R_H|) and the mobility are derived only when two further conditions hold**; otherwise
they are withheld (kept under `point.withheld`) with a machine-readable reason in
`point.derived_flags` (KNOWN-ISSUES 57).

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
- **Noiseless input (`sigma_degenerate`)** — on an exactly linear (synthetic) fit the
  residual σ is float noise, not an uncertainty. Below a relative floor
  σ/|value| < 10⁻⁶ (`analyzers.hall.SIGMA_REL_FLOOR`; real files sit orders of magnitude above it) the
  value and its σ are **published with the flag `sigma_degenerate` and a warning**, on Hall
  and VSM alike (2026-11-14, owner decision; Hall used to withhold such points, VSM to
  publish them silently). A non-finite σ still cannot be published. Where an instrument σ
  exists it is the one the decline judges by, and no warning is raised.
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

**Headline fit window and through-origin fit** (2026-11-19; `HallCfg.fit_bmax_T`,
`HallCfg.fit_through_origin`). The headline R_H is the slope of a straight line through
R_asym(B) over 0 ≤ B ≤ B_max, and by default B_max is each loop's own. The slope of a line fitted
to a curved R_asym depends on the window: for R_asym = aB + cB³ the least-squares slope over
[0, B_max] is a + (c·B_max²)·w, with w a fixed weight set by the point distribution (w → 0.9 in the
dense-grid limit of a uniform grid with a free intercept). When the loops of one file reach different fields, for
example ±8 T up to some temperature and ±5 T above it, R_H(T) therefore steps where B_max changes,
even though nothing physical happens there. A mild cubic gives a step of tens of %, of either sign.
With `fit_bmax_T` set, every loop is fitted over |B| ≤ fit_bmax_T: the headline line, its
instrument σ and the field-window ladder below (whose f·B_max is then f·fit_bmax_T). The
antisymmetrised arrays in the result stay whole. Without it, loops whose fitted B_max differ by
more than 5 % (one trimmed endpoint row, e.g. 8.0 vs 7.9 T, is not a different range) set the
result flag `fit_bmax_varies`, and a warning names each range and the remedy. A loop that cannot
reach a set window keeps its R_H, which is a measurement over a narrower window, and carries
`fit_bmax_short`; a window too narrow for any fit gives no R_H and a warning naming it. Every
point records `fit_bmax_T`, the top |B| actually fitted. Both options act on the field-sweep
`hall` probe only: `hall_tdep` (fixed-field interpolation) has no per-loop line to window.
With the origin fit, the instrument σ uses the matching weights w_i = B_i/ΣB². Stage A (raw)
stays unwindowed: it is the diagnostic stage, and `field_raw_T` keeps its one-to-one match with
`n_points`.

R_asym is odd in B by construction (R_asym(0) = 0), so its physical intercept is 0. The
through-origin slope is Σ B·R / Σ B², with σ_slope = √(SSR / (n − 1) / Σ B²) on n − 1 degrees of
freedom; r² uses the same mean-centred SS_tot as the free fit, so the two compare and r² can go
negative. On a straight R_asym the free and the origin fit agree, and the free intercept is ~0.
On an S-shaped R_asym (two carriers, an anomalous term) the free intercept absorbs the low-field
rise and lowers the slope, while the line through the origin chases that rise. Neither line is
"the" R_H of a curve, so **both are always reported on the same window**: `R_H_free_intercept`,
`R_H_through_origin` and `asym_intercept_free_ohm` (the free line's offset). `fit_through_origin`
chooses which one is the headline `R_H` (`r_h_fit_model`); `asym_intercept_ohm` is the intercept
of that line (0.0 through the origin), which is what the figures draw, clipped to the fitted
window. **Default: free intercept**, unchanged, because switching would silently move every R_H
published so far. A large gap between the two R_H is the signal that a single line does not
describe the loop. The remedy is a narrower window or a two-band/AHE analysis, not a choice
between the two numbers.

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
temperature, with spread/(3σ) ratios well below 0.1 — nowhere near either term, so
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
was measured producing (a three-column DataFrame, no exception raised, because the warning prose's own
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


