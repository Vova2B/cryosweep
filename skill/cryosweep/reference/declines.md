# DECLINE discipline: read flags before numbers

Linked from [SKILL.md](../SKILL.md).

Some fits refuse to report a number that is not a measurement. Blank CSV cells there are
deliberate, not a parse error; the flags column carries the machine-readable reason.

- **Resistivity power-law** (ρ = ρ₀ + A·Tⁿ): decline flags `n_at_bound` (n pinned at the
  [0.5, 6.0] search bound) and `n_unresolved` (σ_n ≥ |n|) ⇒ CSV cells `power_law_n`,
  `power_law_A`, `power_law_r2`, `residual_rho_ohm_cm` are BLANK and `power_law_flags`
  carries the reason; in JSON `residual_rho` is null and `power_law.params` /
  `power_law.sigma` hold `null` for every parameter — the fitted numbers are kept only
  under `power_law.withheld` (never re-publish them). `report` prints
  `declined (n_unresolved)` in the power-law column.
  `rho0_unresolved` is NOT a decline: n is still real, only ρ₀ and the fit line are withheld.
- **RRR**: on a ramp with a resistive transition the denominator is ρ_N just above T_c
  (`rrr_basis = normal_state_above_tc`, `rrr_t_low` = its temperature), never the
  zero-resistance floor. A ramp that does not reach ≤ 20 K and ≥ 250 K has `rrr = null`,
  `rrr_declined = "partial_ramp"` and the plain ratio as `rho_ratio` with
  `rho_ratio_t_high` / `rho_ratio_t_low` — do not call that ratio an RRR.
- **Heat capacity**: every low-T fit and the Debye-Einstein fit carry `sigma`. A parameter
  with σ ≥ |value|, a non-finite σ or one on a search bound is `null` in `params`/`sigma`
  and kept under `withheld` (low-T flags `<param>_unresolved`; full fit `quality_flags`
  `<param>_unresolved` / `<param>_at_bound`, and `theta_Ei_no_weight` when an Einstein
  weight is unresolved). θ_D that is undefined (β ≤ 0, or a non-lattice spin-fluctuation
  model) is not withheld — there is no number — but is named in `declined` with a reason in
  `declined_reasons.theta_D` and the flag `theta_D_undefined` (never a silent blank).
  Blank in every CSV, not drawn. γ < 0 and a θ_D drift across
  fields are warnings only — the status stays `ok`.
- **Noiseless input**: a σ below 10⁻⁶ of its value is float noise. The value is published
  with `sigma_degenerate` (VSM: in `fit.quality_flags`; Hall: on the point and in its
  `derived_flags`) plus a warning — do not quote that σ as an uncertainty.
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
    The other instances' MR is not reported (KNOWN-ISSUES 53) — do not read the row as an
    average over them.
  - These flags qualify the even value:
    - `rho0_interpolated`: no reading within `symmetrization.zero_field_tol_oe` of 0 T on both branches. By default the tolerance is half the field step near 0 T, capped at 500 Oe; `zero_field_tol_source` is `auto` or `config`.
    - `drift_not_estimable`.
    - `virgin_branch_paired`.
  - `rho0_unavailable` withholds the even value (with `rho0_remanent_pair_missing` when a branch never reaches 0 T; there is no fallback baseline).
  - `mr_nonpositive_declined` (with `rho0_unavailable`): a drift-corrected reading behind ρ(0), the 0 T end reading or the even part E(B) was ≤ 0, so the drift correction failed and the MR would imply a resistance at or below zero. ρ(0) and every even-basis MR are null; the raw one-branch values (`mr_percent_at_max_field`, and the common-field MR with `mr_common_field_basis` = `raw`) are not built on the drift-corrected readings and stay, labelled by `mr_common_field_basis`. `rho0_readings` shows the readings. Do not compute an even MR from them yourself. The MR(T) figure's note gives the backstop as the reason the loop is left out.
  - `drift_fit_outliers_excluded`: `symmetrization.drift_fit_outliers_excluded` readings outside median ± k·MAD (`quality.outlier_k`) of the drift fit's relative residuals were left out of the drift fit only (and out of its window, which decides `rho0_drift_extrapolated`). The even value stands and is not a decline; E(B), ρ(0), the drawn loop and the one-branch MR still contain those readings, so a spike in the MR curve is a reading, not an artefact of the fit. Together with `drift_not_estimable` it means the marked readings left too few readings (or a rank-deficient fit) for the drift fit at every degree: no drift correction. Where the clip only forced a lower degree, `reason` says so (sparse loops only). A `no_mirror_overlap` decline carries the same count.
  - ρ(0) baseline: `symmetrization.rho0_baseline` names it. Default `remanent_pair` = [down(0) + return(0)]/2, the descending branch's zero crossing and the return's arrival at 0 T; the virgin branch is never used. `--mr-rho0 main_post_mean` (config `resistivity.mr_rho0_baseline`) restores the pre-0.8.0 rule (reading nearest 0 Oe on each branch). Both values are always in `rho0_remanent_pair` / `rho0_main_post_mean`; `rho0_readings` gives branch, time, field and value of the readings used. Quote which baseline you used; do not average the two.
  - Two ρ(0) per loop: `rho_h_curves[].rho_zero_field` (`rho_zero_field_basis: "one_branch"`) belongs to the one-branch MR; `symmetrization.rho_zero_field` to the even MR. `mr_percent_at_common_field` (even basis) is the genuine time-reversal pair only: down(+b) with return(−b) (`mr_common_field_pairing: "down+return"`), both pairs averaged on a closed loop (`both_pairs`); virgin-paired points (`symmetrization.pair_source: "virgin"`) are never used; `mr_no_time_reversal_pair` = declined.
  - down(0) method: `symmetrization.rho0_down_method`. Default `interpolate` = linear interpolation to 0 T between the two consecutive down-branch readings bracketing 0, at most 1.5 field steps apart (else declined with `rho0_down_gap_at_zero` / `rho0_down_no_bracket`, never extrapolated; a coarse grid missing 0 T is interpolated with `rho0_interpolated`). `--mr-rho0-down nearest` (config `resistivity.mr_rho0_down`) takes the reading nearest 0 Oe. The interpolated reading is `how: "bracket"` in `rho0_readings`, with the two fields and values used.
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
