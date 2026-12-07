# Window-sensitivity ladders: spread is not an error bar

Linked from [SKILL.md](../SKILL.md).

Fits are re-run across fit-window rungs; `spread = max−min` across rungs is reported next
to the statistical σ and can dwarf it (channel 2 of the verified demo in [declines.md](declines.md): `power_law_n_spread` 0.59 vs
σ_n 0.11). The spread is window sensitivity, not an uncertainty — quote both.

- VSM Curie-Weiss: `cw_ladder` + `theta_spread_k` / `mu_eff_spread`. Rungs are fixed
  T_min = 25/50/100/150/200 K; a rung selecting the same points as the full fit or a lower
  rung is dropped, so data lying entirely above 200 K (e.g. 250–320 K) yields an empty
  ladder, `null` spreads and `ladder_incomplete` in `fit.quality_flags` — **not** a stable
  θ. Scan T_min yourself on such files.
  Inside a `vsm.cw_fit_*` window the ladder runs on the windowed points only; a narrow
  window can carry no spread (`null`). **Weak Curie tail on a diamagnetic background:** set
  `--cw-ladder-tmax 30,50,100,150,200` (`vsm.cw_ladder_tmax_k`) — rungs then refit T ≤ cutoff
  (entries carry `tmax_k`, `fit_params.csv` gains `rung_tmax_k`), because only low-T windows
  mean anything there; the default T_min rungs all sit where the background dominates.
- Resistivity: `power_law_ladder` + `power_law_n_spread` (bound-pinned rungs stay listed with `at_bound: true` but are excluded from the spread)
- TTO κ_ph: `kappa_ph_fit.ladder` + `n_spread`, plus `n_loglog`/`n_method_delta` (second method)
- Heat capacity (low-T): `lowt_ladder` (chosen model refit on T ≤ f·T_top, f = 1.00/0.85/0.70/0.55,
  each rung with `t_max_k`, γ/β/θ_D + σ_stat, `r2`, `n_points`, `declined`; withheld values are
  `null`) + `gamma_spread` / `theta_D_spread_k` over resolved rungs. Flags in `fit.quality_flags`:
  `gamma_window_sensitive`, `theta_D_window_sensitive`, `lowt_ladder_incomplete`, `lowt_ladder_thin`.
  They warn; status and confidence are unchanged — read the flags, not only `status`. The flag
  fires when spread > 3σ (largest resolved-rung σ), even under 5 % of the value; the 5 % floor
  applies only when that σ is degenerate (unlike Hall/AHE, which keep max(3σ, 5 %)).
  Export: `<stem>.hc_ladder.csv` (one row per rung).
- Hall headline window: R_H is fitted over each loop's own B_max unless `--hall-fit-bmax T`
  (`hall.fit_bmax_T`) sets a common one. **`fit_bmax_varies` in `data.flags` means the loops
  reach different fields and R_H(T) can step where B_max changes**: rerun with the B_max the
  warning names before comparing temperatures. `fit_bmax_short` on a point = it cannot reach
  the set window. Each point carries `fit_bmax_T`, `R_H_free_intercept`, `R_H_through_origin`,
  `asym_intercept_free_ohm` and `r_h_fit_model` (`--hall-fit-through-origin` makes the origin
  fit the headline). A large gap between the two R_H means a single line does not describe the loop.
- Hall: per point, `r_h_ladder` (rungs at |B| ≤ f·B_max, f = 1.00/0.75/0.50/0.25, each
  carrying `f`, `R_H`, `sigma`, `sigma_kind`, `r2`, `n_points`, `unresolved`) + `r_h_spread`
  = max−min R_H over the RESOLVED rungs only (a rung judged by the same σ ≥ |R_H| rule as the
  point itself — not a looser one).
- Fewer than two resolved rungs ⇒ spread is `null` (never 0.0) + `ladder_incomplete` flag.
