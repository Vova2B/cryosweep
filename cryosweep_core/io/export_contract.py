"""The export column contract (export_contract 1, cryosweep 0.8.0).

One declared table per exported CSV: every header the exporters write is listed here with
the JSON key it is read from (``json_key``), its unit, and -- when 0.8.0 renamed it -- the
pre-0.8 name (``old_name``). The exporters in ``io/export.py`` keep writing their own
headers; ``tests/core/test_export_contract.py`` fails if any written header is missing
from this registry, so names cannot drift from meaning without a test going red.

Uses:
  * ``<stem>.meta.json -> columns``: {table: {column: {unit, json_key, old_name}}};
  * ``--legacy-names`` (``export_result(..., legacy_names=True)``): headers written with
    ``old_name`` for one release (0.8.x), then removed;
  * ``docs/export-contract.md`` and the CHANGELOG rename table.

``json_key`` paths: ``points[].R_H`` = key R_H of each element of data.points. ``None``
means the column is an exporter label, not data (``curve_type``, ``x_unit``, ...).
Pure stdlib; no Qt, no numpy.
"""
from __future__ import annotations

import re
from typing import NamedTuple

EXPORT_CONTRACT = 1


class Col(NamedTuple):
    name: str
    json_key: str | None
    old_name: str | None = None
    unit: str | None = None          # None -> parsed from a trailing "(unit)" in the name


_UNIT_RE = re.compile(r"\(([^()]*(?:\([^()]*\)[^()]*)*)\)\s*$")


def unit_of(col: Col) -> str | None:
    if col.unit is not None:
        return col.unit
    m = _UNIT_RE.search(col.name)
    return m.group(1) if m else None


def _hall_points(prefix: str, tdep: bool) -> list[Col]:
    p = prefix
    if tdep:
        head = [Col("temperature (K)", f"{p}temperature"), Col("R_H (m^3/C)", f"{p}R_H"),
                Col("r_h_method", f"{p}r_h_method"), Col("r2", f"{p}r2"),
                Col("antisym_points", f"{p}antisym_points"),
                Col("carrier_n (1/m^3)", f"{p}carrier_n"),
                Col("carrier_type", f"{p}carrier_type"),
                Col("rho_xx (Ohm*m)", f"{p}rho_xx"), Col("mobility (m^2/Vs)", f"{p}mobility"),
                Col("low_confidence", f"{p}low_confidence"),
                Col("excitation (uA)", f"{p}excitation_uA"),
                Col("current_density_J (A/m^2)", f"{p}current_density_J"),
                Col("derived_flags", f"{p}derived_flags")]
    else:
        head = [Col("temperature (K)", f"{p}temperature"), Col("R_H (m^3/C)", f"{p}R_H"),
                Col("R_H_raw (m^3/C)", f"{p}R_H_raw"), Col("slope (Ohm/T)", f"{p}slope_ohm_per_T"),
                Col("r2", f"{p}r2"), Col("antisymmetrized", f"{p}antisymmetrized"),
                Col("carrier_n (1/m^3)", f"{p}carrier_n"),
                Col("carrier_type", f"{p}carrier_type"),
                Col("rho_xx (Ohm*m)", f"{p}rho_xx"), Col("mobility (m^2/Vs)", f"{p}mobility"),
                Col("derived_flags", f"{p}derived_flags"), Col("n_points", f"{p}n_points")]
    sig = [Col("r_h_sigma (m^3/C)", f"{p}r_h_sigma"),
           Col("r_h_sigma_instrument (m^3/C)", f"{p}r_h_sigma_instrument"),
           Col("carrier_n_sigma (1/m^3)", f"{p}carrier_n_sigma"),
           Col("carrier_n_sigma_instrument (1/m^3)", f"{p}carrier_n_sigma_instrument"),
           Col("mobility_sigma (m^2/Vs)", f"{p}mobility_sigma"),
           Col("mobility_sigma_instrument (m^2/Vs)", f"{p}mobility_sigma_instrument"),
           Col("sigma_zero_dof", f"{p}sigma_zero_dof"),
           Col("rho_xx_field_oe (Oe)", f"{p}rho_xx_field_oe")]
    if not tdep:
        sig.append(Col("r_h_window_spread_not_an_error_bar (m^3/C)", f"{p}r_h_spread"))
    window = ([Col("fit_bmax (T)", f"{p}fit_bmax_T"), Col("r_h_fit_model", f"{p}r_h_fit_model"),
               Col("R_H_free_intercept (m^3/C)", f"{p}R_H_free_intercept"),
               Col("R_H_through_origin (m^3/C)", f"{p}R_H_through_origin"),
               Col("asym_intercept_free (Ohm)", f"{p}asym_intercept_free_ohm")]
              if not tdep else [])
    # 0.8.0 loop instances (field-sweep hall only): several rows can share one temperature
    loops = ([Col("loop_index", f"{p}loop_index"),
              Col("n_loops_at_temperature", f"{p}n_loops_at_temperature"),
              Col("t_start (h)", f"{p}t_start_h"), Col("t_end (h)", f"{p}t_end_h")]
             if not tdep else [])
    tail = [Col("thickness_m", "thickness_m", unit="m"), Col("geometry_sign", "geometry_sign"),
            Col("carrier_n_withheld (1/m^3)", f"{p}withheld.carrier_n"),
            Col("carrier_type_withheld", f"{p}withheld.carrier_type"),
            Col("mobility_withheld (m^2/Vs)", f"{p}withheld.mobility"),
            Col("sigma_degenerate", f"{p}sigma_degenerate"),
            Col("carrier_sign_confidence", f"{p}carrier_sign_confidence"),
            Col("carrier_n_ci_low (1/m^3)", f"{p}carrier_n_ci_low"),
            Col("carrier_n_ci_high (1/m^3)", f"{p}carrier_n_ci_high")]
    # 0.8.0 (KNOWN-ISSUES 57, hall_tdep only): the odd-part verdicts the carrier density rests on
    odd = ([Col("odd_linearity", f"{p}odd_linearity"),
            Col("odd_slope_rel_spread", f"{p}odd_slope_rel_spread"),
            Col("pair_flags", f"{p}pair_flags")]
           if tdep else [])
    return head + sig + tail + window + loops + odd


_CAPS = [Col("name", "capabilities[].name"), Col("applicable", "capabilities[].applicable"),
         Col("reason", "capabilities[].reason")]

_AHE = "points[].ahe."
_RH = "bridges[].rho_h_curves[]."
_SYM = "bridges[].rho_h_curves[].symmetrization."
_AHE_DN = "points[].ahe.down."

#: {probe: {table: [Col, ...]}} -- the declared superset of each table's header, in order.
COLUMNS: dict[str, dict[str, list[Col]]] = {
    "hall": {
        "points": _hall_points("points[].", tdep=False),
        "hall_ladder": [Col("temperature (K)", "points[].temperature"),
                        Col("f", "points[].r_h_ladder[].f"),
                        Col("R_H (m^3/C)", "points[].r_h_ladder[].R_H"),
                        Col("sigma (m^3/C)", "points[].r_h_ladder[].sigma"),
                        Col("sigma_kind", "points[].r_h_ladder[].sigma_kind"),
                        Col("r2", "points[].r_h_ladder[].r2"),
                        Col("n_points", "points[].r_h_ladder[].n_points"),
                        Col("unresolved", "points[].r_h_ladder[].unresolved"),
                        Col("loop_index", "points[].loop_index")],
        "hall_ahe": [Col("temperature (K)", "points[].temperature"),
                     Col("b_min (T)", _AHE + "b_min_T"), Col("H_c (T)", _AHE + "hc_T"),
                     Col("H_c_source", _AHE + "hc_source"),
                     Col("fit_window_min (T)", _AHE + "fit_window_min_T"),
                     Col("R0 (m^3/C)", _AHE + "R0"), Col("R0_sigma (m^3/C)", _AHE + "R0_sigma"),
                     Col("rho_ahe_fit (Ohm*m)", _AHE + "rho_ahe_ohm_m"),
                     Col("rho_ahe_fit_sigma (Ohm*m)", _AHE + "rho_ahe_sigma_ohm_m"),
                     Col("rho_ahe_fit_spread (Ohm*m)", _AHE + "rho_ahe_spread_ohm_m"),
                     Col("R0_spread (m^3/C)", _AHE + "R0_spread"),
                     Col("rho_ahe_step (Ohm*m)", _AHE + "rho_ahe_step_ohm_m"),
                     Col("rho_ahe_step_sigma (Ohm*m)", _AHE + "rho_ahe_step_sigma_ohm_m"),
                     Col("step_at_B (T)", _AHE + "step_bc_T"),
                     Col("rho_ahe_step_scan (Ohm*m)", _AHE + "rho_ahe_step_scan_ohm_m"),
                     Col("rho_ahe_step_scan_sigma (Ohm*m)", _AHE + "rho_ahe_step_scan_sigma_ohm_m"),
                     Col("step_scan_at_B (T)", _AHE + "step_scan_bc_T"),
                     Col("R0_slope (Ohm/T)", _AHE + "R0_slope_ohm_per_T"),
                     Col("R0_slope_sigma (Ohm/T)", _AHE + "R0_slope_sigma_ohm_per_T"),
                     Col("R_ahe_fit (Ohm)", _AHE + "R_ahe_ohm"),
                     Col("R_ahe_fit_sigma (Ohm)", _AHE + "R_ahe_sigma_ohm"),
                     Col("R_ahe_fit_spread (Ohm)", _AHE + "R_ahe_spread_ohm"),
                     Col("R0_slope_spread (Ohm/T)", _AHE + "R0_slope_spread_ohm_per_T"),
                     Col("R_ahe_step (Ohm)", _AHE + "R_ahe_step_ohm"),
                     Col("R_ahe_step_sigma (Ohm)", _AHE + "R_ahe_step_sigma_ohm"),
                     Col("R_ahe_step_scan (Ohm)", _AHE + "R_ahe_step_scan_ohm"),
                     Col("R_ahe_step_scan_sigma (Ohm)", _AHE + "R_ahe_step_scan_sigma_ohm"),
                     Col("coercive_field (T)", _AHE_DN + "coercive_field_T"),
                     Col("coercive_field_sigma (T)", _AHE_DN + "coercive_field_sigma_T"),
                     Col("remanence (Ohm)", _AHE_DN + "remanence_ohm"),
                     Col("remanence_sigma (Ohm)", _AHE_DN + "remanence_sigma_ohm"),
                     Col("n_fit", _AHE_DN + "n_fit"),
                     Col("drift (Ohm/s)", _AHE + "drift_ohm_per_s"),
                     Col("drift_sigma (Ohm/s)", _AHE + "drift_sigma_ohm_per_s"),
                     Col("dropped_first_reading", _AHE + "dropped_first_reading"),
                     Col("flags", _AHE + "flags")],
        "hall_ahe_ladder": [Col("temperature (K)", "points[].temperature"),
                            Col("b_min (T)", _AHE + "fit_ladder[].b_min_T"),
                            Col("R_ahe (Ohm)", _AHE + "fit_ladder[].R_ahe_ohm"),
                            Col("R_ahe_sigma (Ohm)", _AHE + "fit_ladder[].R_ahe_sigma_ohm"),
                            Col("R0_slope (Ohm/T)", _AHE + "fit_ladder[].R0_slope_ohm_per_T"),
                            Col("R0_slope_sigma (Ohm/T)",
                                _AHE + "fit_ladder[].R0_slope_sigma_ohm_per_T"),
                            Col("n_points", _AHE + "fit_ladder[].n_points"),
                            Col("unresolved", _AHE + "fit_ladder[].unresolved")],
        # 0.8.0: the per-temperature sweeps the JSON holds, long format. curve_type says
        # which array the row is from; no sigma column and no up/down split (neither is in
        # the JSON -- an exporter-side split would be invented data).
        "curves": [Col("temperature (K)", "points[].temperature"),
                   Col("curve_type", None),
                   Col("field (T)", "points[].field_raw_T | field_asym_T | field_rxx_T"),
                   Col("R (Ohm)", "points[].R_xy_raw | R_asym | R_xx_raw")],
        "hall_ahe_down": [Col("temperature (K)", "points[].temperature"),
                          Col("field (T)", _AHE_DN + "field_T"),
                          Col("R_xy_asym (Ohm)", _AHE_DN + "R_xy_asym_ohm"),
                          Col("virgin_derived", _AHE_DN + "virgin_derived")],
        "capabilities": _CAPS,
    },
    "hall_tdep": {
        "points": _hall_points("points[].", tdep=True),
        # KNOWN-ISSUES 57: the antisymmetric part per (temperature, |B|), long format
        "odd_part": [Col("temperature (K)", "points[].temperature"),
                     Col("field (T)", "points[].odd_fields_T"),
                     Col("R_asym/B (Ohm/T)", "points[].odd_slopes_ohm_per_T"),
                     Col("rho_xy_odd (Ohm*m)", "points[].rho_xy_odd_ohm_m"),
                     Col("odd_linearity", "points[].odd_linearity"),
                     Col("pair_flags", "points[].pair_checks[].flags"),
                     Col("time_separation (h)", "points[].pair_checks[].time_separation_h"),
                     Col("rho_xy_odd (Ohm*cm)", "points[].rho_xy_odd_ohm_m")],
        "capabilities": _CAPS,
    },
    "resistivity": {
        "curves": [Col("channel", "bridges[].channel", "bridge"),
                   Col("curve_type", None),
                   Col("held_field (Oe)", "bridges[].rho_t_curves[].held_field_oe", "held_field_oe"),
                   Col("held_temperature (K)", "bridges[].rho_h_curves[].held_temp_k", "held_temp_k"),
                   Col("direction", "bridges[].rho_*_curves[].direction"),
                   Col("x", "bridges[].rho_t_curves[].temperature | rho_h_curves[].field"),
                   Col("x_unit", None),
                   Col("rho (Ohm*cm)", "bridges[].rho_*_curves[].rho", "rho_ohm_cm")],
        "derived": [Col("channel", "bridges[].channel"),
                    Col("rho_source", "bridges[].rho_source"),
                    Col("classification", "bridges[].classification"),
                    Col("rrr", "bridges[].rrr"),
                    Col("rrr_t_high", "bridges[].rrr_t_high", unit="K"),
                    Col("rrr_t_low", "bridges[].rrr_t_low", unit="K"),
                    Col("residual_rho_ohm_cm", "bridges[].residual_rho", unit="Ohm*cm"),
                    Col("power_law_n", "bridges[].power_law.params.n"),
                    Col("power_law_A", "bridges[].power_law.params.A"),
                    Col("power_law_r2", "bridges[].power_law.r2"),
                    Col("tc_onset_k", "bridges[].rho_t_curves[].tc_onset_k", unit="K"),
                    Col("tc_mid_k", "bridges[].rho_t_curves[].tc_mid_k", unit="K"),
                    Col("tc_zero_k", "bridges[].rho_t_curves[].tc_zero_k", unit="K"),
                    Col("rrr_std", "bridges[].rrr_std"),
                    Col("power_law_n_sigma", "bridges[].power_law.sigma.n"),
                    Col("power_law_n_spread", "bridges[].power_law_n_spread"),
                    Col("power_law_flags", "bridges[].power_law.quality_flags"),
                    Col("arrhenius_ea_mev", "bridges[].arrhenius.params.e_a_mev", unit="meV"),
                    Col("arrhenius_ea_sigma_mev", "bridges[].arrhenius.sigma.e_a_mev", unit="meV"),
                    Col("arrhenius_ea_spread_mev", "bridges[].arrhenius_ea_spread_mev", unit="meV"),
                    Col("arrhenius_r2", "bridges[].arrhenius.r2"),
                    Col("e_g_assuming_intrinsic_mev",
                        "bridges[].arrhenius.params.e_g_assuming_intrinsic_mev", unit="meV"),
                    Col("arrhenius_flags", "bridges[].arrhenius.quality_flags"),
                    Col("rrr_basis", "bridges[].rrr_basis"),
                    Col("rrr_declined", "bridges[].rrr_declined"),
                    Col("rho_ratio", "bridges[].rho_ratio"),
                    Col("rho_ratio_t_high", "bridges[].rho_ratio_t_high", unit="K"),
                    Col("rho_ratio_t_low", "bridges[].rho_ratio_t_low", unit="K")],
        "mr_percent": [Col("channel", "bridges[].channel"),
                       Col("held_temperature (K)", "bridges[].rho_h_curves[].held_temp_k",
                           "held_temp_k"),
                       Col("max_abs_field (Oe)", "bridges[].rho_h_curves[].max_abs_field_oe",
                           "max_abs_field_oe"),
                       Col("direction", "bridges[].rho_h_curves[].direction"),
                       Col("mr_percent_at_max_field",
                           "bridges[].rho_h_curves[].mr_percent_at_max_field", unit="%"),
                       Col("low_confidence", "bridges[].rho_h_curves[].low_confidence"),
                       # 0.8.0: branch-paired odd/even separation and loop instance
                       Col("mr_odd_contaminated", f"{_RH}mr_odd_contaminated"),
                       Col("mr_even_percent_at_max_field",
                           f"{_SYM}mr_percent_at_max_field", unit="%"),
                       Col("mr_even_max_abs_field (Oe)", f"{_SYM}max_abs_field_oe"),
                       Col("rho0_even (Ohm*cm)", f"{_SYM}rho_zero_field"),
                       Col("rho0_source", f"{_SYM}rho_zero_field_source"),
                       Col("odd_fraction", f"{_SYM}odd_fraction"),
                       Col("noise_fraction", f"{_SYM}noise_fraction"),
                       Col("drift_per_hour (Ohm*cm/h)", f"{_SYM}drift_per_hour"),
                       Col("drift_sigma_per_hour (Ohm*cm/h)", f"{_SYM}drift_sigma_per_hour"),
                       Col("symmetrization_flags", f"{_SYM}flags"),
                       Col("rho0_zero_field_tol (Oe)", f"{_SYM}zero_field_tol_oe"),
                       Col("rho0_zero_field_tol_source", f"{_SYM}zero_field_tol_source"),
                       Col("mr_loop_index", f"{_RH}mr_loop_index"),
                       Col("n_loops_at_temperature", f"{_RH}n_loops_at_temperature"),
                       # 0.8.0: MR at a common field (resistivity.mr_field_T)
                       Col("mr_percent_at_common_field", f"{_RH}mr_percent_at_common_field",
                           unit="%"),
                       Col("mr_common_field (T)", f"{_RH}mr_common_field_T"),
                       Col("mr_common_field_basis", f"{_RH}mr_common_field_basis"),
                       Col("mr_raw_percent_at_common_field",
                           f"{_RH}mr_raw_percent_at_common_field", unit="%"),
                       Col("mr_odd_percent_at_common_field",
                           f"{_RH}mr_odd_percent_at_common_field", unit="%"),
                       Col("mr_flags", f"{_RH}mr_flags"),
                       # 0.8.0 (R9): which rho(0) baseline the even MR used, and both values
                       Col("rho0_baseline", f"{_SYM}rho0_baseline"),
                       Col("rho0_remanent_pair (Ohm*cm)", f"{_SYM}rho0_remanent_pair"),
                       Col("rho0_main_post_mean (Ohm*cm)", f"{_SYM}rho0_main_post_mean"),
                       Col("rho0_down_method", f"{_SYM}rho0_down_method"),
                       Col("mr_common_field_pairing", f"{_RH}mr_common_field_pairing"),
                       # rho(0) band (owner: "both, swept is main"): the second rho(0) from
                       # the 0 T end reading, the band, and the MR values normalised by it
                       Col("rho0_end0 (Ohm*cm)", f"{_SYM}rho0_end0"),
                       Col("rho0_band_min (Ohm*cm)", f"{_SYM}rho0_band_min"),
                       Col("rho0_band_max (Ohm*cm)", f"{_SYM}rho0_band_max"),
                       Col("rho0_end_reading_rel_diff", f"{_SYM}rho0_end_reading_rel_diff"),
                       Col("mr_percent_at_common_field_end0",
                           f"{_RH}mr_percent_at_common_field_end0", unit="%"),
                       Col("mr_even_percent_at_max_field_end0",
                           f"{_SYM}mr_percent_at_max_field_end0", unit="%"),
                       # drift extrapolation (flag rho0_drift_extrapolated): rho(0) with the
                       # readings far outside the drift-fit window uncorrected, and the MR by it
                       Col("rho0_uncorrected (Ohm*cm)", f"{_SYM}rho0_uncorrected"),
                       Col("rho0_drift_rel_shift", f"{_SYM}rho0_drift_rel_shift"),
                       Col("mr_percent_at_common_field_uncorrected",
                           f"{_RH}mr_percent_at_common_field_uncorrected", unit="%"),
                       Col("mr_even_percent_at_max_field_uncorrected",
                           f"{_SYM}mr_percent_at_max_field_uncorrected", unit="%")],
        # 0.8.0: the branch-paired even/odd curves, one row per main-branch field
        "mr_even": [Col("channel", "bridges[].channel"),
                    Col("held_temperature (K)", f"{_RH}held_temp_k", "held_temp_k"),
                    Col("field (Oe)", f"{_SYM}field", "field_oe"),
                    Col("rho_even (Ohm*cm)", f"{_SYM}rho_even"),
                    Col("rho_odd (Ohm*cm)", f"{_SYM}rho_odd"),
                    Col("mr_even_percent", f"{_SYM}mr_percent", unit="%"),
                    Col("rho0_even (Ohm*cm)", f"{_SYM}rho_zero_field"),
                    Col("rho0_source", f"{_SYM}rho_zero_field_source"),
                    Col("rho0_baseline", f"{_SYM}rho0_baseline"),
                    Col("rho0_end0 (Ohm*cm)", f"{_SYM}rho0_end0"),
                    Col("mr_even_percent_end0", f"{_SYM}mr_percent_end0", unit="%")],
        "capabilities": _CAPS,
    },
    "heatcapacity": {
        "fit_params": [Col("fit", None), Col("model", "lowt_fits[].key"),
                       Col("param", "lowt_fits[].params | full_fit.params (key)"),
                       Col("value", "lowt_fits[].params | full_fit.params (value)"),
                       Col("r2", "lowt_fits[].r2 | full_fit.r2")],
        "comparison": [Col("param", None), Col("lowt", "comparison.<param>.lowt"),
                       Col("full", "comparison.<param>.full"), Col("unit", None)],
        "model_curves": [Col("model", "lowt_fits[].key"),
                         Col("x", "lowt_fits[].t2_grid | full_fit.t_grid"),
                         Col("y", "lowt_fits[].cp_over_t_fit | full_fit.cp_fit"),
                         Col("in_fit_window", "lowt_fits[].in_fit_window | full_fit.in_fit_window")],
        "points": [Col("temperature (K)", "full_temperature"), Col("cp (J/(mol*K))", "full_cp")],
        "entropy": [Col("T", "entropy_temperature", unit="K"),
                    Col("S_total", "entropy_total", unit="J/(mol*K)"),
                    Col("S_magnetic", "entropy_magnetic", unit="J/(mol*K)"),
                    Col("rln_label", "entropy_rln_suggestion.label"),
                    Col("rln_matched", "entropy_rln_suggestion.matched"),
                    Col("rln_rel_err", "entropy_rln_suggestion.rel_err")],
        "field_dependence": [Col("field (Oe)", "field_groups[].field_oe", "field_oe"),
                             Col("model", "field_groups[].fits[].key"),
                             Col("param", "field_groups[].fits[].params (key)"),
                             Col("value", "field_groups[].fits[].params (value)"),
                             Col("sigma", "field_groups[].fits[].sigma"),
                             Col("identifiable", "field_groups[].fits[].identifiable"),
                             Col("railed", "field_groups[].fits[].identifiability.<p>.railed"),
                             Col("aicc", "field_groups[].fits[].aicc"),
                             Col("bic", "field_groups[].fits[].bic"),
                             Col("r2", "field_groups[].fits[].r2"),
                             Col("n_lowt", "field_groups[].n_lowt"),
                             Col("is_primary", "field_groups[].is_primary")],
        "schottky": [Col("field (Oe)", "field_groups[].field_oe", "field_oe"),
                     Col("chosen_model", "field_groups[].schottky.chosen_key"),
                     Col("param", "field_groups[].schottky.params (key)"),
                     Col("value", "field_groups[].schottky.params (value)"),
                     Col("sigma", "field_groups[].schottky.sigma"),
                     Col("delta_determined", "field_groups[].schottky.delta_determined"),
                     Col("peak_covered", "field_groups[].schottky.peak_covered"),
                     Col("railed", "field_groups[].schottky.identifiability.<p>.railed"),
                     Col("aicc", "field_groups[].schottky.aicc"),
                     Col("r2", "field_groups[].schottky.r2"),
                     Col("n_lowt", "field_groups[].n_lowt"),
                     Col("is_primary", "field_groups[].is_primary")],
        "transitions": [Col("field (Oe)", "field_groups[].field_oe", "field_oe"),
                        Col("form", "field_groups[].transition.form"),
                        Col("universality", "field_groups[].transition.universality"),
                        Col("Tc", "field_groups[].transition.Tc", unit="K"),
                        Col("Tc_sigma", "field_groups[].transition.Tc_sigma", unit="K"),
                        Col("tc_determined", "field_groups[].transition.tc_determined"),
                        Col("delta_aicc", "field_groups[].transition.delta_aicc"),
                        Col("param", "field_groups[].transition.params (key)"),
                        Col("value", "field_groups[].transition.params (value)"),
                        Col("sigma", "field_groups[].transition.sigmas"),
                        Col("advisories", "field_groups[].transition.advisories")],
        "capabilities": _CAPS,
        # review D3b: the low-T fit-window ladder, one row per rung (rung 0 = the published
        # fit). A spread is not an error bar; the rungs are what the spread is made of.
        "hc_ladder": [Col("model", "model"),
                      Col("t_max (K)", "lowt_ladder[].t_max_k"),
                      Col("t_min (K)", "lowt_ladder[].t_min_k"),
                      Col("n_points", "lowt_ladder[].n_points"),
                      Col("gamma (J/(mol*K^2))", "lowt_ladder[].gamma"),
                      Col("gamma_sigma (J/(mol*K^2))", "lowt_ladder[].sigma_gamma"),
                      Col("beta (J/(mol*K^4))", "lowt_ladder[].beta"),
                      Col("beta_sigma (J/(mol*K^4))", "lowt_ladder[].sigma_beta"),
                      Col("theta_D (K)", "lowt_ladder[].theta_D_k"),
                      Col("theta_D_sigma (K)", "lowt_ladder[].sigma_theta_D_k"),
                      Col("r2", "lowt_ladder[].r2"),
                      Col("declined", "lowt_ladder[].declined")],
    },
    "acms": {
        "chi": [Col("frequency (Hz)", "curves[].frequency_hz", "frequency_hz"),
                Col("amplitude (Oe)", "curves[].amplitude_oe", "amplitude_oe"),
                Col("field (Oe)", "curves[].field_oe", "field_oe"),
                Col("direction", "curves[].direction"),
                Col("temperature (K)", "curves[].t", "T"),
                Col("chi_prime (emu/Oe)", "curves[].chi_prime", "chi_prime"),
                Col("chi_dprime (emu/Oe)", "curves[].chi_dprime", "chi_dprime"),
                Col("chi_prime_molar (emu/(mol*Oe))", "curves[].chi_prime_molar", "chi_prime_molar"),
                Col("chi_dprime_molar (emu/(mol*Oe))", "curves[].chi_dprime_molar",
                    "chi_dprime_molar"),
                Col("m_dc (emu)", "curves[].m_dc", "m_dc")],
        "features": [Col("feature_type", None),
                     Col("frequency (Hz)", "curves[].frequency_hz", "frequency_hz"),
                     Col("amplitude (Oe)", "curves[].amplitude_oe", "amplitude_oe"),
                     Col("field (Oe)", "curves[].field_oe", "field_oe"),
                     Col("direction", "curves[].direction"),
                     Col("tc_onset (K)", "curves[].sc.tc_onset_k", "tc_onset_k"),
                     Col("tc_mid (K)", "curves[].sc.tc_mid_k", "tc_mid_k"),
                     Col("drop (emu/Oe)", "curves[].sc.drop_emu_per_oe", "drop_emu_per_oe"),
                     Col("chi_dprime_peak_T (K)", "curves[].sc.chi_dprime_peak_t_k",
                         "chi_dprime_peak_t_k"),
                     Col("T_f (K)", "curves[].peak.t_f_k", "t_f_k"),
                     Col("prominence (emu/Oe)", "curves[].peak.prominence", "prominence"),
                     Col("low_confidence", "curves[].sc|peak.low_confidence"),
                     Col("reasons", "curves[].sc|peak.reasons")],
        "capabilities": _CAPS,
    },
    "tto": {
        "tto": [Col("field (Oe)", "curves[].field_oe", "field_oe"),
                Col("direction", "curves[].direction"),
                Col("temperature (K)", "curves[].t", "T"),
                Col("kappa (W/(K*m))", "curves[].kappa", "kappa"),
                Col("kappa_std (W/(K*m))", "curves[].kappa_std", "kappa_std"),
                Col("seebeck (uV/K)", "curves[].seebeck", "seebeck"),
                Col("seebeck_std (uV/K)", "curves[].seebeck_std", "seebeck_std"),
                Col("rho (Ohm*m)", "curves[].rho", "rho_ohm_m"),
                Col("rho_std (Ohm*m)", "curves[].rho_std", "rho_std"),
                Col("zt", "curves[].zt", unit=""),
                Col("zt_std", "curves[].zt_std", unit=""),
                Col("kappa_e (W/(K*m))", "curves[].kappa_e", "kappa_e"),
                Col("kappa_ph (W/(K*m))", "curves[].kappa_ph", "kappa_ph"),
                Col("lorenz_ratio", "curves[].lorenz_ratio", unit=""),
                Col("power_factor (W/(K^2*m))", "curves[].power_factor", "power_factor"),
                Col("kappa_e_std (W/(K*m))", "curves[].kappa_e_std", "kappa_e_std"),
                Col("kappa_ph_std (W/(K*m))", "curves[].kappa_ph_std", "kappa_ph_std"),
                Col("lorenz_ratio_std", "curves[].lorenz_ratio_std", unit="")],
        "tto_summary": [Col("rrr", "rrr.rrr", unit=""),
                        Col("rrr_t_high (K)", "rrr.t_high_k", "rrr_t_high_k"),
                        Col("rrr_t_low (K)", "rrr.t_low_k", "rrr_t_low_k"),
                        Col("classification", "rrr.classification"),
                        Col("pf_at_thigh (W/(K^2*m))", "summary.pf_at_thigh", "pf_at_thigh_w_k2m"),
                        Col("zt_peak", "summary.zt_peak", unit=""),
                        Col("zt_peak_T (K)", "summary.zt_peak_t_k", "zt_peak_t_k"),
                        Col("zt_peak_at_edge", "summary.zt_peak_at_edge"),
                        Col("n_error_rows", "n_error_rows"),
                        Col("rrr_std", "rrr.rrr_std", unit=""),
                        Col("zt_peak_std", "summary.zt_peak_std", unit=""),
                        Col("kappa_ph_n", "kappa_ph_fit.n", unit=""),
                        Col("kappa_ph_n_sigma", "kappa_ph_fit.n_sigma", unit=""),
                        Col("kappa_ph_n_spread", "kappa_ph_fit.n_spread", unit=""),
                        Col("kappa_ph_n_loglog", "kappa_ph_fit.n_loglog", unit=""),
                        Col("kappa_ph_n_method_delta", "kappa_ph_fit.n_method_delta", unit=""),
                        Col("kappa_ph_b", "kappa_ph_fit.b"),
                        Col("kappa_ph_r2", "kappa_ph_fit.r2"),
                        Col("kappa_ph_window_max (K)", "kappa_ph_fit.window_k[1]",
                            "kappa_ph_window_k_max"),
                        Col("kappa_ph_flags", "kappa_ph_fit.quality_flags")],
        "capabilities": _CAPS,
    },
    "vsm": {
        # The generic point table: every non-empty numeric list in data, sorted by key
        # (pinned by the pq3 oracle goldens). Both inv_chi unit systems are declared.
        "points": [Col("chi_molar_cgs (emu/(mol*Oe))", "chi_molar_cgs"),
                   Col("chi_molar_si (m^3/mol)", "chi_molar_si"),
                   Col("field (Oe)", "field"),
                   Col("inv_chi (mol*Oe/emu)", "inv_chi"),
                   Col("inv_chi (mol/m^3)", "inv_chi"),
                   Col("moment_emu_per_g (emu/g)", "moment_emu_per_g"),
                   Col("moment_per_fu (mu_B/f.u.)", "moment_per_fu"),
                   Col("temperature (K)", "temperature"),
                   # M(H)-only file: the loops are the points table
                   Col("loop_index", "loops[] (index)")],
        "fit_params": [Col("param", "fit.params (key)"), Col("value", "fit.params (value)"),
                       Col("sigma", "fit.sigma"), Col("unit", "fit.units"),
                       Col("rung_tmin_k", "cw_ladder[].tmin_k", unit="K"),
                       Col("r2", "cw_ladder[].r2"), Col("n_points", "cw_ladder[].n_points"),
                       Col("sigma_kind", None), Col("flags", "fit.quality_flags"),
                       # only with vsm.cw_ladder_tmax_k (a T_max ladder)
                       Col("rung_tmax_k", "cw_ladder[].tmax_k", unit="K")],
        "derived": [Col("quantity", "fit.params (key)"), Col("value", "fit.params (value)"),
                    Col("sigma", "fit.sigma"), Col("unit", "fit.units"),
                    Col("model", "fit.model")],
        # 0.8.0: every M(T) block x monotone ramp (the points table carries only the
        # fitted segment). chi/inv_chi units follow unit_system.
        "t_blocks": [Col("block_index", "t_blocks[] (index)"),
                     Col("direction", "t_blocks[].direction"),
                     Col("held_field (Oe)", "t_blocks[].field_oe"),
                     Col("temperature (K)", "t_blocks[].temperature"),
                     Col("moment_per_fu (mu_B/f.u.)", "t_blocks[].moment"),
                     Col("chi (emu/(mol*Oe))", "t_blocks[].chi"),
                     Col("chi (m^3/mol)", "t_blocks[].chi"),
                     Col("inv_chi (mol*Oe/emu)", "t_blocks[].inv_chi"),
                     Col("inv_chi (mol/m^3)", "t_blocks[].inv_chi")],
        "loops": [Col("loop_index", "loops[] (index)"),
                  Col("temperature (K)", "loops[].temperature"),
                  Col("field (Oe)", "loops[].field_oe"),
                  Col("moment_per_fu (mu_B/f.u.)", "loops[].moment")],
        # Drawn Curie-Weiss curves (from 1/chi = 0 at theta to the top of the data);
        # y is 1/chi in the result's inv_chi_unit (meta.json units["model_curves.y"]).
        "model_curves": [Col("model", "fit_curve | fit_modified_curve (curie_weiss | "
                                      "curie_weiss_modified)"),
                         Col("x", "fit_curve.t_grid | fit_modified_curve.t_grid", unit="K"),
                         Col("y", "fit_curve.inv_chi_fit | fit_modified_curve.inv_chi_fit"),
                         Col("in_fit_window", "fit_curve.in_fit_window | "
                                              "fit_modified_curve.in_fit_window")],
        "capabilities": _CAPS,
    },
}

# VSM's M(H)-only points table uses loop_index/temperature/field/moment_per_fu: covered above.

#: Tables that carry no measured or fitted values: no '#' warning block (owner B8).
NON_VALUE_TABLES = frozenset({"capabilities"})

#: The header a VSM points table gets when there are no rows (D12d): the M(T) shape.
VSM_POINTS_EMPTY = ["chi_molar_cgs (emu/(mol*Oe))", "chi_molar_si (m^3/mol)", "field (Oe)",
                    "inv_chi (mol*Oe/emu)", "moment_emu_per_g (emu/g)",
                    "moment_per_fu (mu_B/f.u.)", "temperature (K)"]


def table(probe: str, name: str) -> list[Col]:
    return COLUMNS.get(probe, {}).get(name, [])


def lookup(probe: str, name: str, column: str) -> Col | None:
    for c in table(probe, name):
        if c.name == column:
            return c
    return None


def legacy_map(probe: str, name: str) -> dict[str, str]:
    """{new header: pre-0.8 header} for the renamed columns of one table."""
    return {c.name: c.old_name for c in table(probe, name) if c.old_name}


def describe(probe: str, name: str, header: list[str]) -> dict:
    """meta.json `columns` entry for one written table: {column: {unit, json_key, old_name}}.
    A column missing from the registry is described with nulls (the contract test makes
    that a failure for every example)."""
    out = {}
    for h in header:
        c = lookup(probe, name, h)
        if c is None:
            out[h] = {"unit": None, "json_key": None, "old_name": None}
        else:
            out[h] = {"unit": unit_of(c), "json_key": c.json_key, "old_name": c.old_name}
    return out



# --- direction vocabulary (owner B6, 2026-11-15) -------------------------------------------
#: 0.8.0 writes `up` / `down` / `both`, and blank when the JSON does not say. Audit of the
#: writers (2026-11-15), each label derived from what the JSON records:
#:   resistivity rho(T) curves: int sign of the sweep slope, +1 / -1, 0 = slope not finite
#:     -> up / down / blank;
#:   resistivity rho(H) curves and .mr_percent.csv: `direction` is always 0 (a display group);
#:     the label comes from the group's constituent ramps, `directions`
#:     (resistivity.py RhoHCurve): {+1, -1} -> both, {+1} -> up, {-1} -> down, none -> blank;
#:   ACMS / TTO: "up" / "down" pass through. "mixed" (a whole group the ramp split did not
#:     divide -- a defensive fallback that is unreachable today) is NOT a measured direction
#:     -> blank, never `both`;
#:   VSM t_blocks: "warming" / "cooling" -> up / down.
_DIR_WORDS = {"up": "up", "down": "down", "both": "both", "mixed": "",
              "warming": "up", "cooling": "down"}


def direction_word(value):
    if isinstance(value, bool) or value is None:
        return ""
    if isinstance(value, (int, float)):
        return {1: "up", -1: "down"}.get(int(value), "")
    return _DIR_WORDS.get(str(value), "")


def loop_direction_word(directions):
    """Label of a grouped field loop from its constituent ramps' signs (JSON `directions`)."""
    signs = {int(d) for d in (directions or []) if d in (1, -1)}
    if signs == {1, -1}:
        return "both"
    if signs == {1}:
        return "up"
    if signs == {-1}:
        return "down"
    return ""
