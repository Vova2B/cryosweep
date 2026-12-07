from __future__ import annotations
import contextvars, csv, json, math, numbers, pathlib
from cryosweep_core.io import export_contract as _ec
from cryosweep_core.fitting.transport import POWER_LAW_DECLINE_FLAGS, ARRHENIUS_DECLINE_FLAGS
from cryosweep_core.fitting.heat_capacity import LOWT_LATTICE_KEYS
from cryosweep_core.io.columns import rho_factor, UNIT_OHM_M, UNIT_OHM_CM


#: First line of every Hall CSV comment block. MUST stay free of commas -- see
#: _write_warning_block's docstring for the measurement that makes that load-bearing.
_READ_HINT = "cryosweep: this file has a comment header - re-read with comment='#'"


def _sib(stem, suffix):
    """`stem` + suffix, never with_suffix: `--out run_0.5T` must not become run_0.points.csv
    (2026-11-14 review D9 -- two runs named ..._0.5T and ..._0.7T overwrote each other)."""
    return stem.with_name(stem.name + suffix)


#: --legacy-names (owner B5, 2026-11-15): pre-0.8 headers and direction encoding, 0.8.x only.
_LEGACY = contextvars.ContextVar("cryosweep_export_legacy_names", default=False)


def _dir(value):
    """One direction vocabulary (up/down/both/blank) -- see export_contract.direction_word.
    Under --legacy-names the JSON value is written unchanged, as before 0.8.0."""
    if _LEGACY.get():
        return value
    return _ec.direction_word(value)


def _loop_dir(curve):
    """A resistivity rho(H) display group: labelled from its constituent ramps (JSON
    `directions`), not assumed bidirectional. Legacy: the JSON `direction` (0) as before."""
    if _LEGACY.get():
        return curve.get("direction")
    return _ec.loop_direction_word(curve.get("directions"))


def _write_warning_block(stem, csv_path, warnings):
    """Run-level warnings survive export BOTH ways (owner, 2026-09-07): a leading '#'
    block that cannot be separated from the data, and a sibling .warnings.txt that a
    spreadsheet cannot mangle.

    NB Python's csv module has NO comment support -- csv.DictReader would take the first
    '#' line as the header row -- so every reader in this repo strips '#' lines first.
    pandas needs comment="#". This is a documented parse-contract change.

    The block therefore OPENS with a short comma-free marker line, and that detail is
    load-bearing rather than decorative. Measured on a real export: with warning prose
    first, `pandas.read_csv(path)` returned a (10, 3) DataFrame of nonsense and raised
    NOTHING, because the prose contains commas and pandas split the header line into three
    plausible-looking columns. A comma-free first line removes that: the naive read becomes
    either a ParserError or a single column whose NAME is the remedy -- which of the two
    depends on pandas' implicit-index heuristic and so on the incidental column count (every
    artifact this project produces today raises; a 25-column case was measured giving the
    one-column form). Either way it can no longer come back as a plausible multi-column frame,
    which is the only outcome that matters. csv.DictReader's bogus first key likewise becomes
    the remedy sentence. Readers that honour '#' (numpy.loadtxt, Origin, gnuplot) skip it like
    any other comment. A wrong number that announces itself beats a wrong number that does not.
    """
    if not warnings:
        return None
    body = f"# {_READ_HINT}\n" + "".join(f"# {w}\n" for w in warnings)
    p = pathlib.Path(csv_path)
    p.write_text(body + p.read_text(encoding="utf-8"), encoding="utf-8")
    if stem is None:
        return None
    wp = _sib(stem, ".warnings.txt")
    wp.write_text("\n".join(warnings) + "\n", encoding="utf-8")
    return str(wp)


def _export_hall(result, stem) -> dict:
    d = result.data
    out = {}
    pts = d.get("points", [])
    pp = _sib(stem, ".points.csv")
    # #20: `derived_flags` appended after the existing columns (name-keyed safe) — the
    # ";".join encoding matches power_law_flags/kappa_ph_flags.
    # 2026-09-07 (spec §4.7) appended after the existing eleven, so name-keyed readers
    # are unaffected. POSITIONAL readers (Origin templates) break -- the same trade-off
    # documented for the TTO 9 -> 20 column change. Controller audit after Task 7: the
    # ladder spread is named `r_h_window_spread_not_an_error_bar`, NOT `r_h_spread` --
    # a column called r_h_spread sitting beside two columns called r_h_sigma* is the
    # exact accident the VSM ladder export's own comment records happening for real
    # (a reader publishing theta = -50.27 +- 0.99 K because a spread sat in a
    # sigma-shaped column). The rungs themselves go to a sibling .hall_ladder.csv below.
    fields = ["temperature (K)", "R_H (m^3/C)", "R_H_raw (m^3/C)", "slope (Ohm/T)", "r2",
              "antisymmetrized", "carrier_n (1/m^3)", "carrier_type", "rho_xx (Ohm*m)",
              "mobility (m^2/Vs)", "derived_flags",
              "n_points", "r_h_sigma (m^3/C)", "r_h_sigma_instrument (m^3/C)",
              "carrier_n_sigma (1/m^3)", "carrier_n_sigma_instrument (1/m^3)",
              "mobility_sigma (m^2/Vs)", "mobility_sigma_instrument (m^2/Vs)",
              "sigma_zero_dof", "rho_xx_field_oe (Oe)",
              "r_h_window_spread_not_an_error_bar (m^3/C)", "thickness_m", "geometry_sign",
              "carrier_n_withheld (1/m^3)", "carrier_type_withheld",
              "mobility_withheld (m^2/Vs)",
              # 2026-09-14: the residual sigma's decline reason, beside sigma_zero_dof's
              # (they are distinct: n < 3 vs. residuals that vanished with DOF to spare)
              "sigma_degenerate",
              # 2026-09-14: sign confidence Phi(|R_H|/sigma) and the EXACT +-1 sigma
              # interval on n (a transform of the reciprocal, not a propagation) -- the
              # linearized carrier_n_sigma columns above are valid only for sigma << |R_H|
              "carrier_sign_confidence", "carrier_n_ci_low (1/m^3)", "carrier_n_ci_high (1/m^3)"]
    # 2026-11-19 (appended; not in --legacy-names, which reproduces 0.7's header): the
    # headline fit's window and model, both fits' R_H and the free fit's intercept.
    window_cols = {"fit_bmax (T)": "fit_bmax_T", "r_h_fit_model": "r_h_fit_model",
                   "R_H_free_intercept (m^3/C)": "R_H_free_intercept",
                   "R_H_through_origin (m^3/C)": "R_H_through_origin",
                   "asym_intercept_free (Ohm)": "asym_intercept_free_ohm"}
    # 0.8.0 loop instance identity (appended; not in --legacy-names either): two loops
    # measured at one temperature are two rows, told apart by these -- never by temperature
    # alone. t_start/t_end: hours after the file's first timed row.
    loop_cols = {"loop_index": "loop_index", "n_loops_at_temperature": "n_loops_at_temperature",
                 "t_start (h)": "t_start_h", "t_end (h)": "t_end_h"}
    if not _LEGACY.get():
        fields += list(window_cols) + list(loop_cols)
    with pp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader()
        for p in pts:
            withheld = p.get("withheld") or {}
            w.writerow({"temperature (K)": p.get("temperature"), "R_H (m^3/C)": p.get("R_H"),
                        "R_H_raw (m^3/C)": p.get("R_H_raw"), "slope (Ohm/T)": p.get("slope_ohm_per_T"),
                        "r2": p.get("r2"), "antisymmetrized": p.get("antisymmetrized"),
                        "carrier_n (1/m^3)": p.get("carrier_n"), "carrier_type": p.get("carrier_type"),
                        "rho_xx (Ohm*m)": p.get("rho_xx"), "mobility (m^2/Vs)": p.get("mobility"),
                        "derived_flags": ";".join(p.get("derived_flags") or []),
                        "n_points": p.get("n_points"),
                        "r_h_sigma (m^3/C)": p.get("r_h_sigma"),
                        "r_h_sigma_instrument (m^3/C)": p.get("r_h_sigma_instrument"),
                        "carrier_n_sigma (1/m^3)": p.get("carrier_n_sigma"),
                        "carrier_n_sigma_instrument (1/m^3)": p.get("carrier_n_sigma_instrument"),
                        "mobility_sigma (m^2/Vs)": p.get("mobility_sigma"),
                        "mobility_sigma_instrument (m^2/Vs)": p.get("mobility_sigma_instrument"),
                        "sigma_zero_dof": p.get("sigma_zero_dof"),
                        "rho_xx_field_oe (Oe)": p.get("rho_xx_field_oe"),
                        "r_h_window_spread_not_an_error_bar (m^3/C)": p.get("r_h_spread"),
                        "thickness_m": d.get("thickness_m"), "geometry_sign": d.get("geometry_sign"),
                        "carrier_n_withheld (1/m^3)": withheld.get("carrier_n"),
                        "carrier_type_withheld": withheld.get("carrier_type"),
                        "mobility_withheld (m^2/Vs)": withheld.get("mobility"),
                        "sigma_degenerate": p.get("sigma_degenerate"),
                        "carrier_sign_confidence": p.get("carrier_sign_confidence"),
                        "carrier_n_ci_low (1/m^3)": p.get("carrier_n_ci_low"),
                        "carrier_n_ci_high (1/m^3)": p.get("carrier_n_ci_high"),
                        **{c: p.get(k) for c, k in window_cols.items()},
                        **{c: p.get(k) for c, k in loop_cols.items()}})
    out["points"] = str(pp)
    # Controller audit (d): the ladder RUNGS, not only their spread, one row per
    # (temperature, rung) -- a lone spread number says the window moved R_H by some
    # amount but not which window did it or how many rungs were excluded as unresolved.
    # A file/point with no ladder produces no sibling at all (`_export_mag`'s `if ladder:`
    # idiom), so nothing changes for a gated run or for hall_tdep (no ladder concept).
    ladder_rows = [(p.get("temperature"), p.get("loop_index"), r)
                   for p in pts for r in (p.get("r_h_ladder") or [])]
    if ladder_rows:
        lp = _sib(stem, ".hall_ladder.csv")
        with lp.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            legacy = _LEGACY.get()          # 0.7's header: no loop_index column
            w.writerow(["temperature (K)", "f", "R_H (m^3/C)", "sigma (m^3/C)",
                        "sigma_kind", "r2", "n_points", "unresolved",
                        *([] if legacy else ["loop_index"])])
            for T, li, r in ladder_rows:
                w.writerow([T, r.get("f"), r.get("R_H"), r.get("sigma"), r.get("sigma_kind"),
                            r.get("r2"), r.get("n_points"), r.get("unresolved"),
                            *([] if legacy else [li])])
        out["hall_ladder"] = str(lp)
    # 2026-10: branch-resolved AHE (HallCfg.ahe_branch), one row per temperature: the down
    # branch only (the up curve is its mirror image). The fit and step estimators sit in
    # separate columns and are never merged; the scan is a third, diagnostic column.
    # Absent when the opt-in path did not run -- no sibling at all.
    ahe_pts = [p for p in pts if p.get("ahe")]
    if ahe_pts:
        ap = _sib(stem, ".hall_ahe.csv")
        cols = [("temperature (K)", None), ("b_min (T)", "b_min_T"), ("H_c (T)", "hc_T"),
                ("H_c_source", "hc_source"), ("fit_window_min (T)", "fit_window_min_T"),
                ("R0 (m^3/C)", "R0"), ("R0_sigma (m^3/C)", "R0_sigma"),
                ("rho_ahe_fit (Ohm*m)", "rho_ahe_ohm_m"),
                ("rho_ahe_fit_sigma (Ohm*m)", "rho_ahe_sigma_ohm_m"),
                ("rho_ahe_fit_spread (Ohm*m)", "rho_ahe_spread_ohm_m"),
                ("R0_spread (m^3/C)", "R0_spread"),
                ("rho_ahe_step (Ohm*m)", "rho_ahe_step_ohm_m"),
                ("rho_ahe_step_sigma (Ohm*m)", "rho_ahe_step_sigma_ohm_m"),
                ("step_at_B (T)", "step_bc_T"),
                ("rho_ahe_step_scan (Ohm*m)", "rho_ahe_step_scan_ohm_m"),
                ("rho_ahe_step_scan_sigma (Ohm*m)", "rho_ahe_step_scan_sigma_ohm_m"),
                ("step_scan_at_B (T)", "step_scan_bc_T"),
                ("R0_slope (Ohm/T)", "R0_slope_ohm_per_T"),
                ("R0_slope_sigma (Ohm/T)", "R0_slope_sigma_ohm_per_T"),
                ("R_ahe_fit (Ohm)", "R_ahe_ohm"), ("R_ahe_fit_sigma (Ohm)", "R_ahe_sigma_ohm"),
                ("R_ahe_fit_spread (Ohm)", "R_ahe_spread_ohm"),
                ("R0_slope_spread (Ohm/T)", "R0_slope_spread_ohm_per_T"),
                ("R_ahe_step (Ohm)", "R_ahe_step_ohm"),
                ("R_ahe_step_sigma (Ohm)", "R_ahe_step_sigma_ohm"),
                ("R_ahe_step_scan (Ohm)", "R_ahe_step_scan_ohm"),
                ("R_ahe_step_scan_sigma (Ohm)", "R_ahe_step_scan_sigma_ohm"),
                ("coercive_field (T)", None), ("coercive_field_sigma (T)", None),
                ("remanence (Ohm)", None), ("remanence_sigma (Ohm)", None), ("n_fit", None),
                ("drift (Ohm/s)", "drift_ohm_per_s"),
                ("drift_sigma (Ohm/s)", "drift_sigma_ohm_per_s"),
                ("dropped_first_reading", "dropped_first_reading"), ("flags", None)]
        with ap.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([c for c, _k in cols])
            for p in ahe_pts:
                a = p["ahe"]
                dn = a.get("down") or {}
                extra = {"temperature (K)": p.get("temperature"),
                         "coercive_field (T)": dn.get("coercive_field_T"),
                         "coercive_field_sigma (T)": dn.get("coercive_field_sigma_T"),
                         "remanence (Ohm)": dn.get("remanence_ohm"),
                         "remanence_sigma (Ohm)": dn.get("remanence_sigma_ohm"),
                         "n_fit": dn.get("n_fit"),
                         # both lists carry the fit flags (the top level repeats the branch's,
                         # _ahe_fit_flags): each flag once, in order
                         "flags": ";".join(dict.fromkeys([*(a.get("flags") or []),
                                                          *(dn.get("flags") or [])]))}
                w.writerow([extra[c] if k is None else a.get(k) for c, k in cols])
        out["hall_ahe"] = str(ap)
        # the fit-window ladder behind the spread columns, one row per temperature x rung
        lad = [(p.get("temperature"), r) for p in ahe_pts for r in (p["ahe"].get("fit_ladder") or [])]
        if lad:
            lp = _sib(stem, ".hall_ahe_ladder.csv")
            with lp.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["temperature (K)", "b_min (T)", "R_ahe (Ohm)", "R_ahe_sigma (Ohm)",
                            "R0_slope (Ohm/T)", "R0_slope_sigma (Ohm/T)", "n_points",
                            "unresolved"])
                for T, r in lad:
                    w.writerow([T, r.get("b_min_T"), r.get("R_ahe_ohm"), r.get("R_ahe_sigma_ohm"),
                                r.get("R0_slope_ohm_per_T"), r.get("R0_slope_sigma_ohm_per_T"),
                                r.get("n_points"), r.get("unresolved")])
            out["hall_ahe_ladder"] = str(lp)
        # 0.8.0 (D12f/m4): the down-branch antisymmetrised curve the AHE numbers come from.
        # Absent when no point carries one -- no sibling at all.
        drows = [(p.get("temperature"), (p["ahe"].get("down") or {})) for p in ahe_pts]
        drows = [(T, dn) for T, dn in drows if dn.get("field_T")]
        if drows:
            dp = _sib(stem, ".hall_ahe_down.csv")
            with dp.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["temperature (K)", "field (T)", "R_xy_asym (Ohm)", "virgin_derived"])
                for T, dn in drows:
                    vd = dn.get("virgin_derived") or []
                    for i, (b, r) in enumerate(zip(dn["field_T"], dn.get("R_xy_asym_ohm") or [])):
                        w.writerow([T, b, r, vd[i] if i < len(vd) else ""])
            out["hall_ahe_down"] = str(dp)
    # 0.8.0 (D12f, owner B7): the per-temperature sweeps exactly as the JSON holds them --
    # raw R_xy(B), the antisymmetrised R(|B|), and R_xx(B) when a longitudinal channel was
    # given. No sigma column (the JSON has no per-point sigma) and no up/down split (the JSON
    # does not split the raw sweep into branches): either would be invented data.
    cp = _sib(stem, ".curves.csv")
    with cp.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["temperature (K)", "curve_type", "field (T)", "R (Ohm)"])
        for p in pts:
            T = p.get("temperature")
            for tag, bk, rk in (("R_xy_raw", "field_raw_T", "R_xy_raw"),
                                ("R_xy_antisym", "field_asym_T", "R_asym"),
                                ("R_xx_raw", "field_rxx_T", "R_xx_raw")):
                for b, r in zip(p.get(bk) or [], p.get(rk) or []):
                    w.writerow([T, tag, b, r])
    out["curves"] = str(cp)
    return out


def _export_hall_tdep(result, stem) -> dict:
    """Per-point CSV for the temp-dep Hall reconstruction. Before 2026-09-05 (KNOWN-ISSUES
    21) hall_tdep fell through to the probe-generic exporter, whose point-column scan finds
    no top-level numeric lists on this schema — the CSV was an EMPTY shell. New file, no
    existing readers to break; columns name-keyed like every other probe."""
    d = result.data
    out = {}
    pts = d.get("points", [])
    pp = _sib(stem, ".points.csv")
    # 2026-09-07 (spec §4.7): the original twelve keep their names and order; the
    # appended set mirrors _export_hall's (sigma families named apart, withheld values,
    # fit provenance) minus the ladder columns -- hall_tdep has no ladder concept at all
    # (controller audit, scope guard). `derived_flags` previously reached NO column here
    # (global note #2), so the withheld-value reason had nowhere to land.
    fields = ["temperature (K)", "R_H (m^3/C)", "r_h_method", "r2", "antisym_points",
              "carrier_n (1/m^3)", "carrier_type", "rho_xx (Ohm*m)", "mobility (m^2/Vs)",
              "low_confidence", "excitation (uA)", "current_density_J (A/m^2)",
              "derived_flags",
              "r_h_sigma (m^3/C)", "r_h_sigma_instrument (m^3/C)",
              "carrier_n_sigma (1/m^3)", "carrier_n_sigma_instrument (1/m^3)",
              "mobility_sigma (m^2/Vs)", "mobility_sigma_instrument (m^2/Vs)",
              "sigma_zero_dof", "rho_xx_field_oe (Oe)",
              "thickness_m", "geometry_sign",
              "carrier_n_withheld (1/m^3)", "carrier_type_withheld",
              "mobility_withheld (m^2/Vs)",
              # 2026-09-14: the residual sigma's decline reason, beside sigma_zero_dof's
              # (they are distinct: n < 3 vs. residuals that vanished with DOF to spare)
              "sigma_degenerate",
              # 2026-09-14: sign confidence Phi(|R_H|/sigma) and the EXACT +-1 sigma
              # interval on n (a transform of the reciprocal, not a propagation) -- the
              # linearized carrier_n_sigma columns above are valid only for sigma << |R_H|
              "carrier_sign_confidence", "carrier_n_ci_low (1/m^3)", "carrier_n_ci_high (1/m^3)"]
    # 0.8.0 (KNOWN-ISSUES 57; appended, not in --legacy-names, which reproduces 0.7's header):
    # the odd-part verdicts n rests on; the odd part itself, per |B|, is in the
    # <stem>.odd_part.csv sibling
    if not _LEGACY.get():
        fields += ["odd_linearity", "odd_slope_rel_spread", "pair_flags"]
    with pp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader()
        for p_ in pts:
            withheld = p_.get("withheld") or {}
            w.writerow({"temperature (K)": p_.get("temperature"),
                        "R_H (m^3/C)": p_.get("R_H"),
                        "r_h_method": p_.get("r_h_method"),
                        "r2": p_.get("r2"),
                        "antisym_points": p_.get("antisym_points"),
                        "carrier_n (1/m^3)": p_.get("carrier_n"),
                        "carrier_type": p_.get("carrier_type"),
                        "rho_xx (Ohm*m)": p_.get("rho_xx"),
                        "mobility (m^2/Vs)": p_.get("mobility"),
                        "low_confidence": p_.get("low_confidence"),
                        "excitation (uA)": p_.get("excitation_uA"),
                        "current_density_J (A/m^2)": p_.get("current_density_J"),
                        "derived_flags": ";".join(p_.get("derived_flags") or []),
                        "r_h_sigma (m^3/C)": p_.get("r_h_sigma"),
                        "r_h_sigma_instrument (m^3/C)": p_.get("r_h_sigma_instrument"),
                        "carrier_n_sigma (1/m^3)": p_.get("carrier_n_sigma"),
                        "carrier_n_sigma_instrument (1/m^3)": p_.get("carrier_n_sigma_instrument"),
                        "mobility_sigma (m^2/Vs)": p_.get("mobility_sigma"),
                        "mobility_sigma_instrument (m^2/Vs)": p_.get("mobility_sigma_instrument"),
                        "sigma_zero_dof": p_.get("sigma_zero_dof"),
                        "rho_xx_field_oe (Oe)": p_.get("rho_xx_field_oe"),
                        "thickness_m": d.get("thickness_m"), "geometry_sign": d.get("geometry_sign"),
                        "carrier_n_withheld (1/m^3)": withheld.get("carrier_n"),
                        "carrier_type_withheld": withheld.get("carrier_type"),
                        "mobility_withheld (m^2/Vs)": withheld.get("mobility"),
                        "sigma_degenerate": p_.get("sigma_degenerate"),
                        "carrier_sign_confidence": p_.get("carrier_sign_confidence"),
                        "carrier_n_ci_low (1/m^3)": p_.get("carrier_n_ci_low"),
                        "carrier_n_ci_high (1/m^3)": p_.get("carrier_n_ci_high"),
                        "odd_linearity": p_.get("odd_linearity"),
                        "odd_slope_rel_spread": p_.get("odd_slope_rel_spread"),
                        "pair_flags": ";".join(p_.get("pair_flags") or [])})
    out["points"] = str(pp)
    # KNOWN-ISSUES 57: the antisymmetric part is a measurement whether or not a carrier
    # density is derived from it -- one row per (temperature, |B|), long format. Written only
    # when some point has one (same idiom as the hall ladder sibling).
    odd_rows = [(p_, i) for p_ in pts for i in range(len(p_.get("odd_fields_T") or []))]
    if odd_rows:
        op = _sib(stem, ".odd_part.csv")
        with op.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["temperature (K)", "field (T)", "R_asym/B (Ohm/T)",
                        "rho_xy_odd (Ohm*m)", "odd_linearity", "pair_flags",
                        "time_separation (h)",
                        # stack integration: the same value in Ohm*cm, the unit of every
                        # resistivity column the resistivity exports write, converted by
                        # the one table (io.columns.rho_factor); appended last
                        "rho_xy_odd (Ohm*cm)"])
            to_cm = rho_factor(UNIT_OHM_M, UNIT_OHM_CM)
            for p_, i in odd_rows:
                rho = p_.get("rho_xy_odd_ohm_m") or []
                rho_i = rho[i] if i < len(rho) else None
                chk = next((c for c in (p_.get("pair_checks") or [])
                            if abs(c.get("field_T", float("nan"))
                                   - p_["odd_fields_T"][i]) < 1e-9), {})
                w.writerow([p_.get("temperature"), p_["odd_fields_T"][i],
                            p_["odd_slopes_ohm_per_T"][i],
                            rho[i] if i < len(rho) else None,
                            p_.get("odd_linearity"),
                            ";".join(chk.get("flags") or []),
                            chk.get("time_separation_h"),
                            None if rho_i is None else rho_i * to_cm])
        out["odd_part"] = str(op)
    return out


def _export_resistivity(result, stem) -> dict:
    d = result.data
    out = {}
    # 1) curves: tidy long format, one row per physical point
    cp = _sib(stem, ".curves.csv")
    # 0.8.0 names (B5; pre-0.8 names via --legacy-names): bridge -> channel (the JSON key
    # and .mr_percent.csv already say channel), units in the headers.
    fields = ["channel", "curve_type", "held_field (Oe)", "held_temperature (K)",
              "direction", "x", "x_unit", "rho (Ohm*cm)"]
    with cp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for b in d.get("bridges", []):
            ch = b["channel"]
            for c in b.get("rho_t_curves", []):
                for x, y in zip(c["temperature"], c["rho"]):
                    w.writerow({"channel": ch, "curve_type": "rho_T",
                                "held_field (Oe)": c.get("held_field_oe"),
                                "held_temperature (K)": "",
                                "direction": _dir(c.get("direction")), "x": x, "x_unit": "K",
                                "rho (Ohm*cm)": y})
            for c in b.get("rho_h_curves", []):
                for x, y in zip(c["field"], c["rho"]):
                    # a rho(H) display group: direction from its constituent ramps
                    # (JSON `directions`: both / up / down / blank), owner B6
                    w.writerow({"channel": ch, "curve_type": "rho_H",
                                "held_field (Oe)": "",
                                "held_temperature (K)": c.get("held_temp_k"),
                                "direction": _loop_dir(c),
                                "x": x, "x_unit": "Oe", "rho (Ohm*cm)": y})
    out["curves"] = str(cp)
    # 2) derived: per-bridge scalars
    dp = _sib(stem, ".derived.csv")
    with dp.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        # F1 (final-review): the four honesty columns are APPENDED last, so the original 13
        # keep their names and order (name-keyed readers unaffected; positional readers see
        # 13 -> 17, the same I11 disclosure as the TTO summary CSV's 9 -> 20 growth).
        # Before this, .derived.csv wrote `power_law_n = 0.649` and `rrr = 18.52` BARE while
        # the GUI, for the identical file, said "WINDOW-SENSITIVE: n(15->30 K) = 3.04->0.649".
        # The CSV is the surface the owner publishes from — the number this slice exists to
        # stop being published alone was still leaving through it. `power_law_flags` uses the
        # same ";".join encoding as `kappa_ph_flags` (';' needs no escaping under a ','
        # delimiter — it round-trips through any RFC-4180 reader).
        w.writerow(["channel", "rho_source", "classification", "rrr",
                    "rrr_t_high", "rrr_t_low", "residual_rho_ohm_cm",
                    "power_law_n", "power_law_A", "power_law_r2",
                    "tc_onset_k", "tc_mid_k", "tc_zero_k",
                    "rrr_std", "power_law_n_sigma", "power_law_n_spread",
                    "power_law_flags",
                    # 2026-09-05 activated transport: 17 -> 23, appended last (name-keyed
                    # safe). The gap column carries its assumption in its NAME - E_g = 2*E_a
                    # only if intrinsic; declined fits leave every numeric cell blank.
                    "arrhenius_ea_mev", "arrhenius_ea_sigma_mev",
                    "arrhenius_ea_spread_mev", "arrhenius_r2",
                    "e_g_assuming_intrinsic_mev", "arrhenius_flags",
                    # 2026-11-14 RRR definition (review D2): 23 -> 28, appended last. A
                    # partial ramp leaves rrr blank and carries the endpoint ratio here.
                    "rrr_basis", "rrr_declined", "rho_ratio",
                    "rho_ratio_t_high", "rho_ratio_t_low"])
        for b in d.get("bridges", []):
            pl = b.get("power_law") or {}
            params = pl.get("params", {})
            # Widest rho(T) ramp carrying a Tc (own copy of the selection logic; export
            # must not depend on the matplotlib-importing render layer — deliberate duplication).
            tc = next((c for c in sorted(b.get("rho_t_curves", []),
                                         key=lambda c: -(c.get("n_points") or 0))
                       if c.get("tc_mid_k") is not None), {})
            pl_flags = ";".join(pl.get("quality_flags") or []) if pl else None
            # Declined fit -> the numeric cells are BLANK and `power_law_flags` carries the
            # reason. The CSV is the surface the owner publishes from, so a search bound or
            # an unresolved exponent must not leave here as a bare number (same rule as the
            # TTO kappa_ph cells).
            if set(pl.get("quality_flags") or []) & POWER_LAW_DECLINE_FLAGS:
                pl, params = {"quality_flags": pl.get("quality_flags")}, {}
            ar = b.get("arrhenius") or {}
            ar_flags = ";".join(ar.get("quality_flags") or []) if ar else None
            ar_params = ar.get("params", {})
            if set(ar.get("quality_flags") or []) & ARRHENIUS_DECLINE_FLAGS:
                ar, ar_params = {"quality_flags": ar.get("quality_flags")}, {}
            w.writerow([b["channel"], b["rho_source"], b["classification"], b.get("rrr"),
                        b.get("rrr_t_high"), b.get("rrr_t_low"), b.get("residual_rho"),
                        params.get("n"), params.get("A"), pl.get("r2"),
                        tc.get("tc_onset_k"), tc.get("tc_mid_k"), tc.get("tc_zero_k"),
                        b.get("rrr_std"), (pl.get("sigma") or {}).get("n"),
                        b.get("power_law_n_spread"), pl_flags,
                        ar_params.get("e_a_mev"), (ar.get("sigma") or {}).get("e_a_mev"),
                        (b.get("arrhenius_ea_spread_mev") if ar_params else None),
                        ar.get("r2"), ar_params.get("e_g_assuming_intrinsic_mev"),
                        ar_flags, b.get("rrr_basis"), b.get("rrr_declined"),
                        b.get("rho_ratio"), b.get("rho_ratio_t_high"),
                        b.get("rho_ratio_t_low")])
    out["derived"] = str(dp)
    # 5) magnetoresistance: one row per grouped field loop
    mrp = _sib(stem, ".mr_percent.csv")
    with mrp.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        # 0.8.0: branch-paired even-part and loop-instance columns APPENDED (name-keyed
        # readers unaffected; --legacy-names writes 0.7's six columns only). The one-branch
        # MR never travels without mr_odd_contaminated next to it.
        legacy = _LEGACY.get()
        w.writerow(["channel", "held_temperature (K)", "max_abs_field (Oe)", "direction",
                    "mr_percent_at_max_field", "low_confidence",
                    *([] if legacy else _MR_SYM_COLS)])
        for b in d.get("bridges", []):
            for c in b.get("rho_h_curves", []):
                if c.get("mr_percent_at_max_field") is None:
                    continue
                s = c.get("symmetrization") or {}
                w.writerow([b["channel"], c.get("held_temp_k"), c.get("max_abs_field_oe"),
                            _loop_dir(c),
                            c.get("mr_percent_at_max_field"),
                            c.get("low_confidence"),
                            *([] if legacy else [
                                ("" if c.get("mr_odd_contaminated") is None
                                 else c.get("mr_odd_contaminated")),
                                _blank(s.get("mr_percent_at_max_field")),
                                _blank(s.get("max_abs_field_oe")),
                                _blank(s.get("rho_zero_field")),
                                s.get("rho_zero_field_source", ""), _blank(s.get("odd_fraction")),
                                _blank(s.get("noise_fraction")), _blank(s.get("drift_per_hour")),
                                _blank(s.get("drift_sigma_per_hour")),
                                ";".join(s.get("flags") or []),
                                _blank(s.get("zero_field_tol_oe")),
                                s.get("zero_field_tol_source", ""),
                                c.get("mr_loop_index", 0), c.get("n_loops_at_temperature", 1),
                                _blank(c.get("mr_percent_at_common_field")),
                                _blank(c.get("mr_common_field_T")),
                                c.get("mr_common_field_basis") or "",
                                _blank(c.get("mr_raw_percent_at_common_field")),
                                _blank(c.get("mr_odd_percent_at_common_field")),
                                ";".join(c.get("mr_flags") or []),
                                s.get("rho0_baseline", ""),
                                _blank(s.get("rho0_remanent_pair")),
                                _blank(s.get("rho0_main_post_mean")),
                                s.get("rho0_down_method", ""),
                                c.get("mr_common_field_pairing") or "",
                                _blank(s.get("rho0_end0")),
                                _blank(s.get("rho0_band_min")),
                                _blank(s.get("rho0_band_max")),
                                _blank(s.get("rho0_end_reading_rel_diff")),
                                _blank(c.get("mr_percent_at_common_field_end0")),
                                _blank(s.get("mr_percent_at_max_field_end0")),
                                _blank(s.get("rho0_uncorrected")),
                                _blank(s.get("rho0_drift_rel_shift")),
                                _blank(c.get("mr_percent_at_common_field_uncorrected")),
                                _blank(s.get("mr_percent_at_max_field_uncorrected"))])])
    out["mr_percent"] = str(mrp)
    # 6) branch-paired even/odd curves: one row per main-branch field with a mirror reading
    mep = _sib(stem, ".mr_even.csv")
    with mep.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["channel", "held_temperature (K)", "field (Oe)", "rho_even (Ohm*cm)",
                    "rho_odd (Ohm*cm)", "mr_even_percent", "rho0_even (Ohm*cm)",
                    "rho0_source", "rho0_baseline", "rho0_end0 (Ohm*cm)",
                    "mr_even_percent_end0"])
        for b in d.get("bridges", []):
            for c in b.get("rho_h_curves", []):
                s = c.get("symmetrization") or {}
                if not s.get("applicable"):
                    continue
                m0 = s.get("mr_percent_end0") or [None] * len(s.get("field", []))
                for x, e, o, m, me in zip(s.get("field", []), s.get("rho_even", []),
                                          s.get("rho_odd", []), s.get("mr_percent", []), m0):
                    w.writerow([b["channel"], c.get("held_temp_k"), x, e, o, m,
                                s.get("rho_zero_field"), s.get("rho_zero_field_source"),
                                s.get("rho0_baseline", ""), _blank(s.get("rho0_end0")),
                                _blank(me)])
    out["mr_even"] = str(mep)
    return out


#: .mr_percent.csv columns appended in 0.8.0 (branch-paired odd/even separation, loop
#: instances); declared in export_contract.COLUMNS["resistivity"]["mr_percent"].
_MR_SYM_COLS = ["mr_odd_contaminated", "mr_even_percent_at_max_field",
                "mr_even_max_abs_field (Oe)", "rho0_even (Ohm*cm)", "rho0_source",
                "odd_fraction", "noise_fraction", "drift_per_hour (Ohm*cm/h)",
                "drift_sigma_per_hour (Ohm*cm/h)", "symmetrization_flags",
                "rho0_zero_field_tol (Oe)", "rho0_zero_field_tol_source",
                "mr_loop_index", "n_loops_at_temperature",
                "mr_percent_at_common_field", "mr_common_field (T)", "mr_common_field_basis",
                "mr_raw_percent_at_common_field", "mr_odd_percent_at_common_field",
                "mr_flags", "rho0_baseline", "rho0_remanent_pair (Ohm*cm)",
                "rho0_main_post_mean (Ohm*cm)", "rho0_down_method",
                "mr_common_field_pairing", "rho0_end0 (Ohm*cm)", "rho0_band_min (Ohm*cm)",
                "rho0_band_max (Ohm*cm)", "rho0_end_reading_rel_diff",
                "mr_percent_at_common_field_end0", "mr_even_percent_at_max_field_end0",
                "rho0_uncorrected (Ohm*cm)", "rho0_drift_rel_shift",
                "mr_percent_at_common_field_uncorrected",
                "mr_even_percent_at_max_field_uncorrected"]


def _blank(v):
    return "" if v is None else v


def _export_heatcapacity(result, stem) -> dict:
    d = result.data; out = {}
    # 1) fit params: one row per low-T model + the full-range fit
    fp = _sib(stem, ".fit_params.csv")
    with fp.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["fit", "model", "param", "value", "r2"])
        for mf in d.get("lowt_fits", []):
            for k, v in (mf.get("params") or {}).items():
                w.writerow(["lowt", mf.get("key"), k, v, mf.get("r2")])
        ff = d.get("full_fit") or {}
        if ff.get("ok"):
            for k, v in (ff.get("params") or {}).items():
                fx = "fixed" if (ff.get("fixed") or {}).get(k) else "free"
                w.writerow(["full", "debye_einstein", f"{k} ({fx})", v, ff.get("r2")])
    out["fit_params"] = str(fp)
    # 2) comparison
    cp_ = _sib(stem, ".comparison.csv")
    comp = d.get("comparison") or {}
    with cp_.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["param", "lowt", "full", "unit"])
        units = {"gamma": "J/(mol*K^2)", "theta_D": "K", "r2": ""}
        for k in ("gamma", "theta_D", "r2"):
            row = comp.get(k, {})
            w.writerow([k, row.get("lowt"), row.get("full"), units[k]])
    out["comparison"] = str(cp_)
    # 3) model curves (tidy long)
    mc = _sib(stem, ".model_curves.csv")
    with mc.open("w", newline="", encoding="utf-8") as f:
        # A curve spans more than its fit window (Debye-Einstein: 0 K to the highest data
        # temperature; low-T: T^2 = 0 to the window top). in_fit_window = 1 on the rows the
        # fit was judged on, 0 on the rows that are the model carried outside it. The flag
        # comes from the fit itself -- never recomputed here from rounded bounds.
        w = csv.writer(f); w.writerow(["model", "x", "y", "in_fit_window"])

        def _rows(tag, xs, ys, flags):
            flags = flags if len(flags) == len(xs) else [None] * len(xs)
            for x, y, inside in zip(xs, ys, flags):
                w.writerow([tag, x, y, "" if inside is None else int(bool(inside))])

        for mf in d.get("lowt_fits", []):
            _rows(f'lowt:{mf.get("key")}', mf.get("t2_grid") or [],
                  mf.get("cp_over_t_fit") or [], mf.get("in_fit_window") or [])
        ff = d.get("full_fit") or {}
        if ff.get("ok"):
            _rows("full:debye_einstein", ff.get("t_grid") or [], ff.get("cp_fit") or [],
                  ff.get("in_fit_window") or [])
    out["model_curves"] = str(mc)
    # 4) raw points — the FULL measured group (the complete dataset behind the Cp-vs-T plot),
    #    not the low-T subset. Falls back to the low-T arrays if full_* is absent.
    pts = _sib(stem, ".points.csv")
    Tcol = d.get("full_temperature") or d.get("temperature", [])
    Ccol = d.get("full_cp") or d.get("cp", [])
    with pts.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["temperature (K)", "cp (J/(mol*K))"])
        for t, c in zip(Tcol, Ccol):
            w.writerow([t, c])
    out["points"] = str(pts)
    # 4b) entropy S(T) — own ragged block aligned to entropy_temperature. S_magnetic
    #     column is present only when a magnetic array exists; None/non-finite entries
    #     (out-of-overlap truncation) become BLANK cells, never "nan"/"None"/"inf".
    if d.get("entropy_available"):
        Tent = d.get("entropy_temperature") or []
        Stot = d.get("entropy_total") or []
        Smag = d.get("entropy_magnetic")
        has_mag = Smag is not None
        ep = _sib(stem, ".entropy.csv")

        def _cell(v):
            return f"{v:.6g}" if isinstance(v, (int, float)) and math.isfinite(v) else ""

        # Rln match-verdict columns appended AFTER the existing ones (2026-08-10 spec §7):
        # file-level scalars repeated on every row (tidy-long convention), so any row read in
        # isolation carries the verdict. Name-keyed readers safe; exact-width readers break
        # (same I11 disclosure as the TTO summary CSV).
        sug = d.get("entropy_rln_suggestion") or {}
        has_verdict = "matched" in sug
        with ep.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            hdr = ["T", "S_total", "S_magnetic"] if has_mag else ["T", "S_total"]
            if has_verdict:
                hdr += ["rln_label", "rln_matched", "rln_rel_err"]
            w.writerow(hdr)
            for i in range(len(Tent)):
                tot = Stot[i] if i < len(Stot) else None
                row = [_cell(Tent[i]), _cell(tot)]
                if has_mag:
                    row.append(_cell(Smag[i] if i < len(Smag) else None))
                if has_verdict:
                    row += [sug.get("label", ""), str(bool(sug.get("matched"))),
                            _cell(sug.get("rel_err"))]
                w.writerow(row)
        out["entropy"] = str(ep)
    # 6) field-dependence CSV (only when >= 2 field groups)
    fg = d.get("field_groups", [])
    if len(fg) >= 2:
        fdp = _sib(stem, ".field_dependence.csv")
        with fdp.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["field (Oe)", "model", "param", "value", "sigma", "identifiable",
                        "railed", "aicc", "bic", "r2", "n_lowt", "is_primary"])
            for g in fg:
                if g["status"] != "ok":
                    continue
                for f in g["fits"]:
                    if not f.get("ok"):
                        continue
                    ident = f.get("identifiability", {})
                    for pname, val in f["params"].items():
                        if pname == "theta_D" and f["key"] not in LOWT_LATTICE_KEYS:
                            continue
                        if not isinstance(val, (int, float)) or not math.isfinite(val):
                            continue
                        sig = f.get("sigma", {}).get(pname)
                        pid = ident.get(pname, {})
                        w.writerow([f"{g['field_oe']:.4g}", f["key"], pname, f"{val:.6g}",
                                    ("" if sig is None else f"{sig:.6g}"),
                                    f.get("identifiable", ""), pid.get("railed", ""),
                                    ("" if f.get("aicc") is None else f"{f['aicc']:.6g}"),
                                    f"{f.get('bic', ''):.6g}" if f.get("bic") is not None else "",
                                    f"{f.get('r2', ''):.6g}" if f.get("r2") is not None else "",
                                    g["n_lowt"], g["is_primary"]])
        out["field_dependence"] = str(fdp)
    if d.get("schottky_enabled") and any(g.get("schottky", {}).get("attempted")
                                         for g in fg):
        sp = _sib(stem, ".schottky.csv")
        with sp.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["field (Oe)", "chosen_model", "param", "value", "sigma",
                        "delta_determined", "peak_covered", "railed", "aicc", "r2",
                        "n_lowt", "is_primary"])
            for g in fg:
                sc = g.get("schottky")
                if not (g.get("status") == "ok" and sc and sc.get("attempted")):
                    continue
                ck = sc["chosen_key"]; aicc = (sc.get("aicc") or {}).get(ck)
                for pname, val in sc["params"].items():
                    if not isinstance(val, (int, float)) or not math.isfinite(val):
                        continue
                    sig = sc.get("sigma", {}).get(pname)
                    railed = sc.get("identifiability", {}).get(pname, {}).get("railed", "")  # I2
                    w.writerow([f"{g['field_oe']:.4g}", ck, pname, f"{val:.6g}",
                                ("" if sig is None else f"{sig:.6g}"),
                                sc.get("delta_determined"), sc.get("peak_covered"), railed,
                                ("" if aicc is None else f"{aicc:.6g}"),
                                ("" if sc.get("r2") is None else f"{sc['r2']:.6g}"),
                                g.get("n_lowt", ""), g.get("is_primary", "")])
            ov = d.get("schottky_overlay")
            if ov and ov.get("ok"):
                w.writerow([])
                w.writerow(["overlay_model", ov["model"], "g_factor", f"{ov['g_factor']:.6g}",
                            ("" if ov.get("Delta0") is None else f"{ov['Delta0']:.6g}"),
                            "", "", "", "", ("" if ov.get("r2") is None else f"{ov['r2']:.6g}"), "", ""])
        out["schottky"] = str(sp)
    if d.get("transitions_enabled") and any(g.get("transition", {}).get("attempted") for g in fg):
        tp = _sib(stem, ".transitions.csv")
        with tp.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["field (Oe)", "form", "universality", "Tc", "Tc_sigma", "tc_determined",
                        "delta_aicc", "param", "value", "sigma", "advisories"])
            for g in fg:
                trd = g.get("transition")
                if not (g.get("status") == "ok" and trd and trd.get("attempted")):
                    continue
                adv = "; ".join(trd.get("advisories", []))
                base = [f"{g['field_oe']:.4g}", trd.get("form"), trd.get("universality"),
                        ("" if trd.get("Tc") is None else f"{trd['Tc']:.6g}"),
                        ("" if trd.get("Tc_sigma") is None else f"{trd['Tc_sigma']:.6g}"),
                        trd.get("tc_determined"),
                        ("" if trd.get("delta_aicc") is None else f"{trd['delta_aicc']:.6g}")]
                for pname, val in (trd.get("params") or {}).items():
                    if not isinstance(val, (int, float)) or not math.isfinite(val):
                        continue
                    sig = (trd.get("sigmas") or {}).get(pname)
                    w.writerow(base + [pname, f"{val:.6g}",
                                       ("" if sig is None else f"{sig:.6g}"), adv])
        out["transitions"] = str(tp)
    # review D3b: the low-T fit-window ladder RUNGS behind gamma_spread/theta_D_spread_k,
    # one row per rung (the .hall_ladder.csv idiom: no ladder -> no sibling). A declined
    # value is null in the JSON and a blank cell here; `declined` names it.
    lad = d.get("lowt_ladder") or []
    if lad:
        lp = _sib(stem, ".hc_ladder.csv")
        with lp.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["model", "t_max (K)", "t_min (K)", "n_points",
                        "gamma (J/(mol*K^2))", "gamma_sigma (J/(mol*K^2))",
                        "beta (J/(mol*K^4))", "beta_sigma (J/(mol*K^4))",
                        "theta_D (K)", "theta_D_sigma (K)", "r2", "declined"])
            for r in lad:
                w.writerow([d.get("model")] + ["" if r.get(k) is None else r.get(k) for k in (
                    "t_max_k", "t_min_k", "n_points", "gamma", "sigma_gamma", "beta",
                    "sigma_beta", "theta_D_k", "sigma_theta_D_k", "r2")]
                    + [";".join(r.get("declined") or [])])
        out["hc_ladder"] = str(lp)
    return out


def _export_acms(result, stem) -> dict:
    """ACMS export: long-format <stem>.chi.csv (one row per (curve, T) point) and a
    pinned-header <stem>.features.csv (SC transitions + chi'' peaks). Molar and M-DC
    columns are appended only when any curve carries them. Non-finite values are written
    as empty cells (core stays csv/stdlib/numpy-only; never emit NaN/inf)."""
    d = result.data
    out = {}
    curves = d.get("curves") or []
    molar = any(c.get("chi_prime_molar") for c in curves)
    has_mdc = any(c.get("m_dc") for c in curves)

    def _cell(v):
        return "" if isinstance(v, float) and not math.isfinite(v) else v

    cp = _sib(stem, ".chi.csv")
    # 0.8.0: units in the headers (B5; pre-0.8 names via --legacy-names). chi = M'/h_ac.
    fields = ["frequency (Hz)", "amplitude (Oe)", "field (Oe)", "direction", "temperature (K)",
              "chi_prime (emu/Oe)", "chi_dprime (emu/Oe)"]
    if molar:
        fields += ["chi_prime_molar (emu/(mol*Oe))", "chi_dprime_molar (emu/(mol*Oe))"]
    if has_mdc:
        fields += ["m_dc (emu)"]
    with cp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for c in curves:
            n = len(c.get("t") or [])
            for i in range(n):
                row = {"frequency (Hz)": c["frequency_hz"], "amplitude (Oe)": c["amplitude_oe"],
                       "field (Oe)": c["field_oe"], "direction": _dir(c["direction"]),
                       "temperature (K)": _cell(c["t"][i]),
                       "chi_prime (emu/Oe)": _cell(c["chi_prime"][i]),
                       "chi_dprime (emu/Oe)": _cell(c["chi_dprime"][i])}
                if molar and c.get("chi_prime_molar"):
                    row["chi_prime_molar (emu/(mol*Oe))"] = _cell(c["chi_prime_molar"][i])
                    row["chi_dprime_molar (emu/(mol*Oe))"] = _cell(c["chi_dprime_molar"][i])
                if has_mdc and c.get("m_dc"):
                    row["m_dc (emu)"] = _cell(c["m_dc"][i])
                w.writerow(row)
    out["chi"] = str(cp)

    fp = _sib(stem, ".features.csv")
    fh = ["feature_type", "frequency (Hz)", "amplitude (Oe)", "field (Oe)", "direction",
          "tc_onset (K)", "tc_mid (K)", "drop (emu/Oe)", "chi_dprime_peak_T (K)",
          "T_f (K)", "prominence (emu/Oe)", "low_confidence", "reasons"]
    with fp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fh, extrasaction="ignore"); w.writeheader()
        for c in curves:
            base = {"frequency (Hz)": c["frequency_hz"], "amplitude (Oe)": c["amplitude_oe"],
                    "field (Oe)": c["field_oe"], "direction": _dir(c["direction"])}
            sc = c.get("sc")
            if sc:
                w.writerow({**base, "feature_type": "sc_transition",
                            "tc_onset (K)": _cell(sc["tc_onset_k"]),
                            "tc_mid (K)": _cell(sc["tc_mid_k"]),
                            "drop (emu/Oe)": _cell(sc["drop_emu_per_oe"]),
                            "chi_dprime_peak_T (K)": _cell(sc["chi_dprime_peak_t_k"]),
                            "low_confidence": sc["low_confidence"], "reasons": "; ".join(sc["reasons"])})
            pk = c.get("peak")
            if pk:
                w.writerow({**base, "feature_type": "chi_dprime_peak",
                            "T_f (K)": _cell(pk["t_f_k"]),
                            "prominence (emu/Oe)": _cell(pk["prominence"]), "low_confidence": pk["low_confidence"],
                            "reasons": "; ".join(pk["reasons"])})
    out["features"] = str(fp)
    return out


def _export_tto(result, stem) -> dict:
    """TTO export: long-format <stem>.tto.csv (one row per (curve, point), pinned 18-column
    header since the 2026-08-10 uncertainty slice, O6) and a one-row <stem>.tto_summary.csv (20 columns since the integrity slice; the
    original 9 keep their names and order). Non-finite/missing values are written as
    empty cells (never NaN/inf).

    FILENAMES use stem.with_name(stem.name + ...), NOT with_suffix: the real gate file's stem
    `sample.a1_export` contains a dot and with_suffix('.tto.csv') truncates it to
    `sample.tto.csv` (measured). Since 0.8.0 the .capabilities.csv and .meta.json sidecars are
    written by export_result like every other probe. The *_std columns are exported even though error bars are
    not rendered (D12)."""
    d = result.data
    out = {}

    def _cell(v):
        # numbers.Real, NOT float: np.float32("nan") is NOT a float subclass (only np.float64
        # is), so an `isinstance(v, float)` test lets a numpy NaN through as a literal "nan"
        # cell. Not reachable today -- the analyzer wraps every fit scalar in float(...) -- but
        # the never-emit-non-finite constraint is absolute, so the test is made on the numeric
        # TOWER instead. (bool is Real and always finite -> unchanged.)
        if v is None:
            return ""
        return "" if isinstance(v, numbers.Real) and not math.isfinite(v) else v

    def _at(arr, i):
        # Length-tolerant: a short optional array blanks rather than IndexError-ing.
        return None if not arr or i >= len(arr) else arr[i]

    # Closed O6 (2026-08-10): the three derived _std columns are APPENDED (15 -> 18) —
    # name-keyed readers unaffected, positional readers break (same precedent as the
    # summary CSV 9 -> 20).
    # 0.8.0: units in the headers (B5; pre-0.8 names via --legacy-names); seebeck is in
    # microvolt per kelvin (tto.py TTOCurve). zt / lorenz_ratio are dimensionless.
    fields = ["field (Oe)", "direction", "temperature (K)", "kappa (W/(K*m))",
              "kappa_std (W/(K*m))", "seebeck (uV/K)", "seebeck_std (uV/K)",
              "rho (Ohm*m)", "rho_std (Ohm*m)", "zt", "zt_std", "kappa_e (W/(K*m))",
              "kappa_ph (W/(K*m))", "lorenz_ratio", "power_factor (W/(K^2*m))",
              "kappa_e_std (W/(K*m))", "kappa_ph_std (W/(K*m))", "lorenz_ratio_std"]
    lp = stem.with_name(stem.name + ".tto.csv")
    with lp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for c in d.get("curves") or []:
            for i in range(len(c.get("t") or [])):
                w.writerow(dict(zip(fields, [
                    _cell(c["field_oe"]), _cell(_dir(c["direction"])), _cell(c["t"][i]),
                    _cell(c["kappa"][i]), _cell(_at(c.get("kappa_std"), i)),
                    _cell(_at(c.get("seebeck"), i)), _cell(_at(c.get("seebeck_std"), i)),
                    _cell(_at(c.get("rho"), i)), _cell(_at(c.get("rho_std"), i)),
                    _cell(_at(c.get("zt"), i)), _cell(_at(c.get("zt_std"), i)),
                    _cell(_at(c.get("kappa_e"), i)), _cell(_at(c.get("kappa_ph"), i)),
                    _cell(_at(c.get("lorenz_ratio"), i)), _cell(_at(c.get("power_factor"), i)),
                    _cell(_at(c.get("kappa_e_std"), i)), _cell(_at(c.get("kappa_ph_std"), i)),
                    _cell(_at(c.get("lorenz_ratio_std"), i))])))
    out["tto"] = str(lp)

    # I11: 9 -> 20 columns. The original nine keep their NAMES and ORDER, so name-keyed
    # readers (pandas read_csv, csv.DictReader) are unaffected; POSITIONAL readers (Origin
    # import templates, the owner's own scripts) break. No back-compat shim is provided.
    # 0.8.0: unit-in-name columns become `name (unit)` (B5; old names via --legacy-names)
    sh = ["rrr", "rrr_t_high (K)", "rrr_t_low (K)", "classification", "pf_at_thigh (W/(K^2*m))",
          "zt_peak", "zt_peak_T (K)", "zt_peak_at_edge", "n_error_rows",
          "rrr_std", "zt_peak_std",
          "kappa_ph_n", "kappa_ph_n_sigma", "kappa_ph_n_spread", "kappa_ph_n_loglog",
          "kappa_ph_n_method_delta", "kappa_ph_b", "kappa_ph_r2", "kappa_ph_window_max (K)",
          "kappa_ph_flags"]
    rrr = d.get("rrr") or {}
    summary = d.get("summary") or {}
    kf = d.get("kappa_ph_fit") or {}
    # A ';' inside kappa_ph_flags needs no escaping: DictWriter's delimiter is ',' and its
    # quotechar is '"', so it is written literally and round-trips through any RFC-4180 reader.
    flags = ";".join(kf.get("quality_flags") or []) if kf else None
    window = (kf.get("window_k") or [None, None])[1] if kf else None
    sp = stem.with_name(stem.name + ".tto_summary.csv")
    with sp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sh)
        w.writeheader()
        w.writerow({"rrr": _cell(rrr.get("rrr")),
                    "rrr_t_high (K)": _cell(rrr.get("t_high_k")),
                    "rrr_t_low (K)": _cell(rrr.get("t_low_k")),
                    "classification": _cell(rrr.get("classification")),
                    "pf_at_thigh (W/(K^2*m))": _cell(summary.get("pf_at_thigh")),
                    "zt_peak": _cell(summary.get("zt_peak")),
                    "zt_peak_T (K)": _cell(summary.get("zt_peak_t_k")),
                    # honesty flag: the max sits at an end of the measured T range
                    "zt_peak_at_edge": _cell(summary.get("zt_peak_at_edge")),
                    "n_error_rows": d.get("n_error_rows", 0),
                    "rrr_std": _cell(rrr.get("rrr_std")),
                    "zt_peak_std": _cell(summary.get("zt_peak_std")),
                    "kappa_ph_n": _cell(kf.get("n")),
                    "kappa_ph_n_sigma": _cell(kf.get("n_sigma")),
                    # blank -- NEVER 0.0 -- when the window spread was never measured (I1)
                    "kappa_ph_n_spread": _cell(kf.get("n_spread")),
                    "kappa_ph_n_loglog": _cell(kf.get("n_loglog")),
                    "kappa_ph_n_method_delta": _cell(kf.get("n_method_delta")),
                    "kappa_ph_b": _cell(kf.get("b")),
                    "kappa_ph_r2": _cell(kf.get("r2")),
                    "kappa_ph_window_max (K)": _cell(window),
                    "kappa_ph_flags": _cell(flags)})
    out["tto_summary"] = str(sp)
    return out


def _export_generic(result, stem, fmt) -> dict:
    """VSM/MPMS (and any probe without its own exporter): points / fit_params / derived,
    plus (0.8.0, D12a) every M(T) block in .t_blocks.csv and every M(H) loop in .loops.csv."""
    d = result.data
    # Probe-generic point columns: any data key whose value is a list of numbers
    # is a point column; units come from a merged lookup. Works for VSM and HC alike.
    UNIT_HINTS = {"temperature": "K", "field": "Oe", "moment_emu_per_g": "emu/g",
                  "moment_per_fu": "mu_B/f.u.", "chi_molar_cgs": "emu/(mol*Oe)",
                  "chi_molar_si": "m^3/mol", "inv_chi": "mol*Oe/emu",
                  "cp": "J/(mol*K)", "cp_over_t": "J/(mol*K^2)", "t_squared": "K^2"}
    # A point column is a NON-EMPTY list of numbers. Empty lists and lists of structured
    # values (e.g. VSM `loops`/`ramps`) are not point columns — including an empty list
    # here would desync row counts and IndexError against a longer sibling column.
    def _is_numlist(v): return isinstance(v, list) and bool(v) and isinstance(v[0], (int, float))
    point_cols = sorted(k for k, v in d.items() if _is_numlist(v))
    units = {c: UNIT_HINTS.get(c, "") for c in point_cols}
    if "inv_chi" in units and d.get("inv_chi_unit"):   # preserve the unit-system-aware VSM unit (CGS vs SI)
        units["inv_chi"] = d["inv_chi_unit"]
    n = len(d.get(point_cols[0], [])) if point_cols else 0
    rows = [{f"{c} ({units[c]})": d[c][i] for c in point_cols} for i in range(n)]
    header = [f"{c} ({units[c]})" for c in point_cols]
    # An M(H)-only VSM file has no M(T) point columns at all: its measurement is the loops.
    # Export them as the points table (one row per loop point, tagged with the loop's index
    # and setpoint) rather than writing an empty file.
    if not point_cols and d.get("loops"):
        units = {"temperature": "K", "field": "Oe", "moment_per_fu": UNIT_HINTS["moment_per_fu"]}
        header = ["loop_index", "temperature (K)", "field (Oe)", "moment_per_fu (mu_B/f.u.)"]
        rows = [{"loop_index": li, "temperature (K)": L["temperature"],
                 "field (Oe)": h, "moment_per_fu (mu_B/f.u.)": m}
                for li, L in enumerate(d["loops"])
                for h, m in zip(L["field_oe"], L["moment"])]
    # D12d (0.8.0): a table with no rows still carries its declared header -- before, a
    # gated or empty run wrote a file holding one blank line.
    # --legacy-names reproduces 0.7 exactly, including its empty header line.
    if not header and not _LEGACY.get():
        header = list(_ec.VSM_POINTS_EMPTY)
    out = {}
    if fmt == "json":
        p = _sib(stem, ".points.json"); p.write_text(json.dumps(rows, indent=2), encoding="utf-8"); out["points"] = str(p)
    else:
        p = _sib(stem, ".points.csv")
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=header)
            w.writeheader(); w.writerows(rows)
        out["points"] = str(p)
    # fit-params table. CW-ladder rows/columns are appended AFTER the existing four columns
    # (2026-08-10 spec §7): name-keyed readers (DictReader) are safe; readers assuming exactly
    # four columns per file break — same I11 disclosure as the TTO summary CSV 15->18 growth.
    # A file with NO ladder stays byte-identical to before (4-column header, 4-cell rows);
    # owner decision B9 (2026-11-15) keeps that in the 0.8.0 contract.
    # F2 (final-review): two more appended columns. `sigma_kind` says WHAT the sigma cell is
    # — a reader was taking `theta`, a column literally named `sigma`, and publishing
    # theta = <value> +- <fit scatter> K, which is the exact failure this slice exists to prevent
    # (the sigma is fit scatter; the window moves theta by about 13 sigma). `flags` carries
    # fit.quality_flags, which previously reached NO column and NO row of this file even
    # though it holds `window_sensitive`. The spread rows are renamed self-describingly and
    # tagged `window_spread` so they can never be read as another fitted parameter with an
    # unknown error bar (U3: "spread != error bar, in EVERY rendering").
    fit = d.get("fit") or {}      # None on an M(H)-only file, or when a user fit window
                                  # left too few points: header-only tables, no fit
    ladder = d.get("cw_ladder") or []
    fp = _sib(stem, ".fit_params.csv")
    fit_flags = ";".join(fit.get("quality_flags") or [])
    with fp.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        fheader = ["param", "value", "sigma", "unit"]
        tmax_mode = any("tmax_k" in e for e in ladder)
        if ladder:
            fheader += ["rung_tmin_k", "r2", "n_points", "sigma_kind", "flags"]
            if tmax_mode:                      # vsm.cw_ladder_tmax_k: appended, only then
                fheader += ["rung_tmax_k"]
        elif fit_flags:
            # no ladder but a flagged fit (e.g. C_nonpositive in a narrow window): the flags
            # must not be lost, so a `flags` column; an unflagged file keeps its 4 columns
            fheader += ["flags"]
        # F9 (final-review): pad every short row to the header width. The regenerated
        # goldens were ragged ({7: 11, 4: 5} fields) — pandas/DictReader cope, but
        # numpy.genfromtxt and fixed-width importers do not.
        def _row(cells):
            w.writerow(list(cells) + [""] * (len(fheader) - len(cells)))
        w.writerow(fheader)
        for k, v in fit.get("params", {}).items():
            _row([k, v, fit.get("sigma", {}).get(k, ""), fit.get("units", {}).get(k, ""),
                  "", "", "", "fit_scatter_stat", fit_flags] if ladder else
                 [k, v, fit.get("sigma", {}).get(k, ""), fit.get("units", {}).get(k, ""),
                  *([fit_flags] if fit_flags else [])])
        for e in ladder:
            tag = f"(T<={e['tmax_k']:g}K)" if tmax_mode else f"(T>={e['tmin_k']:g}K)"
            hi = [e.get("tmax_k")] if tmax_mode else []
            rf = "C_nonpositive" if e.get("c_nonpositive") else ""   # not in the spread
            _row([f"theta{tag}", e.get("theta_k"), e.get("sigma_theta_k"), "K",
                  e.get("tmin_k"), e.get("r2"), e.get("n_points"), "fit_scatter_stat", rf, *hi])
            _row([f"mu_eff{tag}", e.get("mu_eff"), e.get("sigma_mu_eff"), "mu_B",
                  e.get("tmin_k"), e.get("r2"), e.get("n_points"), "fit_scatter_stat", rf, *hi])
        if ladder and d.get("theta_spread_k") is not None:
            _row(["theta_window_spread_not_an_error_bar", d["theta_spread_k"], "", "K",
                  "", "", "", "window_spread", fit_flags])
        if ladder and d.get("mu_eff_spread") is not None:
            _row(["mu_eff_window_spread_not_an_error_bar", d["mu_eff_spread"], "", "mu_B",
                  "", "", "", "window_spread", fit_flags])
    out["fit_params"] = str(fp)
    # derived-quantities table (the scalar fit outputs, same content, model-tagged)
    dq = _sib(stem, ".derived.csv")
    with dq.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["quantity", "value", "sigma", "unit", "model"])
        for k, v in fit.get("params", {}).items():
            w.writerow([k, v, fit.get("sigma", {}).get(k, ""), fit.get("units", {}).get(k, ""), fit.get("model", "")])
        if fit.get("quality_flags"):         # a flagged number never travels without its flag
            w.writerow(["quality_flags", ";".join(fit["quality_flags"]), "", "", fit.get("model", "")])
        # The modified Curie-Weiss fit (chi = chi0 + C/(T - theta)) used to reach JSON only.
        # Appended rows, so fit_params.csv (pinned layout, ladder columns) is untouched. Its
        # quality flags ride on one extra row: a theta_out_of_range fit keeps its numbers,
        # and a reader of this file must not take them without the flag.
        fm = d.get("fit_modified") or {}
        for k, v in (fm.get("params") or {}).items():
            w.writerow([k, v, (fm.get("sigma") or {}).get(k, ""), (fm.get("units") or {}).get(k, ""),
                        fm.get("model", "")])
        if fm.get("quality_flags"):
            w.writerow(["quality_flags", ";".join(fm["quality_flags"]), "", "", fm.get("model", "")])
    out["derived"] = str(dq)
    # 0.8.0 (D12a): every M(T) block x monotone ramp, not only the segment the CW fit used
    # (points.csv). The JSON does not record WHICH block the fit used, so there is no
    # `fitted` column: deriving one here would be a guess presented as data.
    blocks = d.get("t_blocks") or []
    if blocks and fmt != "json":
        si = d.get("inv_chi_unit") == "mol/m^3"
        chi_u, inv_u = ("m^3/mol", "mol/m^3") if si else ("emu/(mol*Oe)", "mol*Oe/emu")
        tb = _sib(stem, ".t_blocks.csv")
        with tb.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["block_index", "direction", "held_field (Oe)", "temperature (K)",
                        "moment_per_fu (mu_B/f.u.)", f"chi ({chi_u})", f"inv_chi ({inv_u})"])
            for bi, b in enumerate(blocks):
                T = b.get("temperature") or []
                M, C, I = (b.get("moment") or []), (b.get("chi") or []), (b.get("inv_chi") or [])
                for i, t in enumerate(T):
                    w.writerow([bi, _dir(b.get("direction")), b.get("field_oe"), t,
                                M[i] if i < len(M) else "", C[i] if i < len(C) else "",
                                I[i] if i < len(I) else ""])
        out["t_blocks"] = str(tb)
    loops = d.get("loops") or []
    if loops and fmt != "json":
        lp = _sib(stem, ".loops.csv")
        with lp.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["loop_index", "temperature (K)", "field (Oe)", "moment_per_fu (mu_B/f.u.)"])
            for li, L in enumerate(loops):
                for h, m in zip(L.get("field_oe") or [], L.get("moment") or []):
                    w.writerow([li, L.get("temperature"), h, m])
        out["loops"] = str(lp)
    if d.get("probe") == "vsm" and fmt != "json":
        # Drawn Curie-Weiss curves (cw-fit-window), tidy long, same header as heat capacity's
        # model_curves.csv: each runs from 1/chi = 0 at its own theta to the top of the data;
        # in_fit_window = 1 on the rows the fit was judged on. Written whenever a fit ran
        # (header-only when no fit produced a curve).
        mc = _sib(stem, ".model_curves.csv")
        with mc.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["model", "x", "y", "in_fit_window"])
            for tag, key in (("curie_weiss", "fit_curve"),
                             ("curie_weiss_modified", "fit_modified_curve")):
                c = d.get(key) or {}
                xs, ys = c.get("t_grid") or [], c.get("inv_chi_fit") or []
                flags = c.get("in_fit_window") or []
                flags = flags if len(flags) == len(xs) else [None] * len(xs)
                for x, y, inside in zip(xs, ys, flags):
                    w.writerow([tag, x, y, "" if inside is None else int(bool(inside))])
        out["model_curves"] = str(mc)
    return out


def _meta_extras(result) -> dict:
    """Probe-specific meta.json keys (names unchanged since pre-0.8)."""
    d = result.data
    probe = d.get("probe")
    if probe in ("hall", "hall_tdep"):
        ex = {"hall_channel": d.get("hall_channel"), "thickness_m": d.get("thickness_m"),
              "longitudinal_source": d.get("longitudinal_source")}
        if probe == "hall_tdep":
            ex["sample_width_m"] = d.get("sample_width_m")
        return ex
    if probe == "resistivity":
        return {"rho_source": d.get("rho_source", "")}
    if probe == "heatcapacity":
        return {"comparison": d.get("comparison") or {},
                "full_fit_available": d.get("full_fit_available")}
    if probe in ("acms", "tto"):
        return {}
    cfg = getattr(getattr(result, "provenance", None), "config", None) or {}
    ex = {"unit_system": cfg.get("unit_system", "CGS")}
    # `units` keeps its pre-0.8 meaning (points-table JSON key -> unit); the per-column
    # contract is under `columns`.
    pts = d
    UNIT = {"temperature": "K", "field": "Oe", "moment_emu_per_g": "emu/g",
            "moment_per_fu": "mu_B/f.u.", "chi_molar_cgs": "emu/(mol*Oe)",
            "chi_molar_si": "m^3/mol", "inv_chi": d.get("inv_chi_unit") or "mol*Oe/emu",
            "cp": "J/(mol*K)", "cp_over_t": "J/(mol*K^2)", "t_squared": "K^2"}
    cols = sorted(k for k, v in pts.items()
                  if isinstance(v, list) and v and isinstance(v[0], (int, float)))
    if not cols and d.get("loops"):
        cols = ["temperature", "field", "moment_per_fu"]
    ex["units"] = {c: UNIT.get(c, "") for c in cols}
    # The CSVs carrying mu_eff name no molar mass, so an export alone cannot be checked
    # against the input that produced it. Omitted entirely when there is nothing to record:
    # an empty object would read as "we looked and there is none".
    if d.get("sample_inputs"):
        ex["sample_inputs"] = d["sample_inputs"]
    return ex


def _read_header(p):
    with open(p, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if row and row[0].startswith("#"):
                continue
            return row
    return []


def _rename_header(p, mapping):
    """Rewrite only the header row (newline="" both ways: line endings kept byte-exact)."""
    import io
    with open(p, newline="", encoding="utf-8") as f:
        first = f.readline()
        rest = f.read()
    row = next(csv.reader([first.rstrip("\r\n")]))
    buf = io.StringIO()
    csv.writer(buf).writerow([mapping.get(h, h) for h in row])
    with open(p, "w", newline="", encoding="utf-8") as f:
        f.write(buf.getvalue() + rest)


#: {config section: {key: default}} for RunConfig keys added in 0.8.0 that 0.7's meta.json
#: did not carry: --legacy-names drops each one while it is at its default (a set value is
#: real input and is kept).
_LEGACY_NEW_CONFIG_DEFAULTS = {
    "geometry": {"cross_section_mm2": None},
    "hall": {"combine_repeat_loops": False,
             # KNOWN-ISSUES 57: the hall-tdep odd-part and pair checks
             "tdep_linearity_rel_tol": 0.2, "tdep_pointwise_linearity": False,
             "tdep_require_linearity": False, "tdep_allow_mixed_pairs": False},
    "stability": {"max_gap_s": 1800.0},
    "resistivity": {"mr_symmetrization": True, "mr_drift_bmin_oe": 10000.0,
                    "mr_zero_field_tol_oe": None, "mr_rho0_baseline": "remanent_pair",
                    "mr_rho0_down": "interpolate",
                    "power_law_fit_min_k": None,
                    "power_law_fit_max_k": None, "mr_field_T": None},
}


def _finalize(result, stem, out, probe) -> dict:
    """The parts of the contract every probe shares (0.8.0): capabilities.csv, --legacy-names
    header rewrite, the '#' warning block on value-bearing tables (owner B8), meta.json."""
    from cryosweep_core import __version__
    d = result.data
    reg = probe if probe in _ec.COLUMNS else "vsm"
    cap = _sib(stem, ".capabilities.csv")
    with cap.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["name", "applicable", "reason"])
        for c in d.get("capabilities") or []:
            w.writerow([c["name"], c["applicable"], c.get("reason", "")])
    out["capabilities"] = str(cap)
    legacy = _LEGACY.get()
    csvs = {k: v for k, v in out.items() if str(v).endswith(".csv")}
    if legacy:
        for table, p in csvs.items():
            m = _ec.legacy_map(reg, table)
            if m:
                _rename_header(p, m)
    columns = {}
    for table, p in csvs.items():
        header = _read_header(p)
        if legacy:
            back = {v: k for k, v in _ec.legacy_map(reg, table).items()}
            desc = _ec.describe(reg, table, [back.get(h, h) for h in header])
            columns[table] = {h: desc[back.get(h, h)] for h in header}
        else:
            columns[table] = _ec.describe(reg, table, header)
    if probe == "vsm" and "y" in (columns.get("model_curves") or {}):
        # the curves' y is 1/chi, in the unit system the result was computed in
        columns["model_curves"]["y"]["unit"] = d.get("inv_chi_unit") or "mol*Oe/emu"
    warnings = list(getattr(result, "warnings", None) or [])
    if warnings:
        for table, p in csvs.items():
            # --legacy-names reproduces 0.7: the block only where 0.7 wrote it (Hall and
            # Hall-tdep points.csv), so a pre-0.8 csv.DictReader script keeps working.
            if legacy:
                wanted = probe in ("hall", "hall_tdep") and table == "points"
            else:
                wanted = table not in _ec.NON_VALUE_TABLES
            if wanted:
                _write_warning_block(None, p, warnings)
        wp = _sib(stem, ".warnings.txt")
        wp.write_text("\n".join(warnings) + "\n", encoding="utf-8")
        out["warnings"] = str(wp)
    prov = getattr(result, "provenance", None)   # duck-typed: tests pass minimal stand-ins
    src = getattr(prov, "file", None) or ""
    meta = {"export_contract": _ec.EXPORT_CONTRACT, "cryosweep_version": __version__,
            "probe": probe, "status": getattr(result, "status", None),
            "confidence": getattr(result, "confidence", None),
            "warnings": warnings,
            # basename only: the path as given can carry a home directory or a sample's name
            # in a folder; sha256 identifies the input
            "source_name": pathlib.PureWindowsPath(src).name if src else None,
            "sha256": getattr(prov, "sha256", None),
            # the instrument software version from the .dat header (pre-0.8: `app_version`)
            "instrument_app_version": getattr(prov, "app_version", None),
            "config": getattr(prov, "config", None) or {},
            "files": {k: pathlib.Path(v).name for k, v in out.items()},
            "columns": columns}
    meta.update(_meta_extras(result))
    if legacy:
        # 0.7 had no `vsm` config section: an unset one (every window None) is left out so
        # --legacy-names keeps reproducing 0.7's meta.json; a set one is real input, kept.
        # Likewise the hall keys added after 0.8.0's ahe ones, while at their defaults.
        cfgm = meta.get("config")
        if (isinstance(cfgm, dict) and isinstance(cfgm.get("vsm"), dict)
                and all(v is None for v in cfgm["vsm"].values())):
            cfgm = {k: v for k, v in cfgm.items() if k != "vsm"}
        if isinstance(cfgm, dict) and isinstance(cfgm.get("hall"), dict):
            h = cfgm["hall"]
            if h.get("fit_bmax_T") is None and h.get("fit_through_origin") is False:
                cfgm = {**cfgm, "hall": {k: v for k, v in h.items()
                                         if k not in ("fit_bmax_T", "fit_through_origin")}}
        # 0.8.0 config keys 0.7 did not have: each one left out while at its default.
        if isinstance(cfgm, dict):
            for sec, defaults in _LEGACY_NEW_CONFIG_DEFAULTS.items():
                if isinstance(cfgm.get(sec), dict):
                    cfgm = {**cfgm, sec: {k: v for k, v in cfgm[sec].items()
                                          if not (k in defaults and v == defaults[k])}}
        if cfgm is not None:
            meta["config"] = cfgm
        meta["legacy_names"] = True
        meta["app_version"] = getattr(prov, "app_version", None)
    mp = _sib(stem, ".meta.json")
    meta["files"]["meta"] = mp.name
    # no sort_keys: `columns` keeps each table's header order
    mp.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    out["meta"] = str(mp)
    return out


def export_result(result, stem, fmt="csv", legacy_names=False) -> dict:
    """Write every table of `result` next to `stem` (export contract 1, see
    docs/export-contract.md). `legacy_names=True` (CLI --legacy-names) writes the pre-0.8
    column names and direction encoding; it exists for the 0.8.x releases only."""
    stem = pathlib.Path(stem)
    # --out may name a not-yet-existing directory (`--out results/run1`): the user
    # named that path explicitly, so create it (same convention as export_plots).
    stem.parent.mkdir(parents=True, exist_ok=True)
    token = _LEGACY.set(bool(legacy_names))
    try:
        probe = result.data.get("probe")
        writer = {"acms": _export_acms, "tto": _export_tto,
                  "resistivity": _export_resistivity, "hall": _export_hall,
                  "hall_tdep": _export_hall_tdep,
                  "heatcapacity": _export_heatcapacity}.get(probe)
        out = writer(result, stem) if writer else _export_generic(result, stem, fmt)
        return _finalize(result, stem, out, probe)
    finally:
        _LEGACY.reset(token)
