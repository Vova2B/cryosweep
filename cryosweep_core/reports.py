from __future__ import annotations

import numpy as np

def _diagnostics_block(result):
    """Return (json_list, markdown_lines) for result.diagnostics (empty -> ([], []))."""
    diags = getattr(result, "diagnostics", []) or []
    if not diags:
        return [], []
    jl = [d.model_dump() for d in diags]
    lines = ["## Data quality", "", "| severity | scope | message |", "|---|---|---|"]
    for d in diags:
        lines.append(f"| {d.severity} | {d.scope} | {d.message} |")
    lines.append("")
    return jl, lines


def build_report(result) -> dict:
    """Markdown + JSON report. Every probe gets a body, and every report ends with the
    warnings and gates verbatim (2026-11-14 review D7: acms/tto/hall_tdep reports were four
    header lines, and no report printed warnings[] -- the explanation of a low_confidence
    exit -- or a Hall gate's remedy). Numbers quote sigma (statistical) and the window
    spread side by side, labelled; a declined value is printed as its reason, never as a
    number."""
    d = result.data or {}
    fn = {"resistivity": _resistivity_report, "hall": _hall_report,
          "heatcapacity": _heatcapacity_report, "acms": _acms_report, "tto": _tto_report,
          "hall_tdep": _hall_tdep_report}.get(d.get("probe"), _generic_report)
    rep = fn(result)
    lines = rep["markdown"].split("\n")
    if result.warnings:
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in result.warnings]
    if result.gate:
        lines += ["", "## Gated outputs", ""]
        for g in result.gate:
            ex = (g.remedy or {}).get("example") or (g.remedy or {}).get("flag")
            lines.append(f"- `{g.need}`: {g.reason}" + (f" — rerun with `{ex}`" if ex else ""))
    rep["json"].setdefault("warnings", result.warnings)
    rep["json"].setdefault("gate", [g.model_dump() for g in result.gate])
    rep["markdown"] = "\n".join(lines)
    return rep


def _header(result, title="# CryoSweep Analysis Report"):
    d = result.data or {}
    return [title, "", f"- **Probe:** {d.get('probe')}", f"- **Status:** {result.status}",
            f"- **Confidence:** {result.confidence:.3f}"]


def _caps_lines(caps):
    if not caps:
        return []
    out = ["", "## Capabilities", "", "| analysis | applicable | reason |", "|---|---|---|"]
    out += [f"| {c['name']} | {c['applicable']} | {c.get('reason', '')} |" for c in caps]
    return out


def _fit_table(fit, title):
    model = fit.get("model", "")
    lines = ["", f"## {title} (`{model}`)", "",
             "| param | value | ± σ_stat | unit |", "|---|---|---|---|"]
    for k, v in (fit.get("params") or {}).items():
        s = (fit.get("sigma") or {}).get(k); u = (fit.get("units") or {}).get(k, "")
        # The decline rule on this surface too: a value its own sigma swamps is not printed.
        if v is None:
            val = "declined"
        elif s is not None and abs(s) >= abs(v):
            val, s = "unresolved (σ_stat ≥ |value|)", None
        else:
            val = _fmt(v)
        lines.append(f"| {k} | {val} | {_fmt(s, '%.2g') if s is not None else ''} | {u} |")
    r2 = fit.get("r2")
    lines += ["", f"R² = {_fmt(r2, '%.5f')}, n = {fit.get('n_points')}"
              + (f", fit window {fit['fit_range'][0]:.4g}–{fit['fit_range'][1]:.4g}"
                 if len(fit.get("fit_range") or []) == 2 else "")]
    if fit.get("quality_flags"):
        lines.append(f"Flags: {', '.join(fit['quality_flags'])}")
    return lines


def _generic_report(result) -> dict:
    d = result.data or {}
    fit = d.get("fit") or {}
    j = {"probe": d.get("probe"), "status": result.status, "confidence": result.confidence,
         "fit": fit, "warnings": result.warnings, "gate": [g.model_dump() for g in result.gate]}
    lines = _header(result)
    if fit:
        model = fit.get("model", "")
        lines += _fit_table(fit, "Fit — " + (model.replace("_", " ").title() if model else ""))
        # A spread is not an error bar: the window-ladder spread sits next to sigma, labelled.
        spreads = [(k, d[k]) for k in ("theta_spread_k", "mu_eff_spread", "C_spread")
                   if d.get(k) is not None]
        for k, v in spreads:
            lines.append(f"- {k.replace('_spread', '').replace('_k', '')}: window spread "
                         f"{_fmt(v, '%.3g')} (max−min across the fit-window ladder; "
                         "not an error bar, quoted next to σ_stat)")
        if d.get("cw_ladder") and any("tmax_k" in r for r in d["cw_ladder"]):
            # vsm.cw_ladder_tmax_k: rungs walk the upper edge (T_min fixed)
            lines += ["", "| T_min (K) | T_max (K) | θ (K) | ± σ_stat | μ_eff | n |",
                      "|---|---|---|---|---|---|"]
            for r in d["cw_ladder"]:
                lines.append(f"| {_fmt(r.get('tmin_k'), '%.3g')} | {_fmt(r.get('tmax_k'), '%.3g')} | "
                             f"{_fmt(r.get('theta_k'))} | {_fmt(r.get('sigma_theta_k'), '%.2g')} | "
                             f"{_fmt(r.get('mu_eff'))} | {r.get('n_points')} |")
        elif d.get("cw_ladder"):
            lines += ["", "| T_min (K) | θ (K) | ± σ_stat | μ_eff | n |", "|---|---|---|---|---|"]
            for r in d["cw_ladder"]:
                lines.append(f"| {_fmt(r.get('tmin_k'), '%.3g')} | {_fmt(r.get('theta_k'))} | "
                             f"{_fmt(r.get('sigma_theta_k'), '%.2g')} | "
                             f"{_fmt(r.get('mu_eff'))} | {r.get('n_points')} |")
    fm = d.get("fit_modified")
    if fm:
        lines += _fit_table(fm, "Modified Curie-Weiss fit")
    lines += _caps_lines(d.get("capabilities"))
    dj, dlines = _diagnostics_block(result)
    j["diagnostics"] = dj
    if dlines:
        lines += [""] + dlines
    return {"json": j, "markdown": "\n".join(lines)}


def _acms_report(result) -> dict:
    d = result.data or {}
    lines = _header(result)
    sc = d.get("sc_transition")
    if sc:
        lines += ["", "## Superconducting transition (χ′)", "",
                  f"- T_c (mid) = {_fmt(sc.get('tc_mid_k'), '%.2f')} K, "
                  f"onset {_fmt(sc.get('tc_onset_k'), '%.2f')} K"
                  + (f"; χ″ peak at {_fmt(sc.get('chi_dprime_peak_t_k'), '%.2f')} K"
                     if sc.get("chi_dprime_peak_t_k") is not None else "")
                  + (" (low confidence: " + "; ".join(sc.get("reasons") or []) + ")"
                     if sc.get("low_confidence") else "")]
    peaks = d.get("chi_dprime_peaks") or []
    if peaks:
        lines += ["", "## χ″ peaks", "", "| T_f (K) | low confidence | reasons |", "|---|---|---|"]
        lines += [f"| {_fmt(p.get('t_f_k'), '%.3f')} | {p.get('low_confidence')} | "
                  f"{'; '.join(p.get('reasons') or [])} |" for p in peaks]
    curves = d.get("curves") or []
    if curves:
        lines += ["", "## Curves", "", "| f (Hz) | h_ac (Oe) | H_dc (Oe) | dir | n | χ″ peak (K) |",
                  "|---|---|---|---|---|---|"]
        for c in curves:
            pk = (c.get("peak") or {}).get("t_f_k") if isinstance(c.get("peak"), dict) else None
            lines.append(f"| {_fmt(c.get('frequency_hz'), '%.4g')} | "
                         f"{_fmt(c.get('amplitude_oe'), '%.3g')} | {_fmt(c.get('field_oe'), '%.4g')} | "
                         f"{c.get('direction')} | {c.get('n_points')} | {_fmt(pk, '%.3f')} |")
    lines += _caps_lines(d.get("capabilities"))
    j = {"probe": "acms", "status": result.status, "confidence": result.confidence,
         "sc_transition": sc, "chi_dprime_peaks": peaks}
    return {"json": j, "markdown": "\n".join(lines)}


def _tto_report(result) -> dict:
    d = result.data or {}
    lines = _header(result)
    rr = d.get("rrr") or {}
    if rr.get("rrr") is not None:
        s = rr.get("rrr_std")
        lines += ["", "## Resistivity ratio", "",
                  f"- RRR = ρ({_fmt(rr.get('t_high_k'), '%.4g')} K)/ρ({_fmt(rr.get('t_low_k'), '%.4g')} K)"
                  f" = {_fmt(rr['rrr'], '%.4g')}"
                  + (f" ± {s:.2g} (σ_inst — instrument noise; excludes ramp/endpoint choice)"
                     if s is not None else "")
                  + f"; {rr.get('classification')}"]
    kf = d.get("kappa_ph_fit") or {}
    if kf:
        flags = kf.get("quality_flags") or []
        lines += ["", "## Phonon thermal conductivity κ_ph = b·Tⁿ", ""]
        if kf.get("n") is None:
            lines.append(f"- declined ({', '.join(flags) or 'no fit'})")
        else:
            win = kf.get("window_k") or []
            lines.append(
                f"- n = {_fmt(kf['n'], '%.3g')} ± {_fmt(kf.get('n_sigma'), '%.2g')} (σ_stat)"
                + (f"; window spread {_fmt(kf.get('n_spread'), '%.2g')} (max−min across the "
                   "fit-window ladder, not an error bar)" if kf.get("n_spread") is not None else "")
                + (f"; window {win[0]:.3g}–{win[1]:.3g} K" if len(win) == 2 else "")
                + f"; r² {_fmt(kf.get('r2'), '%.5f')}"
                + (f"; flags: {', '.join(flags)}" if flags else ""))
    sm = d.get("summary") or {}
    if sm:
        lines += ["", "## Figures of merit", ""]
        if sm.get("zt_peak") is not None:
            lines.append(f"- ZT max = {_fmt(sm['zt_peak'], '%.3g')}"
                         + (f" ± {sm['zt_peak_std']:.2g} (σ_inst)"
                            if sm.get("zt_peak_std") is not None else "")
                         + f" at {_fmt(sm.get('zt_peak_t_k'), '%.4g')} K"
                         + (" — at the edge of the measured range, not an observed peak"
                            if sm.get("zt_peak_at_edge") else ""))
        if sm.get("pf_at_thigh") is not None:
            lines.append(f"- power factor at T_high = {_fmt(sm['pf_at_thigh'], '%.3g')} W/(K²·m)")
    curves = d.get("curves") or []
    if curves:
        lines += ["", "## Curves", "", "| H (Oe) | dir | n | T range (K) |", "|---|---|---|---|"]
        for c in curves:
            t = c.get("t") or []
            lines.append(f"| {_fmt(c.get('field_oe'), '%.4g')} | {c.get('direction')} | "
                         f"{c.get('n_points')} | "
                         + (f"{min(t):.4g}–{max(t):.4g}" if t else "-") + " |")
    lines += _caps_lines(d.get("capabilities"))
    j = {"probe": "tto", "status": result.status, "confidence": result.confidence,
         "rrr": rr, "kappa_ph_fit": {k: v for k, v in kf.items() if k != "ladder"},
         "summary": sm}
    return {"json": j, "markdown": "\n".join(lines)}


def _rh_cell(p) -> str:
    """R_H ± its sigma, the sigma's kind named (fit residual vs instrument noise)."""
    rh = p.get("R_H")
    if rh is None:
        return "-"
    s = p.get("r_h_sigma")
    if s is not None:
        return f"{rh:.4g} ± {s:.2g} (σ_stat)"
    si = p.get("r_h_sigma_instrument")
    if si is not None:
        return f"{rh:.4g} ± {si:.2g} (σ_inst)"
    return f"{rh:.4g} (σ unavailable)"


def _hall_points_table(pts) -> list:
    out = ["", "## Hall vs temperature", "",
           "| T (K) | R_H (m^3/C) | spread | method | carrier | n (1/m^3) | mu (m^2/Vs) | r^2 | flags |",
           "|---|---|---|---|---|---|---|---|---|"]
    for p in pts:
        out.append("| {T} | {rh} | {sp} | {m} | {ct} | {n} | {mu} | {r2} | {fl} |".format(
            T=_fmt(p.get("temperature"), "%.1f"), rh=_rh_cell(p),
            sp=_fmt(p.get("r_h_spread"), "%.2g"),
            m=p.get("r_h_method") or ("antisym" if p.get("antisymmetrized") else "-"),
            ct=p.get("carrier_type") or "-", n=_fmt(p.get("carrier_n")),
            mu=_fmt(p.get("mobility")), r2=_fmt(p.get("r2"), "%.4f"),
            fl=", ".join(p.get("derived_flags") or []) or ""))
    return out


def _hall_tdep_report(result) -> dict:
    d = result.data or {}
    pts = d.get("points") or []
    lines = _header(result) + [f"- **Hall channel:** {d.get('hall_channel')}",
                               f"- **Longitudinal source:** {d.get('longitudinal_source')}"]
    if d.get("flags"):
        lines.append(f"- **Flags:** {', '.join(d['flags'])}")
    if pts:
        lines += _hall_points_table(pts)
        lines.append("")
        lines.append("Withheld values (n, μ blank) carry the reason in `flags`; the numbers "
                     "behind each refusal are in the JSON under `points[].withheld`.")
    lines += _caps_lines(d.get("capabilities"))
    j = {"probe": "hall_tdep", "status": result.status, "confidence": result.confidence,
         "hall_channel": d.get("hall_channel"), "points": pts,
         "capabilities": d.get("capabilities")}
    return {"json": j, "markdown": "\n".join(lines)}


def _fmt(x, fmt="%.4g"):
    return (fmt % x) if isinstance(x, (int, float)) and np.isfinite(x) else "-"


def _rrr_cell(b) -> str:
    """RRR with its sigma_inst and basis; a partial-ramp ratio under its own name."""
    rrr = b.get("rrr")
    if rrr is not None:
        s = _fmt(rrr, "%.3f")
        if b.get("rrr_std") is not None:
            s += " ± %.2g (σ_inst)" % b["rrr_std"]
        if b.get("rrr_basis") == "normal_state_above_tc":
            s += f" (ρ_N at {b.get('rrr_t_low'):.3g} K, above T_c)"
        return s
    if b.get("rho_ratio") is not None:
        return (f"declined ({b.get('rrr_declined')}); ρ({b['rho_ratio_t_high']:.4g} K)/"
                f"ρ({b['rho_ratio_t_low']:.4g} K) = {b['rho_ratio']:.3f}")
    return "-"


def _power_law_cell(b) -> str:
    """n ± σ_stat [spread] — or the decline reason, never a declined number."""
    pl = b.get("power_law") or {}
    if not pl:
        return "-"
    flags = list(pl.get("quality_flags") or [])
    n = (pl.get("params") or {}).get("n")
    if n is None:
        why = [f for f in flags if f in ("n_at_bound", "n_unresolved")] or flags
        return "declined (" + ", ".join(why) + ")" if why else "-"
    s = "%.3f" % n
    sn = (pl.get("sigma") or {}).get("n")
    if sn is not None:
        s += " ± %.2g (σ_stat)" % sn
    if b.get("power_law_n_spread") is not None:
        s += "; window spread %.2g" % b["power_law_n_spread"]
    fr = pl.get("fit_range") or []
    if len(fr) == 2:
        s += "; fitted %.3g–%.3g K" % (fr[0], fr[1])
    if flags:
        s += " [" + ", ".join(flags) + "]"
    return s


def _resistivity_report(result) -> dict:
    d = result.data
    bridges = d.get("bridges", [])
    caps = d.get("capabilities", [])
    j = {"probe": "resistivity", "status": result.status, "confidence": result.confidence,
         "rho_source": d.get("rho_source"), "bridges": bridges, "capabilities": caps,
         "warnings": result.warnings}
    lines = ["# CryoSweep Analysis Report", "",
             "- **Probe:** resistivity", f"- **Status:** {result.status}",
             f"- **Confidence:** {result.confidence:.3f}",
             f"- **rho source:** {d.get('rho_source')}"]
    routing = next((c for c in caps if c.get("name") == "hall_channel_excluded"), None)
    if routing is not None:
        lines.append(f"- **Hall-channel routing:** {routing['reason']}")
    lines.append("")
    if bridges:
        lines += ["## Bridges", "",
                  "| bridge | class | RRR | residual rho0 (Ohm*cm) | power-law n | rho(T) curves | rho(H) curves |",
                  "|---|---|---|---|---|---|---|"]
        for b in bridges:
            lines.append("| {ch} | {cl} | {rrr} | {res0} | {n} | {nt} | {nh} |".format(
                ch=b["channel"], cl=b.get("classification"),
                rrr=_rrr_cell(b),
                res0=_fmt(b.get("residual_rho"), "%.3g"),
                n=_power_law_cell(b),
                nt=len(b.get("rho_t_curves", [])), nh=len(b.get("rho_h_curves", []))))
        lines.append("")
    mr_rows = []
    for b in bridges:
        for c in b.get("rho_h_curves", []):
            mr = c.get("mr_percent_at_max_field")
            if mr is not None:
                s = c.get("symmetrization") or {}
                mr_rows.append((b["channel"], c.get("held_temp_k"), c.get("direction"),
                                c.get("max_abs_field_oe"), mr, c.get("low_confidence"),
                                c.get("mr_odd_contaminated"), s.get("mr_percent_at_max_field"),
                                s.get("rho_zero_field_source") or "-"))
    if mr_rows:
        lines += ["## Magnetoresistance", "",
                  "| bridge | T (K) | dir | max abs H (Oe) | MR% | low-conf | odd-contaminated "
                  "| MR% even (branch-paired) | rho(0) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for ch, Tk, dirn, hmax, mr, low, odd, mre, src in mr_rows:
            lines.append("| {ch} | {T} | {d} | {h} | {mr:.3f} | {low} | {odd} | {mre} | {src} |".format(
                ch=ch, T=("%.1f" % Tk) if Tk is not None else "-", d=dirn,
                h=("%.0f" % hmax) if hmax is not None else "-", mr=mr, low=low,
                odd="-" if odd is None else odd,
                mre="-" if mre is None else "%.3f" % mre, src=src))
        lines.append("")
        bc = d.get("mr_common_field_T")
        if bc is not None:
            how = ("set by resistivity.mr_field_T" if d.get("mr_common_field_source") == "config"
                   else "the smallest |B|max among the loops")
            lines += [f"MR at a common field |B| = {bc:.4g} T ({how}); a loop that stops short "
                      "is declined (mr_field_short), never extrapolated:", "",
                      "| bridge | T (K) | MR% at B_c | field used (T) | basis |",
                      "|---|---|---|---|---|"]
            for b in bridges:
                for c in b.get("rho_h_curves", []):
                    if c.get("mr_common_field_basis") is None:
                        continue
                    v = c.get("mr_percent_at_common_field")
                    lines.append("| {ch} | {T} | {v} | {f} | {bs} |".format(
                        ch=b["channel"], T=_fmt(c.get("held_temp_k"), "%.1f"),
                        v=("declined (" + ", ".join(c.get("mr_flags") or []) + ")"
                           if v is None else "%.3f" % v),
                        f=_fmt(c.get("mr_common_field_T"), "%.4g"),
                        bs=c.get("mr_common_field_basis")))
            lines.append("")
    tc_rows = [(b["channel"], c) for b in bridges for c in b.get("rho_t_curves", [])
               if c.get("tc_mid_k") is not None]
    if tc_rows:
        lines += ["## Resistive superconducting transition", "",
                  "| bridge | H (Oe) | T_c mid (K) | onset (K) | zero (K) | low-conf |",
                  "|---|---|---|---|---|---|"]
        for ch, c in tc_rows:
            lines.append(f"| {ch} | {_fmt(c.get('held_field_oe'), '%.4g')} | "
                         f"{_fmt(c['tc_mid_k'], '%.2f')} | {_fmt(c.get('tc_onset_k'), '%.2f')} | "
                         f"{_fmt(c.get('tc_zero_k'), '%.2f')} | {c.get('tc_low_confidence')} |")
        lines.append("")
    ar_rows = [b for b in bridges if b.get("arrhenius")]
    if ar_rows:
        lines += ["## Activated transport (Arrhenius)", "",
                  "| bridge | E_a (meV) | window spread (meV) | window (K) | r² | flags |",
                  "|---|---|---|---|---|---|"]
        for b in ar_rows:
            ar = b["arrhenius"]; flags = ar.get("quality_flags") or []
            ea = (ar.get("params") or {}).get("e_a_mev")
            declined = {"insufficient_rho_span", "ea_unresolved"} & set(flags)
            ea_s = ("declined" if declined or ea is None else
                    f"{ea:.5g} ± {_fmt((ar.get('sigma') or {}).get('e_a_mev'), '%.2g')} (σ_stat)")
            fr = ar.get("fit_range") or []
            lines.append(f"| {b['channel']} | {ea_s} | "
                         f"{'' if declined else _fmt(b.get('arrhenius_ea_spread_mev'), '%.3g')} | "
                         + (f"{fr[0]:.4g}–{fr[1]:.4g}" if len(fr) == 2 else "-")
                         + f" | {_fmt(ar.get('r2'), '%.4f')} | {', '.join(flags)} |")
        lines.append("E_g = 2·E_a only under the intrinsic-conduction assumption; transport "
                     "alone cannot tell the regimes apart.")
        lines.append("")
    if caps:
        lines += ["## Capabilities", "", "| analysis | applicable | reason |", "|---|---|---|"]
        for c in caps:
            lines.append(f"| {c['name']} | {c['applicable']} | {c['reason']} |")
    dj, dlines = _diagnostics_block(result)
    j["diagnostics"] = dj
    if dlines:
        lines += dlines
    return {"json": j, "markdown": "\n".join(lines)}


#: Which analysis flags explain a missing AHE value, per column (prefix match).
_AHE_FLAG_PREFIX = {"fit": ("rho_ahe_", "r_ahe_", "fit_"), "step": ("step_",),
                    "scan": ("step_scan",), "r0": ("r0_",),
                    "cf": ("coercive_field", "down_"), "rem": ("remanence",)}


def _ahe_cell(v, s, factor, flags, col, fmt="%.4g"):
    """value ± sigma (σ_stat), or why it is missing: a declined value is printed as its
    reason (the flags that withheld it), never as a number."""
    if v is None:
        why = [f for f in flags if f.startswith(_AHE_FLAG_PREFIX[col])]
        return f"declined ({', '.join(why)})" if why else "n/a"
    out = fmt % (v * factor)
    return out + (f" ± {s * factor:.2g}" if s is not None else "")


def _ahe_section(result, pts) -> tuple[list, list]:
    """Markdown table + JSON rows for the branch-resolved AHE (HallCfg.ahe_branch)."""
    from cryosweep_core.plotting.catalog import ahe_scale
    rows = [p for p in pts if p.get("ahe")]
    if not rows:
        return [], []
    name, base, f, unit = ahe_scale(result)
    rho = base == "rho"
    k = (("rho_ahe_ohm_m", "rho_ahe_sigma_ohm_m", "rho_ahe_spread_ohm_m",
          "rho_ahe_step_ohm_m", "rho_ahe_step_sigma_ohm_m",
          "rho_ahe_step_scan_ohm_m", "rho_ahe_step_scan_sigma_ohm_m") if rho else
         ("R_ahe_ohm", "R_ahe_sigma_ohm", "R_ahe_spread_ohm", "R_ahe_step_ohm",
          "R_ahe_step_sigma_ohm", "R_ahe_step_scan_ohm", "R_ahe_step_scan_sigma_ohm"))
    r0k = ("R0", "R0_sigma", "R0_spread", "m^3/C") if rho else \
          ("R0_slope_ohm_per_T", "R0_slope_sigma_ohm_per_T", "R0_slope_spread_ohm_per_T", "Ω/T")
    lines = ["", "## Anomalous Hall (branch-resolved)", "",
             f"Two estimators of {name} ({unit}), never merged: the high-field fit "
             "R0·B + R_AHE·sign(B) on the saturated window, and the step of ρ_down across −H_c. "
             "± is σ_stat. spread = max−min of the fit over the fit-window ladder: it is "
             "not an error bar and is never folded into σ. The scan is a diagnostic, not a "
             "bound. H_c and the coercive field are magnitudes in tesla.", "",
             f"| T (K) | {name} fit | fit spread | {name} step | step scan | "
             f"R0 ({r0k[3]}) | R0 spread | H_c used (source) | H_c detected | "
             "coercive field | remanence (Ω) | flags |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    jrows = []
    for p in rows:
        a = p["ahe"]; d = a.get("down") or {}
        flags = list(dict.fromkeys([*(a.get("flags") or []), *(d.get("flags") or [])]))
        cf = d.get("coercive_field_T")
        hc = (f"{a['hc_T']:.3g} ({a.get('hc_source')})" if a.get("hc_T") is not None
              else "n/a")
        lines.append("| " + " | ".join([
            _fmt(p.get("temperature"), "%.1f"),
            _ahe_cell(a.get(k[0]), a.get(k[1]), f, flags, "fit"),
            _fmt(a.get(k[2]) * f if a.get(k[2]) is not None else None, "%.2g"),
            _ahe_cell(a.get(k[3]), a.get(k[4]), f, flags, "step"),
            _ahe_cell(a.get(k[5]), a.get(k[6]), f, flags, "scan"),
            _ahe_cell(a.get(r0k[0]), a.get(r0k[1]), 1.0, flags, "r0"),
            _fmt(a.get(r0k[2]), "%.2g"),
            hc, _fmt(a.get("hc_detected_T"), "%.3g"),
            _ahe_cell(-cf if cf is not None else None, d.get("coercive_field_sigma_T"),
                      1.0, flags, "cf", "%.3g"),
            _ahe_cell(d.get("remanence_ohm"), d.get("remanence_sigma_ohm"), 1.0, flags,
                      "rem"),
            ", ".join(flags)]) + " |")
        jrows.append({"temperature": p.get("temperature"),
                      **{kk: v for kk, v in a.items() if kk != "down"},
                      "down": {kk: v for kk, v in d.items()
                               if kk not in ("field_T", "R_xy_asym_ohm", "virgin_derived")}})
    return lines, jrows


def _hall_report(result) -> dict:
    d = result.data
    pts = d.get("points", []); caps = d.get("capabilities", [])
    j = {"probe": "hall", "status": result.status, "confidence": result.confidence,
         "hall_channel": d.get("hall_channel"), "longitudinal_source": d.get("longitudinal_source"),
         "points": pts, "capabilities": caps}
    lines = ["# CryoSweep Analysis Report", "",
             "- **Probe:** hall", f"- **Status:** {result.status}",
             f"- **Confidence:** {result.confidence:.3f}",
             f"- **Hall channel:** {d.get('hall_channel')}",
             f"- **Longitudinal source:** {d.get('longitudinal_source')}", ""]
    if pts:
        lines += _hall_points_table(pts)[1:]          # spread = window-ladder max-min
        lines.append("")
        alines, ajson = _ahe_section(result, pts)
        if ajson:
            lines += alines[1:] + [""]
            j["ahe"] = ajson
    if caps:
        lines += ["## Capabilities", "", "| analysis | applicable | reason |", "|---|---|---|"]
        for c in caps:
            lines.append(f"| {c['name']} | {c['applicable']} | {c['reason']} |")
    dj, dlines = _diagnostics_block(result)
    j["diagnostics"] = dj
    if dlines:
        lines += dlines
    return {"json": j, "markdown": "\n".join(lines)}


def _heatcapacity_report(result) -> dict:
    d = result.data
    lines = ["# CryoSweep Heat Capacity Report", "",
             f"- **Status:** {result.status}", f"- **Confidence:** {result.confidence:.3f}", "",
             "## Low-T fits", "", "| model | R² | γ (J/mol·K²) | θ_D (K) |", "|---|---|---|---|"]
    chosen = d.get("model")

    def _pv(mf, k, fmt):
        v = (mf.get("params") or {}).get(k)
        if v is None and k in ((mf.get("withheld") or {}).get("params") or {}):
            return "declined (σ ≥ |value| or at a bound)"
        if not (isinstance(v, (int, float)) and np.isfinite(v)):
            return "n/a"
        s = (mf.get("sigma") or {}).get(k)
        return (fmt % v) + (f" ± {s:.2g}" if isinstance(s, (int, float)) else "")

    for mf in d.get("lowt_fits", []):
        mark = " (chosen)" if mf.get("key") == chosen else ""
        r2 = mf.get("r2")
        lines.append(f"| {mf.get('label', mf.get('key'))}{mark} | {_fmt(r2, '%.4f')} | "
                     f"{_pv(mf, 'gamma', '%.4g')} | {_pv(mf, 'theta_D', '%.1f')} |")
    lines.append("± is σ_stat from the fit covariance.")
    # Fit-window ladder of the chosen model (review D3b). A spread is not an error bar: it
    # is quoted beside σ_stat, labelled, never merged into it.
    lad = d.get("lowt_ladder") or []
    if lad:
        fsig = (d.get("fit") or {}).get("sigma") or {}
        lflags = [fl for fl in (d.get("fit") or {}).get("quality_flags") or []
                  if fl.endswith("window_sensitive") or fl.startswith("lowt_ladder")]
        lines += ["", f"### Low-T fit-window ladder ({chosen})", ""]
        for k, sk, unit in (("gamma_spread", "gamma", "J/mol·K²"),
                            ("theta_D_spread_k", "theta_D", "K")):
            v = d.get(k)
            if v is None:
                continue
            s = fsig.get(sk)
            # the verdict quotes the sigma the flag tested (sigma_max over resolved rungs);
            # the fit's own sigma_stat stays beside it, labelled
            from cryosweep_core.fitting.heat_capacity import (lowt_ladder_verdict,
                                                              lowt_verdict_phrase)
            vd = lowt_ladder_verdict(lad, "gamma" if sk == "gamma" else "theta_D_k",
                                     "sigma_gamma" if sk == "gamma" else "sigma_theta_D_k")
            head = (f"window {lowt_verdict_phrase(vd, unit, '%.3g')}" if vd
                    else f"window spread {_fmt(v, '%.3g')} {unit}")
            lines.append(f"- {sk}: {head} — max−min across the low-T fit-window ladder, not an "
                         "error bar"
                         + (f"; the fit's σ_stat = {_fmt(s, '%.2g')} {unit}" if s is not None
                            else ""))
        if lflags:
            lines.append(f"- flags: {', '.join(lflags)}")
        lines += ["", "| T_max (K) | n | γ | ± σ_stat | θ_D (K) | ± σ_stat |",
                  "|---|---|---|---|---|---|"]
        for r in lad:
            lines.append(f"| {_fmt(r.get('t_max_k'), '%.3g')} | {r.get('n_points')} | "
                         f"{_fmt(r.get('gamma'), '%.4g')} | {_fmt(r.get('sigma_gamma'), '%.2g')} | "
                         f"{_fmt(r.get('theta_D_k'), '%.4g')} | "
                         f"{_fmt(r.get('sigma_theta_D_k'), '%.2g')} |")
    ff = d.get("full_fit") or {}
    lines += ["", "## Full-range Debye-Einstein fit", ""]
    if ff.get("ok"):
        lines += ["| param | value | ± σ | fixed |", "|---|---|---|---|"]
        flag_of = {fl.split("_unresolved")[0].split("_at_bound")[0].split("_no_weight")[0]: fl
                   for fl in ff.get("quality_flags") or []}
        for k, v in (ff.get("params") or {}).items():
            fx = "yes" if (ff.get("fixed") or {}).get(k) else ""
            s = (ff.get("sigma") or {}).get(k)
            val = (_fmt(v) if v is not None
                   else f"declined ({flag_of.get(k, 'withheld')})")
            lines.append(f"| {k} | {val} | {_fmt(s, '%.2g') if s is not None else ''} | {fx} |")
        lines += ["", f"R² = {ff.get('r2'):.5f}, n = {ff.get('n_points')}"]
    else:
        lines.append(f"_not available: {d.get('full_fit_reason') or (ff.get('reason') if ff else '')}_")
    comp = d.get("comparison") or {}
    lines += ["", "## Comparison (low-T vs full-range)", "", "| param | low-T | full-range |", "|---|---|---|"]
    for k in ("gamma", "theta_D", "r2"):
        row = comp.get(k, {})
        def fmt(x): return f"{x:.4g}" if isinstance(x, (int, float)) and np.isfinite(x) else str(x)
        lines.append(f"| {k} | {fmt(row.get('lowt'))} | {fmt(row.get('full'))} |")
    fg = d.get("field_groups", [])
    if len(fg) >= 2:
        lines += ["", "## Field dependence", "",
                  "| field (Oe) | sel. model | γ | θ_D (K) | flags |", "|---|---|---|---|---|"]
        for g in fg:
            if g["status"] != "ok":
                lines.append(f"| {g['field_oe']:.4g} | _insufficient_ | | | |"); continue
            sel = g.get("chosen_aicc_key")
            f = next((x for x in g["fits"] if x["key"] == sel), None) or {}
            gp = (f.get("params") or {})
            gam_s = _pv(f, "gamma", "%.4g")
            td_s = _pv(f, "theta_D", "%.1f")
            flags = "; ".join(g.get("warnings", []))
            lines.append(f"| {g['field_oe']:.4g} | {sel} | {gam_s} | {td_s} | {flags} |")
    if d.get("schottky_enabled") and any(g.get("schottky", {}).get("attempted")
                                         for g in d.get("field_groups", [])):
        lines += ["", "## Schottky (opt-in)", "",
                  "| field (Oe) | model | Δ (K) | ±σ | f | determined? | flags |",
                  "|---|---|---|---|---|---|---|"]
        for g in d.get("field_groups", []):
            sc = g.get("schottky")
            if not (g.get("status") == "ok" and sc and sc.get("attempted")):
                continue
            p = sc["params"]; sig = sc.get("sigma", {})
            D = p.get("Delta"); sD = sig.get("Delta")
            D_s = f"{D:.3g}" if isinstance(D, (int, float)) else "n/a"
            sD_s = f"{sD:.2g}" if isinstance(sD, (int, float)) else ""
            f_s = f"{p.get('f'):.3g}" if isinstance(p.get("f"), (int, float)) else "n/a"
            flags = "; ".join(sc.get("warnings", [])) + (f" {sc['reason']}" if sc.get("reason") else "")
            lines.append(f"| {g['field_oe']:.4g} | {sc['chosen_key']} | {D_s} | {sD_s} | {f_s} | "
                         f"{sc.get('delta_determined')} | {flags.strip()} |")
        ov = d.get("schottky_overlay")
        if ov and ov.get("ok"):
            lines += ["", f"**Δ(H) overlay ({ov['model']}):** g = {ov['g_factor']:.3g}"
                      + (f", Δ₀ = {ov['Delta0']:.3g} K" if ov['model'] == 'zfs' else "")
                      + f", r² = {ov['r2']:.3g}"]
    if d.get("transitions_enabled") and any(g.get("transition", {}).get("attempted")
                                            for g in d.get("field_groups", [])):
        lines += ["", "## Transitions (opt-in)", "",
                  "| field (Oe) | form/class | T_c (K) | ±σ | ΔAICc | determined? | notes |",
                  "|---|---|---|---|---|---|---|"]
        for g in d.get("field_groups", []):
            trd = g.get("transition")
            if not (g.get("status") == "ok" and trd and trd.get("attempted")):
                continue
            Tc = trd.get("Tc"); sTc = trd.get("Tc_sigma"); dA = trd.get("delta_aicc")
            Tc_s = f"{Tc:.3g}" if isinstance(Tc, (int, float)) else "n/a"
            sTc_s = f"{sTc:.2g}" if isinstance(sTc, (int, float)) else ""
            dA_s = f"{dA:.2f}" if isinstance(dA, (int, float)) else ""
            label = "Cp-peak" if trd.get("form") == "lambda" else "entropy-mid"
            cls = f"{trd.get('form')}/{trd.get('universality')}"
            notes = "; ".join(trd.get("advisories", []))
            cmp = trd.get("compare")
            if cmp:
                notes = (notes + f"; compare: {cmp.get('verdict')}").strip("; ")
            lines.append(f"| {g['field_oe']:.4g} | {cls} ({label}) | {Tc_s} | {sTc_s} | {dA_s} | "
                         f"{trd.get('tc_determined')} | {notes} |")
    j = {"probe": "heatcapacity", "status": result.status, "confidence": result.confidence,
         "comparison": comp, "warnings": result.warnings}
    dj, dlines = _diagnostics_block(result)
    j["diagnostics"] = dj
    if dlines:
        lines += dlines
    return {"json": j, "markdown": "\n".join(lines)}
