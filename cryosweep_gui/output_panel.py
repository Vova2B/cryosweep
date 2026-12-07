from __future__ import annotations
import functools
import weakref
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QScrollArea,
                             QTableWidget, QTableWidgetItem, QLabel, QFrame,
                             QPushButton, QButtonGroup, QGridLayout, QSizePolicy,
                             QHeaderView, QAbstractItemView, QMenu, QSplitter)
from PySide6.QtGui import QGuiApplication, QKeySequence
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from cryosweep_core.plotting.render import render_kind, NothingToPlot
from cryosweep_core.plotting.spec import PlotSpec, GlobalStyle
from cryosweep_core.plotting.catalog import build_default_layout, overlay_series, BUILTIN_PLOTKINDS
from cryosweep_core.registry import build_default_registry
from cryosweep_core.remedy import strip_cli_hints
from cryosweep_gui.plot_controls import AxisStrip

_SCREEN_DPI = 100
_KIND_MAP = {k.key: k for k in BUILTIN_PLOTKINDS}
_SCALARS = (int, float, str, bool)

# Friendly names for capability keys shown in the hint strip.
_CAP_LABELS = {
    "hall_coefficient": "R_H", "carrier_concentration": "carrier n",
    "mobility": "mobility", "antisymmetrization": "antisymmetrization",
    "dual_method": "dual-method",
    "superconducting_transition": "Superconducting Tc",
    "ac_susceptibility": "AC χ", "superconducting_screening": "SC screening",
    "chi_dprime_peak": "χ″ peak T_f", "molar_normalization": "molar χ",
    "dc_magnetization": "M-DC",
    "thermal_conductivity": "κ(T)", "seebeck": "Seebeck",
    "wiedemann_franz": "Wiedemann-Franz", "power_factor": "power factor",
    "figure_of_merit": "ZT", "rrr": "RRR", "kappa_ph_power_fit": "κ_ph power law",
    # resistivity.py:372 spells the same capability "RRR"; map both so neither probe shows a
    # raw key. (The differing spellings are spec-mandated per probe and are NOT unified here.)
    "RRR": "RRR",
    # final polish D4/D6: every capability the core can report reads as a label in the strip
    # and the table, never as its key ("mh_loops:", "anomalous_hall:")
    "curie_weiss_fit": "Curie-Weiss fit", "modified_curie_weiss_fit": "modified Curie-Weiss fit",
    "mh_loops": "M(H) loops", "mt_blocks": "M(T) blocks",
    "curve_separation": "curve separation", "magnetoresistance": "magnetoresistance",
    "power_law_fit": "power-law fit", "linear_fit": "linear fit",
    "mr_field_symmetrization": "MR odd/even separation",
    "activated_transport": "activated transport",
    "lowt_fit": "low-T fit", "debye_theta_D": "Debye θ_D", "full_fit": "full-range fit",
    "entropy": "entropy", "multi_field": "multi-field analysis",
    "callaway_fit": "Callaway fit", "boundary_scattering_fit": "boundary-scattering fit",
    "diffusive_seebeck": "diffusive Seebeck", "kappa_field_sweep": "κ field sweep",
    "anomalous_hall": "anomalous Hall", "current_density": "current density",
    "odd_part_linearity": "odd-part linearity",
    "two_point_extended": "two-point estimate (extended)",
    "hall_channel_excluded": "Hall channel excluded",
}
# Advisory capabilities that are not about a missing plot -> don't nag in the strip.
# The four TTO entries are permanently inapplicable ("deferred") on a probe that has NO user
# inputs (D4), so the strip's "Set the required inputs in the panel at left." remedy would be
# both permanent and false.
_CAP_ADVISORY = {"rich_field_recommended",
                 "callaway_fit", "boundary_scattering_fit", "diffusive_seebeck",
                 "kappa_field_sweep"}
# Probes whose input panel contributes NOTHING the user can set (TTO reads its geometry from
# the file header, D4). The strip's remedy clause is false there for EVERY capability, not just
# the deferred ones above — "requires finite ρ > 0" is a property of the FILE, and pointing at
# an input panel that holds one explanatory sentence sends the user looking for a knob that does
# not exist. On these probes the diagnosis alone is the whole message.
_NO_INPUT_PROBES = {"tto"}
#: Empty-state direction (GUI review U4a): what to press, and what happens next.
_LOAD_HINT = ("Load a .dat file to begin: press Load .dat at the top left. "
              "The window detects the measurement and opens the matching tab.")


def _empty_message(result, labels=None) -> str:
    """Text for the empty plot area.

    A gated result carries no series at all, so every plot kind is unbacked and the area is
    empty for a reason the user did not cause. "(no plots selected)" blames them for the
    analyzer's decision and sends them to a Plots checklist that is empty by construction --
    the one place that cannot explain itself. Name the unmet inputs instead, using the GUI
    label the core ships in each gate's `remedy.field`, and point at the panel that holds
    them; the CLI flag belongs in the banner, not here, because a GUI user has no shell.

    *labels* is the casefolded set of input labels the ACTIVE tab's panel really has (None =
    unknown). A gate can name an input that lives on another tab's panel; sending the user to
    "the panel at left" for a box that is not there is false (GUI review D11). Nothing loaded
    and error results get their own text instead of "(no plots selected)" (review D10)."""
    if result is None:
        return _LOAD_HINT
    if getattr(result, "status", None) == "error":
        return "Analysis failed — see the error message at the bottom of the window."
    if getattr(result, "status", None) != "gated":
        return "(no plots selected)"
    gates = getattr(result, "gate", None) or []
    if not gates:
        return "(no plots selected)"
    names = [(getattr(g, "remedy", None) or {}).get("field") or g.need.replace("_", " ")
             for g in gates]
    listed = names[0] if len(names) == 1 else " and ".join((", ".join(names[:-1]), names[-1]))
    it = "it" if len(names) == 1 else "them"
    if ((getattr(result, "data", None) or {}).get("invalid_inputs")
            and (labels is None or all(n.casefold() in labels for n in names))):
        # A typed value that is not a valid sample value (Q15) also gates, but the header
        # did not "lack" it: say what is wrong with the value the user entered.
        return (f"No plots: {listed} must be greater than zero. Correct {it} in the panel "
                f"at left, then press Analyze.")
    if labels is None or all(n.casefold() in labels for n in names):
        return (f"No plots: this file's header does not carry {listed}. "
                f"Enter {it} in the panel at left, then press Analyze.")

    def _join(ns):
        return ns[0] if len(ns) == 1 else " and ".join((", ".join(ns[:-1]), ns[-1]))
    here = [n for n in names if n.casefold() in labels]
    away = [n for n in names if n.casefold() not in labels]
    if not here:
        return (f"No plots: this file's header does not carry {listed}, and this tab has "
                f"no input for {it}. Fix the file or use the tab that has {it}.")
    return (f"No plots: this file's header does not carry {listed}. Enter {_join(here)} in "
            f"the panel at left, then press Analyze; this tab has no input for {_join(away)}.")


def _capability_hint(data: dict | None, labels=None) -> str:
    """Build a one-line 'why is this empty' hint from a result's inapplicable capabilities,
    e.g. 'Not computed — R_H: thickness required for R_H · mobility: no longitudinal channel.'
    Returns '' when every capability is applicable (or none are reported)."""
    caps = (data or {}).get("capabilities") or []
    unmet = [c for c in caps if isinstance(c, dict) and not c.get("applicable", True)
             and c.get("reason") and c.get("name") not in _CAP_ADVISORY]
    if not unmet:
        return ""
    parts = [f"{_CAP_LABELS.get(c['name'], c['name'])}: {strip_cli_hints(c['reason'])}"
             for c in unmet]
    no_inputs = (data or {}).get("probe") in _NO_INPUT_PROBES or (labels is not None and not labels)
    # GUI review D12: suggest an input ONLY where the core says one can make the capability
    # applicable (its structured `remedy`), and name that box. A reason no input can fix
    # ("no +/-B pairs", "requires finite rho > 0") used to get "Set the required inputs"
    # appended, sending the user hunting for a knob that does not exist.
    names = []
    for c in unmet:
        lab = (c.get("remedy") or {}).get("label") or (c.get("remedy") or {}).get("field")
        if lab and lab not in names and (labels is None or lab.casefold() in labels):
            names.append(lab)
    remedy = ""
    if names and not no_inputs:
        boxes = " and ".join(f"“{n}”" for n in names)
        remedy = f"   Enter {boxes} in the panel at left."
    return "Not computed — " + " · ".join(parts) + "." + remedy

def _kappa_ph_row(kf: dict) -> str:
    """The κ_ph fit row's value (I9).

    Deliberate wording: the ladder number is WINDOW SENSITIVITY, not an error bar. Writing
    "2.03 (spread 1.31-2.03)" reads as "n = 2.03, uncertain by 0.71", which is a DIFFERENT
    over-claim — the <=10 K fit's uncertainty is 0.006; 0.71 is how far n moves when you change
    what you are asking, and 0.019 is how far it moves when you change HOW you fit it.

    Three further rules, from the Task-8 review:
      * NO "±" on n. "±" is the universal glyph for "uncertainty on the preceding number", and a
        parenthetical "(stat)" two tokens later does not undo it — the eye binds "2.03 ± 0.0062"
        as a unit. The statistical scatter is therefore written "σ_stat 0.0062 (fit scatter only,
        not the uncertainty on n)" and moved LAST, behind the sensitivities that dominate it.
      * `window_sensitive` is COMPUTED by the analyzer and exported to the CSV, so it must also
        be a word on screen — silently dropping it made the GUI the least honest surface.
      * When the flag is set, the headline is rounded to one decimal ("n ≈ 2.0"): displayed
        precision must not exceed what the window ladder shows is actually determined.

    C1 (final review): EVERY quality flag is now spelled out in a trailing "flags:" clause,
    verbatim and in the analyzer's order — the same string the CSV's `kappa_ph_flags` column
    carries, so the two surfaces are literally comparable. `window_sensitive` is NOT excluded
    even though the joiner already shouts it: special-casing which flags reach the screen is
    exactly how `n_at_bound` and `kappa_e_dominant` came to be computed, exported and never
    shown. (The two flags that make n meaningless — `n_at_bound`, `degenerate_window` — now
    decline the fit in the analyzer, so this row is never even built for them; the clause
    still carries them because a future flag must not need a GUI edit to become visible.)
    """
    flags = list(kf.get("quality_flags") or [])
    sensitive = "window_sensitive" in flags
    win = kf.get("window_k") or [None, None]
    cut = f" (≤{win[1]:g} K fit)" if win[1] is not None else ""
    head = (f"n ≈ {kf['n']:.1f}{cut}" if sensitive else f"n = {kf['n']:.3g}{cut}")

    parts: list[str] = []
    cf = [e for e in (kf.get("ladder") or []) if e.get("method") == "curve_fit"]
    if kf.get("n_spread") is None or len(cf) < 2:
        parts.append("n(window spread) = not measured")
    else:
        # m7: FIRST -> LAST rung, as spec §5 asks. Note this is not the same quantity as the
        # CSV's `kappa_ph_n_spread`, which is max - min over the whole ladder: on a
        # NON-MONOTONE ladder the two surfaces disagree and this one understates. Both the gate
        # file and tto_real_subset are monotone (2.03 -> 1.80 -> 1.59 -> 1.31), so they agree
        # today; the identity is not guaranteed.
        parts.append(f"n({cf[0]['cutoff_k']:g}→{cf[-1]['cutoff_k']:g} K) = "
                     f"{cf[0]['n']:.3g}→{cf[-1]['n']:.3g}")
    if kf.get("n_loglog") is not None:
        parts.append(f"log-log {kf['n_loglog']:.3g}")
    if flags:
        # BEFORE the sigma clause, not after: "σ_stat ... (fit scatter only, not the
        # uncertainty on n)" stays the LAST thing on the row by the Task-8 rule above.
        parts.append("flags: " + ", ".join(flags))
    parts.append(f"σ_stat {kf['n_sigma']:.2g}"
                 " (fit scatter only, not the uncertainty on n)")
    joiner = " — WINDOW-SENSITIVE: " if sensitive else "; "
    return head + joiner + "; ".join(parts)


#: Kinds whose fit lines follow the fit-line toggles, not the curve checklist: their
#: role="fit" series (kept in the catalog for series consumers) are not listed there, where
#: unticking them would do nothing.
_CHECKLIST_HIDES_FIT = frozenset({"inverse_chi"})


def _cw_window_text(curve) -> str:
    """'full-window fit', or the user's Curie-Weiss window as the curve dict records it."""
    lo, hi = ((curve or {}).get("window_k") or [None, None])[:2]
    if lo is None and hi is None:
        return "full-window fit"
    if hi is None:
        return f"fit window T ≥ {lo:g} K"
    if lo is None:
        return f"fit window T ≤ {hi:g} K"
    return f"fit window {lo:g}–{hi:g} K"


def _cw_modified_row(data: dict) -> str:
    """The modified Curie-Weiss fit (chi = chi0 + C/(T - theta)): its parameters and fitted
    range, every quality flag verbatim, or why there is no fit. Before this row the fit
    reached the JSON only."""
    fm = data.get("fit_modified")
    if not isinstance(fm, dict):
        return ("not fitted — the fit failed or its window left too few points; "
                "see the warnings")
    p = fm.get("params") or {}
    u = fm.get("units") or {}
    if p.get("theta") is None or p.get("C") is None:
        # a pinned/unresolved theta or C is not a measurement: no numbers, the reason
        declined = [f for f in fm.get("quality_flags") or []
                    if f.endswith(("_unresolved", "_at_bound"))]
        bits = [f"declined — {', '.join(declined) or 'parameters not resolved'}"]
    else:
        bits = [f"θ = {p['theta']:.3g} K, C = {p['C']:.3g} {u.get('C', '')}".rstrip(),
                ("χ₀ unresolved" if p.get("chi0") is None else
                 f"χ₀ = {p['chi0']:.3g} {u.get('chi0', '')}".rstrip())]
    fr = fm.get("fit_range") or []
    if len(fr) == 2:
        bits.append(f"fitted {fr[0]:.3g}–{fr[1]:.3g} K")
    if fm.get("r2") is not None:
        bits.append(f"r² {float(fm['r2']):.3g}")
    flags = list(fm.get("quality_flags") or [])
    if flags:
        bits.append("flags: " + ", ".join(flags))
    curve = data.get("fit_modified_curve") or {}
    if curve and curve.get("zero_crossing") is False:
        bits.append("curve drawn over its fit window only")
    return "; ".join(bits)


def _cw_theta_row(data: dict) -> str:
    """The window-sensitive Curie-Weiss row (2026-08-10 spec §7, U3 idiom).

    Same copy law as _kappa_ph_row: NO ± glyph anywhere (the spread is window sensitivity,
    not an error bar), the ladder drift is the signal, and σ_stat comes LAST, qualified.

    F3 (final-review fix, 2026-08-10): the HEADLINE is the SHIPPED fit's theta — the same
    number the plot annotation, `fit_params.csv` and `result.json` carry. Spec §7's draft copy
    headlined the T>=25 K rung instead (-42 on the MPMS file), which silently re-windowed the
    published value; §1.3 (authoritative, encoding owner decision O1 "flag + penalize
    confidence, do NOT re-window") says "the headline stays -50.3 ... every published number
    is unchanged". The rungs are now clearly-subordinate context, exactly as the TTO
    kappa_ph row treats its ladder."""
    fit = data.get("fit") or {}
    ladder = data.get("cw_ladder") or []
    full_theta = float((fit.get("params") or {}).get("theta"))
    sig = (fit.get("sigma") or {}).get("theta")
    first, last = ladder[0], ladder[-1]
    head = f"θ = {full_theta:.1f} K ({_cw_window_text(data.get('fit_curve'))} — REPORTED)"
    if "tmax_k" in first:
        # vsm.cw_ladder_tmax_k: rungs walk the upper edge; the narrowest is the first
        parts = [f"θ(full→T≤{first['tmax_k']:g} K) = {full_theta:.1f}→{first['theta_k']:.1f}",
                 f"T≤{last['tmax_k']:g} K rung gives {last['theta_k']:.1f}"]
    else:
        parts = [f"θ(full→{last['tmin_k']:g} K) = {full_theta:.1f}→{last['theta_k']:.1f}",
                 f"T≥{first['tmin_k']:g} K rung gives {first['theta_k']:.1f}"]
    if data.get("theta_spread_k") is not None:
        parts.append(f"spread {data['theta_spread_k']:.3g} K")
    if sig is not None:
        parts.append(f"σ_stat {sig:.2g} K"
                     " (fit scatter only, not the uncertainty on θ)")
    return head + " — WINDOW-SENSITIVE: " + "; ".join(parts)


from cryosweep_core.fitting.transport import POWER_LAW_DECLINE_FLAGS, ARRHENIUS_DECLINE_FLAGS


def _rho_powerlaw_row(pl: dict, ladder: list | None, n_spread) -> str:
    """The resistivity power-law row — the TTO corrected row idiom verbatim (_kappa_ph_row's
    rules: headline to 1 dp when window-sensitive, no ±, flags: clause, σ_stat last)."""
    flags = list(pl.get("quality_flags") or [])
    declined = [f for f in flags if f in POWER_LAW_DECLINE_FLAGS]
    if declined:
        # Declined: report WHY and the numbers behind the refusal, never the exponent itself.
        nsig = (pl.get("sigma") or {}).get("n")
        # 2026-11-14: declined params are null in JSON; the numbers live under withheld.
        n_val = ((pl.get("withheld") or {}).get("params") or {}).get("n")
        nsig = ((pl.get("withheld") or {}).get("sigma") or {}).get("n", nsig)
        why = ", ".join(declined)
        bits = [f"declined — {why}"]
        if n_val is not None and nsig is not None:
            bits.append(f"n would be {float(n_val):.3g} with σ_stat {float(nsig):.3g}")
        if pl.get("r2") is not None:
            bits.append(f"r² {float(pl['r2']):.3g}")
        fr_d = pl.get("fit_range") or [None, None]
        if fr_d[0] is not None and fr_d[1] is not None:
            bits.append(f"window {float(fr_d[0]):.3g}–{float(fr_d[1]):.3g} K")
        return "; ".join(bits)
    sensitive = "window_sensitive" in flags
    fr = pl.get("fit_range") or [None, None]
    # .3g: fit_range is data-derived (e.g. 29.9144 K) — a display cutoff, not a claim
    cut = f" (≤{fr[1]:.3g} K fit)" if fr[1] is not None else ""
    n = float((pl.get("params") or {}).get("n"))
    head = (f"n ≈ {n:.1f}{cut}" if sensitive else f"n = {n:.3g}{cut}")
    parts: list[str] = []
    lad = list(ladder or [])
    if n_spread is None or len(lad) < 2:
        parts.append("n(window spread) = not measured")
    else:
        parts.append(f"n({lad[0]['cutoff_k']:g}→{lad[-1]['cutoff_k']:g} K) = "
                     f"{lad[0]['n']:.3g}→{lad[-1]['n']:.3g}")
    if flags:
        parts.append("flags: " + ", ".join(flags))
    nsig = (pl.get("sigma") or {}).get("n")
    if nsig is not None:
        parts.append(f"σ_stat {nsig:.3g}"
                     " (fit scatter only, not the uncertainty on n)")
    joiner = " — WINDOW-SENSITIVE: " if sensitive else "; "
    return head + joiner + "; ".join(parts)


def _arrhenius_row(ar: dict, spread) -> str:
    """Activated-transport row — same idiom as _rho_powerlaw_row. E_a is reported AS
    MEASURED; the gap line says ONLY IF intrinsic (the factor-of-two trap), and a declined
    fit reports why with the numbers behind the refusal, never a headline E_a."""
    flags = list(ar.get("quality_flags") or [])
    declined = [f for f in flags if f in ARRHENIUS_DECLINE_FLAGS]
    ea = (ar.get("params") or {}).get("e_a_mev")
    sig = (ar.get("sigma") or {}).get("e_a_mev")
    if declined:
        bits = [f"declined — {', '.join(declined)}"]
        if ea is not None and sig is not None:
            bits.append(f"E_a would be {float(ea):.3g} meV with σ_stat {float(sig):.3g}")
        if ar.get("r2") is not None:
            bits.append(f"r² {float(ar['r2']):.3g}")
        return "; ".join(bits)
    sensitive = "window_sensitive" in flags
    head = f"E_a ≈ {float(ea):.0f} meV" if sensitive else f"E_a = {float(ea):.3g} meV"
    parts = [f"E_g = 2·E_a = {2 * float(ea):.3g} meV ONLY IF intrinsic"]
    if spread is not None:
        parts.append(f"E_a(window spread) = {float(spread):.3g} meV")
    if flags:
        parts.append("flags: " + ", ".join(flags))
    if sig is not None:
        parts.append(f"σ_stat {float(sig):.3g} (fit scatter only)")
    joiner = " — WINDOW-SENSITIVE: " if sensitive else "; "
    return head + joiner + "; ".join(parts)


def _fmt_scalar(v) -> str:
    """Display form of a generic scalar: floats to 6 significant digits (the cell tooltip
    and Copy keep what is shown; the CSV/JSON exports keep full precision)."""
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


# Human labels for raw result keys (GUI review U2a). A unit appears ONLY where the key itself
# encodes it (`_k`, `_mg`) or the core states it (export.py writes both spreads with their
# unit; header.py documents molar mass in g/mol). Keys not listed keep their raw name.
_ROW_LABELS = {
    "theta_spread_k": "θ window spread (K)",
    "mu_eff_spread": "μ_eff window spread (μ_B)",
    "inv_chi_unit": "1/χ unit",
    # Heat capacity (O7b2). Units only where the core states them: field_setpoint is the
    # median of the field column, which io/columns.py reads in Oe; the two spreads carry the
    # HCData-declared units (J/(mol*K^2), K) that export.py also writes.
    "field_setpoint": "field setpoint (Oe)",
    "model": "low-T model",
    "full_fit_available": "full-range fit available",
    "full_fit_reason": "full-range fit: reason",
    "schottky_enabled": "Schottky fit enabled",
    "transitions_enabled": "transition fit enabled",
    "n_atoms_available": "N atoms from header",
    "entropy_available": "entropy available",
    "entropy_reason": "entropy: reason",
    "entropy_extrapolated": "entropy extrapolated",
    "n_atoms": "N atoms",
    "entropy_lattice_source": "entropy lattice source",
    "gamma_spread": "γ window spread (J/(mol·K²))",
    "theta_D_spread_k": "θ_D window spread (K)",
    # final polish D4/D6. Units only where the core states them (the `_m` suffix is metres).
    "rho_source": "ρ source",
    "excluded_hall_channel": "excluded Hall channel",
    "excluded_hall_source": "excluded Hall source",
    "mr_common_field_T": "MR common field (T)",
    "mr_common_field_source": "MR common field source",
    "rho_xx_source": "ρ_xx source", "rho_xx_geometry": "ρ_xx geometry",
    "max_gap_s": "time-gap guard (s)",
    "hall_channel": "Hall channel",
    "thickness_m": "thickness (m)",
    "sample_width_m": "sample width (m)",
    "geometry_sign": "geometry sign",
    "temp_interval": "temperature interval",
    "longitudinal_source": "longitudinal source",
    "skipped_rows": "skipped leading rows",
    "schottky_overlay": "Schottky overlay",
    "n_error_rows": "error rows",
}
_INPUT_LABELS = {
    "molar_mass": "molar mass (g/mol)",
    "mass_mg": "sample mass (mg)",
    "n_atoms": "N atoms",
}
_PARAM_SYMBOLS = {
    "theta": "θ", "mu_eff": "μ_eff", "chi0": "χ₀", "theta_D": "θ_D", "gamma": "γ",
    "beta": "β", "delta": "δ", "theta_E1": "θ_E1", "theta_E2": "θ_E2",
}


def _pretty_unit(u: str) -> str:
    """Core unit strings ('emu*K/(mol*Oe)', 'J/(mol*K^2)', 'mu_B') in display form."""
    for a, b in (("mu_B", "μ_B"), ("*", "·"), ("^2", "²"), ("^3", "³"), ("^4", "⁴")):
        u = u.replace(a, b)
    return u


def _r2_text(r2) -> str:
    """R² as its misfit, 1 − R², like the plot panel: a near-perfect fit is 0.99999995, which
    at any rounding that reads well prints as 1 -- and an exact 1 would claim a perfect fit."""
    import math
    try:
        r2 = float(r2)
    except (TypeError, ValueError):
        return "fit failed"
    if not math.isfinite(r2):          # a failed fit (r2 = -inf) is not a misfit of inf
        return "fit failed (R² not finite)"
    return f"1 − R² = {1.0 - r2:.3g}"


def flatten_rows(data: dict) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for k, v in data.items():
        if v is None and k in ("fit_curve", "fit_modified_curve"):
            continue                       # explained by the Curie-Weiss rows below
        if v is None or isinstance(v, _SCALARS):
            rows.append((_ROW_LABELS.get(k, k), _fmt_scalar(v)))
    fit = data.get("fit")
    if isinstance(fit, dict):
        sigmas = fit.get("sigmas") or fit.get("sigma") or {}
        sigmas = sigmas if isinstance(sigmas, dict) else {}
        units = fit.get("units") if isinstance(fit.get("units"), dict) else {}
        for pk, pv in (fit.get("params") or {}).items():
            val = _fmt_scalar(pv)
            sg = sigmas.get(pk)
            if pv is not None and isinstance(sg, (int, float)) and sg > 0:
                # statistical σ only, and labelled so -- a window spread is never merged in
                val += f" ± {sg:.3g} (σ, statistical)"
            label = f"fit {_PARAM_SYMBOLS.get(pk, pk)}"
            if units.get(pk):                      # the fit's own unit map, never a guess
                label += f" ({_pretty_unit(str(units[pk]))})"
            rows.append((label, val))
        if fit.get("r2") is not None:
            rows.append(("fit R²", _r2_text(fit["r2"])))
    # mu_eff and chi_mol scale with these, so the number behind the result belongs next to
    # it -- and a value someone typed must not read like one the instrument wrote.
    for f, rec in (data.get("sample_inputs") or {}).items():
        if not isinstance(rec, dict):
            continue
        origin = ("from the file header" if rec.get("source") == "header"
                  else "supplied by you — NOT from the file")
        rows.append((_INPUT_LABELS.get(f, f"input:{f}"), f"{rec.get('value')} ({origin})"))
    if data.get("probe") == "vsm":
        # U3: the window-sensitive CW row (spec §7). Only when the analyzer flagged the fit —
        # a clean fit keeps today's generic fit.* rows and NOTHING else (pinned by test).
        if "window_sensitive" in ((fit or {}).get("quality_flags") or []) and data.get("cw_ladder"):
            rows.append(("Curie-Weiss θ", _cw_theta_row(data)))
        elif "fit_curve" in data and not isinstance(fit, dict):
            # only a user window loses the fit without failing the result (the analyzer
            # errors otherwise); the warning names the window and its config keys
            rows.append(("Curie-Weiss θ", "not fitted — the Curie-Weiss fit window left too "
                         "few points; see the warnings"))
        if isinstance(fit, dict) and fit.get("quality_flags"):
            # every flag, verbatim -- the window-sensitive headline shows only that one
            rows.append(("Curie-Weiss flags", ", ".join(fit["quality_flags"])))
        win = ((data.get("fit_curve") or {}).get("window_k") or [None, None])
        if isinstance(fit, dict) and any(v is not None for v in win):
            fr = fit.get("fit_range") or []
            rng = f"; fitted {fr[0]:.3g}–{fr[1]:.3g} K" if len(fr) == 2 else ""
            npts = f" ({fit['n_points']} points)" if fit.get("n_points") is not None else ""
            rows.append(("Curie-Weiss window",
                         f"{_cw_window_text(data.get('fit_curve'))}{rng}{npts}"))
        # Rows below exist only on results that carry the stored curves (2026-10-01): an
        # older saved result keeps exactly its previous rows.
        if "fit_modified_curve" in data:
            rows.append(("Modified Curie-Weiss", _cw_modified_row(data)))
    if data.get("probe") == "hall":
        for p in data.get("points") or []:
            if not isinstance(p, dict):
                continue
            t, rh = p.get("temperature"), p.get("R_H")
            if t is None or rh is None:
                continue
            sig = p.get("r_h_sigma")
            if sig is not None:
                # residual sigma = fit scatter; labeled so it can never be read as the
                # instrument sigma (O4 — the two must stay unmistakably distinct).
                val = f"{rh:.4g} ± {sig:.2g} m³/C (σ residual — fit scatter)"
            elif p.get("sigma_zero_dof"):
                val = f"{rh:.4g} m³/C (no σ — 2-point method)"
            elif p.get("sigma_degenerate"):
                # a zero-residual fit's sigma is float noise, not an uncertainty estimate
                val = f"{rh:.4g} m³/C (no σ — residual σ degenerate: exact fit, no scatter to estimate from)"
            else:
                val = f"{rh:.4g} m³/C"
            # Carried from Task 4's review: this row showed only the residual sigma, though
            # the hall_tdep row below already shows both families. Appended, not merged in,
            # so the residual clause above stays untouched and the instrument one keeps the
            # exact wording used everywhere else in this file.
            inst = p.get("r_h_sigma_instrument")
            if inst is not None:
                val += f"; ± {inst:.2g} m³/C σ_inst (instrument noise, not fit quality)"
            # 2026-09-14: a published carrier type is never a bare string -- it carries
            # Phi(|R_H|/σ), and n carries its EXACT ±1σ interval (a reciprocal's interval
            # is asymmetric; the linearized σ above understates the upper side).
            sc = p.get("carrier_sign_confidence")
            if p.get("carrier_type") is not None and sc is not None:
                val += f"; {p['carrier_type']}, sign confidence {sc:.2f}"
                lo, hi = p.get("carrier_n_ci_low"), p.get("carrier_n_ci_high")
                if lo is not None and hi is not None:
                    val += f"; n in [{lo:.3g}, {hi:.3g}] m⁻³ (exact ±1σ, not symmetric)"
            # A temperature measured in several loop instances gives several points: the
            # row names the instance (and when it started) so two rows never share a label.
            key = f"R_H@{t:.1f}K"
            if (p.get("n_loops_at_temperature") or 1) > 1 and "repeat_loops_combined" not in (
                    p.get("derived_flags") or []):
                key += f" #{int(p.get('loop_index') or 0) + 1}"
                if p.get("t_start_h") is not None:
                    key += f" (t = {p['t_start_h']:.1f} h)"
            rows.append((key, val))
    if data.get("probe") == "hall_tdep":
        # 138 points on real files — aggregate rows, not one per point.
        pts = [p for p in (data.get("points") or [])
               if isinstance(p, dict) and p.get("R_H") is not None]
        if pts:
            n_res = sum(1 for p in pts if p.get("r_h_sigma") is not None)
            n_2pt = sum(1 for p in pts if p.get("sigma_zero_dof"))
            n_deg = sum(1 for p in pts if p.get("sigma_degenerate"))
            deg_txt = (f"; {n_deg} have a degenerate residual σ (exact fit, no scatter to "
                       f"estimate from — not an uncertainty)" if n_deg else "")
            rows.append(("R_H(T) σ (residual)",
                         f"{n_res}/{len(pts)} points carry a residual σ (fit scatter); "
                         f"{n_2pt} are 2-point (no σ){deg_txt}"))
            inst = sorted(p["r_h_sigma_instrument"] for p in pts
                          if p.get("r_h_sigma_instrument") is not None)
            if inst:
                med = inst[len(inst) // 2]
                # F7 (final-review): an absolute m³/C sigma is unreadable until divided by
                # |R_H| — on the real Hall file the median sigma_inst is 139 % of the value it qualifies.
                # The relative number is the entire point, so it rides NEXT TO the number
                # rather than only in the status banner.
                rel = sorted(p["r_h_sigma_instrument"] / abs(p["R_H"]) for p in pts
                             if p.get("r_h_sigma_instrument") is not None and p.get("R_H"))
                rel_txt = f" = {100 * rel[len(rel) // 2]:.0f}% of |R_H|" if rel else ""
                rows.append(("R_H(T) σ_inst",
                             f"median {med:.3g} m³/C{rel_txt} on {len(inst)}/{len(pts)} "
                             "points — σ_inst (instrument noise, not fit quality)"))
            # 2026-09-14: the carrier SIGN's own confidence, aggregated like the rows above
            # (138 points on real files). Phi(|R_H|/σ) with the σ the decline judges by.
            sc = sorted(p["carrier_sign_confidence"] for p in pts
                        if p.get("carrier_type") is not None
                        and p.get("carrier_sign_confidence") is not None)
            if sc:
                med_sc = (sc[len(sc) // 2] if len(sc) % 2
                          else 0.5 * (sc[len(sc) // 2 - 1] + sc[len(sc) // 2]))
                n_low = sum(1 for c in sc if c < 0.95)
                rows.append(("carrier sign confidence",
                             f"median {med_sc:.2f} over {len(sc)} published points "
                             f"(Φ(|R_H|/σ)); {n_low}/{len(sc)} below 0.95"))
    if data.get("probe") == "resistivity":
        for b in data.get("bridges") or []:
            ch = b.get("channel")
            if b.get("rrr") is not None:
                std = b.get("rrr_std")
                # F13 (final-review): rrr_std is INSTRUMENT-derived (propagated from the
                # file's rho-std columns), so U5/O4 require it to be labeled as instrument
                # noise wherever it reaches a surface — a bare ± here was the one unqualified
                # error bar in the slice. It also excludes the dominant systematic (which
                # ramp, which endpoints), which the label now says out loud.
                rows.append((f"Ch{ch} RRR", f"{b['rrr']:.4g}" if std is None
                             else f"{b['rrr']:.4g} ± {std:.2g} "
                                  "(σ_inst — instrument noise; excludes ramp/endpoint choice)"))
            pl = b.get("power_law")
            if pl and ((pl.get("params") or {}).get("n") is not None
                       or (pl.get("withheld") or {}).get("params")):
                rows.append((f"Ch{ch} ρ = ρ₀ + A·Tⁿ",
                             _rho_powerlaw_row(pl, b.get("power_law_ladder"),
                                               b.get("power_law_n_spread"))))
            ar = b.get("arrhenius")
            if ar:
                rows.append((f"Ch{ch} ρ = ρ₀·exp(E_a/k_BT)",
                             _arrhenius_row(ar, b.get("arrhenius_ea_spread_mev"))))
            for c in b.get("rho_h_curves") or []:
                mr = c.get("mr_percent_at_max_field")
                t = c.get("held_temp_k")
                if mr is None or t is None:
                    continue
                flag = " (low confidence)" if c.get("low_confidence") else ""
                if c.get("mr_odd_contaminated"):
                    flag += " (one branch, includes odd Hall pickup)"
                rows.append((f"Ch{b.get('channel')} mr%@{t:.1f}K", f"{mr:.2f}%{flag}"))
                s = c.get("symmetrization") or {}
                mre = s.get("mr_percent_at_max_field")
                if mre is not None:
                    src = s.get("rho_zero_field_source")
                    base = {"remanent_pair": ", remanent pair",
                            "main_post_mean": ", main/post mean"}.get(
                                s.get("rho0_baseline") or "", "")
                    if s.get("rho0_baseline") == "remanent_pair":
                        base += {"interpolate": ", down(0) interpolated",
                                 "nearest": ", down(0) nearest"}.get(
                                     s.get("rho0_down_method") or "", "")
                    rows.append((f"Ch{b.get('channel')} mr% even@{t:.1f}K",
                                 f"{mre:.2f}% (branch-paired, ρ(0) {src}{base})"))
    if data.get("probe") == "heatcapacity":
        sug = data.get("entropy_rln_suggestion")
        if sug:
            label, rel = sug.get("label"), sug.get("rel_err")
            if sug.get("matched"):
                val = f"{label} (matched, {rel * 100:.0f}% off)"
            elif rel is not None:
                val = f"{label} (NOT matched — S_mag saturation is {rel * 100:.0f}% away)"
            else:
                # rel_err None = no magnetic saturation to compare against (e.g. S_mag absent)
                val = f"{label} (NOT matched — no S_mag saturation to compare)"
            rows.append(("Rln suggestion", val))
    if data.get("probe") == "acms":
        for c in data.get("curves") or []:
            cp = c.get("chi_prime") or []
            if not cp:
                continue
            tag = f"{c.get('frequency_hz'):.0f}Hz,{c.get('amplitude_oe'):.3g}Oe,{c.get('direction')}"
            rows.append((f"{tag}.n", str(c.get("n_points"))))
            rows.append((f"{tag}.chi'@Tmin/Tmax", f"{cp[0]:.3g} / {cp[-1]:.3g}"))
            if c.get("sc"):
                rows.append((f"{tag}.Tc", f"{c['sc']['tc_mid_k']:.3f} K"))
            if c.get("peak"):
                rows.append((f"{tag}.T_f", f"{c['peak']['t_f_k']:.3f} K"))
    if data.get("probe") == "tto":
        for c in data.get("curves") or []:
            t = c.get("t") or []
            kap = c.get("kappa") or []
            if not t or not kap:
                continue
            # curve arrays are T-ascending, so [0] is T_min and [-1] is T_max
            tag = f"{c.get('field_oe', 0.0):.4g}Oe,{c.get('direction')}"
            rows.append((f"{tag}.n", str(c.get("n_points"))))
            rows.append((f"{tag}.κ@Tmin/Tmax", f"{kap[0]:.3g} / {kap[-1]:.3g}"))
            see = c.get("seebeck")
            if see and see[-1] is not None:
                rows.append((f"{tag}.S@Tmax", f"{see[-1]:.3g} µV/K"))
        rrr = data.get("rrr")
        if rrr:
            std = rrr.get("rrr_std")
            rows.append(("RRR", f"{rrr.get('rrr'):.4g}" if std is None
                         else f"{rrr.get('rrr'):.4g} ± {std:.2g}"))
            rows.append(("classification", str(rrr.get("classification"))))
        summary = data.get("summary") or {}
        if summary.get("pf_at_thigh") is not None:
            rows.append(("PF @ T_high", f"{summary['pf_at_thigh']:.4g} W/(K²·m)"))
        if summary.get("zt_peak") is not None and summary.get("zt_peak_t_k") is not None:
            # honesty: a maximum sitting at an end of the measured range is not an observed
            # peak — the sweep stopped there (analyzer's `zt_peak_at_edge`).
            label = ("ZT peak (at T range edge)" if summary.get("zt_peak_at_edge")
                     else "ZT peak")
            zstd = summary.get("zt_peak_std")
            val = (f"{summary['zt_peak']:.4g}" if zstd is None
                   else f"{summary['zt_peak']:.4g} ± {zstd:.2g}")
            rows.append((label, f"{val} @ {summary['zt_peak_t_k']:.1f} K"))
        kf = data.get("kappa_ph_fit")
        if kf:
            rows.append(("κ_ph ~ T^n", _kappa_ph_row(kf)))
        # `n_error_rows` is already emitted by the generic scalar walker above; a second
        # "error rows" row for the same number just read as two different measurements.
    # Results first, capabilities last (GUI review U2a): the capability list is the
    # explanation of what was NOT computed, not the headline.
    for c in (data.get("capabilities") or []):
        if not isinstance(c, dict) or "name" not in c:
            continue
        reason = c.get("reason") or ""
        txt = ("computed" if c.get("applicable") else
               "not computed" + (f" — {reason}" if reason else ""))
        rows.append((f"analysis: {_CAP_LABELS.get(c['name'], c['name'])}", txt))
    return rows

def _remember_expanded_ref(panel_ref, kind, on):
    """A card's expander slot holding the panel by weak reference (a closure over the panel
    would be a reference cycle through Qt that the garbage collector cannot see)."""
    panel = panel_ref()
    if panel is not None:
        panel._remember_expanded(kind, on)


class _WrapTable(QTableWidget):
    """The field/value table, with row heights that track the STRETCH column's real width (I2).

    `resizeRowsToContents()` on repopulate and on `sectionResized` is not enough: the stretch
    column's final width is computed by the header AFTER a view resize, and `sectionResized`
    does not fire for that recomputation. Measured on the real TTO file (offscreen, panel
    resized 1100 -> 520 -> 600 -> 650 px), the κ_ph row's height was one resize STALE at every
    step -- 31 px (2 lines) at 520 px where the text needs 3.7 lines, so `log-log 2.01` and the
    whole "fit scatter only, not the uncertainty on n" caveat were elided. The tooltip carried
    them, but the two clauses that stop a reader binding σ_stat to n must not be the part that
    gets cut. Recomputing from the VIEW's own resize fixes the lag at every width.

    Not recursive: `resizeRowsToContents` changes row heights only. It can add or remove the
    vertical scrollbar, which resizes the viewport once more; that second pass computes the
    same heights and stops.

    `sectionResized` is emitted while the header is still mid-update: `columnWidth()` inside
    the handler returns the OLD width (measured: signal 856 -> 756, `columnWidth(1)` 856).
    Recomputing synchronously there therefore sized every row for the width the column just
    LEFT. It bites when only the viewport changes -- the vertical scrollbar appearing after a
    repopulate shrinks the stretch column with no view resize at all -- and on Windows at the
    default 1100 px window that left the κ_ph row one line tall where it needs two, clipping
    the caveat. So the recompute hangs off `updateGeometries()` instead: QTableView runs it
    from its own column-resize timer, i.e. after the header has settled, and it fires only
    when a column width actually changed. (A first version queued a Python slot on
    `sectionResized`; it worked, but posted Python callbacks are one more thing that can be
    pending when widgets are torn down, so this needs neither a signal nor a posted call.)"""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._fitted_widths = None
        self._fitting = False
        self._init_readonly()

    def updateGeometries(self):
        super().updateGeometries()
        if "_fitting" not in self.__dict__:
            return      # a wrapper whose __dict__ the cyclic GC already cleared (dying widget)
        widths = tuple(self.columnWidth(c) for c in range(self.columnCount()))
        if widths != self._fitted_widths and not self._fitting:
            self._fitting = True
            try:
                self.resizeRowsToContents()
            finally:
                self._fitting = False
            self._fitted_widths = widths

    def _init_readonly(self):
        # GUI review D9: the cells are analysis OUTPUT. Editable cells let a typed number sit
        # on screen as if the analyzer had produced it. Read-only; copy is the way out.
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        # bound method, not a lambda over self: that is a reference cycle through Qt the
        # garbage collector cannot see (the panel then lives until interpreter exit)
        self.customContextMenuRequested.connect(self._show_context_menu)

    def _show_context_menu(self, pos):
        self.build_context_menu().exec(self.viewport().mapToGlobal(pos))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.resizeRowsToContents()

    def selection_tsv(self) -> str:
        """Selected cells as tab-separated rows (rectangular hull; unselected cells blank)."""
        idx = self.selectedIndexes()
        if not idx:
            return ""
        rows = sorted({i.row() for i in idx}); cols = sorted({i.column() for i in idx})
        sel = {(i.row(), i.column()) for i in idx}
        out = []
        for r in rows:
            cells = []
            for c in cols:
                it = self.item(r, c)
                cells.append(it.text() if (r, c) in sel and it is not None else "")
            out.append("\t".join(cells))
        return "\n".join(out)

    def copy_selection(self) -> None:
        text = self.selection_tsv()
        if text:
            QGuiApplication.clipboard().setText(text)

    def build_context_menu(self) -> QMenu:
        menu = QMenu(self)
        copy = menu.addAction("Copy")
        copy.setShortcut(QKeySequence.StandardKey.Copy)
        copy.setEnabled(bool(self.selectedIndexes()))
        copy.triggered.connect(self.copy_selection)
        menu.addAction("Select all", self.selectAll)
        return menu

    def keyPressEvent(self, e):
        if e.matches(QKeySequence.StandardKey.Copy):
            self.copy_selection()
            e.accept()
            return
        super().keyPressEvent(e)


class PlotCard(QFrame):
    """One plot kind: a canvas, or a placeholder when render raises/gated."""
    edited = Signal()

    def __init__(self, results, entry, style, overlay=None, parent=None):
        super().__init__(parent)                         # parent from birth: never a top-level
        self.entry = entry                               # widget, so it can't flash as a window on macOS
        self._lay = QVBoxLayout(self)
        self.canvas = None
        self.figure = None
        self.manual_line = None                  # live "model (manual)" Line2D, display-only
        self._badge = None
        self._dup_badge = None
        self._noeffect = None                    # D4: options this card's figure ignored
        self._placeholder = None
        self._results = results
        self._style = style
        self._overlay = overlay
        kind = _KIND_MAP[entry.kind]
        self.title = QLabel(kind.label)
        self.title.setStyleSheet("font-weight:bold;")
        self._lay.addWidget(self.title)
        _fu = getattr(style, "field_unit", "Oe")
        series = (overlay_series(kind, results, overlay, field_unit=_fu) if overlay is not None
                  else kind.series(results[0], field_unit=_fu))
        if entry.kind in _CHECKLIST_HIDES_FIT:
            series = [s for s in series if s.role != "fit"]
        self.strip = AxisStrip(series, entry.spec, kind)
        self.strip.spec_changed.connect(self._on_spec_changed)
        self._lay.addWidget(self.strip)
        self.render(results, style, overlay)
        self._maybe_add_badge(results)

    def _maybe_add_badge(self, results):
        all_diags = [d for r in results for d in (getattr(r, "diagnostics", []) or [])]
        outs = [d for d in all_diags if d.kind == "outliers"]
        dups = [d for d in all_diags if d.kind == "duplicate_setpoints"]
        if outs:
            n = sum(d.data.get("n_outliers", 0) for d in outs)
            badge = QLabel(f"⚠ {n} outliers")
            badge.setStyleSheet("color:#b35900; font-weight:bold;")
            badge.setToolTip("; ".join(f"{d.scope}: {d.message}" for d in outs))
            self._lay.insertWidget(1, badge)
            self._badge = badge
        if dups:
            dbadge = QLabel(f"⚠ {len(dups)} setpoint warning(s)")
            dbadge.setStyleSheet("color:#b35900; font-weight:bold;")
            dbadge.setToolTip("; ".join(f"{d.scope}: {d.message}" for d in dups))
            self._lay.insertWidget(1, dbadge)
            self._dup_badge = dbadge

    def render(self, results, style, overlay=None):
        self._style = style
        if self.canvas is not None:
            self.canvas.hide()                       # hide before orphaning (macOS window flash)
            self._lay.removeWidget(self.canvas); self.canvas.setParent(None)
            self.canvas.deleteLater(); self.canvas = None; self.figure = None
        self.manual_line = None                      # dies with the old figure
        if self._placeholder is not None:
            self._placeholder.hide()
            self._lay.removeWidget(self._placeholder); self._placeholder.setParent(None)
            self._placeholder.deleteLater(); self._placeholder = None
        if self._noeffect is not None:
            self._noeffect.hide()
            self._lay.removeWidget(self._noeffect); self._noeffect.setParent(None)
            self._noeffect.deleteLater(); self._noeffect = None
        try:
            display_style = style.model_copy(update={"dpi": _SCREEN_DPI})
            from cryosweep_core.plotting.acted import track
            import warnings as _warnings
            with track() as seen, _warnings.catch_warnings(record=True) as _rec:
                _warnings.simplefilter("always")
                fig = render_kind(results, self.entry.kind, self.entry.spec, display_style,
                                  overlay=overlay)
            self._show_no_effect(seen, style, [str(w.message) for w in _rec])
            # overlay mode is a comparison view, not QC of one file -> suppress per-file status warning
            status = results[0].status if overlay is None else "ok"
            if status in ("low_confidence", "gated"):
                fig.suptitle(f"⚠ {status}")
            self.canvas = FigureCanvasQTAgg(fig)
            self.canvas.setMinimumHeight(280)
            # and a floor width: below it constrained layout collapses and the axis labels
            # leave the canvas (narrower plots pane since GUI batch 2); the grid scrolls instead
            self.canvas.setMinimumWidth(240)
            # Expanding vertically so the canvas absorbs extra grid-cell height
            # (fixes the 1×2 vertical gap); title/AxisStrip stay stretch 0 at top.
            self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding,
                                      QSizePolicy.Policy.Expanding)
            self._lay.addWidget(self.canvas, 1)
            self.figure = fig
        except NothingToPlot:                               # benign: the file has no such data
            ph = QLabel(f"{self.entry.kind}: not applicable — no data of this kind in this file")
            ph.setWordWrap(True)                            # a long one-line label would widen the
            ph.setStyleSheet("color:#999; padding:12px;")   # grid cell and squeeze the plot cards
            self._lay.addWidget(ph)
            self._placeholder = ph
        except Exception as e:                              # genuine rendering failure: keep it visible
            msg = str(e)
            ph = QLabel(f"{self.entry.kind}: rendering failed — {type(e).__name__}"
                        + (f": {msg[:200]}" if msg else ""))
            ph.setWordWrap(True)
            ph.setStyleSheet("color:#b00020; padding:12px; font-weight:bold;")
            self._lay.addWidget(ph)
            self._placeholder = ph

    def _show_no_effect(self, seen, style=None, rendered_warnings=()):
        """D4 (single and compare view alike): the figure options set on this card -- in its
        spec or in the global style (N3) -- that the figure did not act on, plus the render's
        option warnings (coarse bins, an empty split side: S1/S4), as one small grey line
        under the title."""
        from cryosweep_core.plotting import options as _O
        probe = _KIND_MAP[self.entry.kind].probe
        used = _O.spec_options_set(self.entry.spec) + _O.style_options_set(style)
        msgs = _O.no_effect_warnings(used, [(self.entry.kind, probe, seen)])
        opt_warns = list(dict.fromkeys(
            w for w in rendered_warnings if w.startswith(_O.OPTION_WARNING_PREFIXES)))
        if not msgs and not opt_warns:
            return
        names = [m.split(_O.NO_EFFECT_PREFIX, 1)[-1].split(" changed no figure")[0]
                 for m in msgs]
        parts = (["no effect here: " + "; ".join(n.split(" = ")[0] for n in names)]
                 if names else [])
        parts += [w.split("; to coarsen")[0] for w in opt_warns]
        msgs = msgs + opt_warns
        lab = QLabel(" · ".join(parts))
        lab.setWordWrap(True)
        lab.setStyleSheet("color:#777; font-size:11px;")
        lab.setToolTip("\n".join(msgs))
        lab.setObjectName("no_effect_note")
        self._lay.insertWidget(1, lab)
        self._noeffect = lab

    def _on_spec_changed(self):
        self.render(self._results, self._style, self._overlay)
        self.edited.emit()


#: narrowest grid card worth drawing a figure in (GUI review U1b: six TTO canvases were
#: 107 px wide at the old default size, and 3-column figures collided at 1500x900)
_MIN_CARD_W = 360


def _grid_dims(n: int, width: int | None = None) -> int:
    """Return number of columns for n cards per the spec:
    1→1, 2→2, 3–4→2, 5–6→3, >6→2 -- capped by the available *width* (if known) so no card
    is narrower than _MIN_CARD_W; the extra rows scroll instead.
    """
    if n <= 1:
        cols = 1
    elif n <= 4:
        cols = 2
    elif n <= 6:
        cols = 3
    else:
        cols = 2
    if width is not None:
        cols = min(cols, max(1, int(width) // _MIN_CARD_W))
    return cols


class OutputPanel(QWidget):
    layout_edited = Signal()

    def __init__(self):
        super().__init__()
        self._registry = build_default_registry()
        self.style = GlobalStyle()
        self._cards: list[PlotCard] = []
        self._focus_index: int = 0
        self._mode: str = "grid"
        #: casefolded labels of the owning tab's input panel (None = unknown); set by ProbeTab
        self.input_labels: set[str] | None = None

        root = QVBoxLayout(self)

        # ── Grid / Focus toggle bar ──────────────────────────────────────────
        bar = QHBoxLayout()
        self._grid_btn = QPushButton("Grid")
        self._focus_btn = QPushButton("Focus")
        self._grid_btn.setCheckable(True)
        self._focus_btn.setCheckable(True)
        self._grid_btn.setChecked(True)
        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        self._mode_group.addButton(self._grid_btn)
        self._mode_group.addButton(self._focus_btn)
        bar.addWidget(self._grid_btn)
        bar.addWidget(self._focus_btn)
        # Focus navigation: prev/next stepper (only meaningful in Focus mode)
        self._focus_prev_btn = QPushButton("◀")
        self._focus_next_btn = QPushButton("▶")
        self._focus_prev_btn.setMaximumWidth(36)
        self._focus_next_btn.setMaximumWidth(36)
        self._focus_label = QLabel("")
        bar.addSpacing(12)
        bar.addWidget(self._focus_prev_btn)
        bar.addWidget(self._focus_label)
        bar.addWidget(self._focus_next_btn)
        bar.addStretch(1)
        root.addLayout(bar)

        # ── capability hint strip: explains WHY expected plots are empty ─────
        # (e.g. "R_H: thickness required") so missing-input plots aren't silent.
        self._cap_strip = QLabel("")
        self._cap_strip.setWordWrap(True)
        self._cap_strip.setStyleSheet(
            "color:#8a6d00; background:#fff8e1; border:1px solid #ffe082;"
            " border-radius:4px; padding:6px 8px;")
        self._cap_strip.setVisible(False)
        root.addWidget(self._cap_strip)

        # ── _empty sentinel — sibling of _scroll, NOT inside the grid ───────
        self._empty = QLabel(_LOAD_HINT)
        # Theme-aware text colour at the normal font size: the old small #777 grey was the
        # only explanation on screen for an error/empty view and was hard to read.
        self._empty.setStyleSheet("color: palette(window-text); padding:20px;")
        self._empty.setWordWrap(True)
        # Plots (or the empty-state caption) above, the result table below, on a draggable
        # splitter (GUI review U1d: the table used to take a fixed slice of the height).
        self._split = QSplitter(Qt.Orientation.Vertical)
        self._split.setChildrenCollapsible(False)
        self._plots_host = QWidget()
        _ph = QVBoxLayout(self._plots_host); _ph.setContentsMargins(0, 0, 0, 0)
        self._empty.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        _ph.addWidget(self._empty)

        # ── scroll area with QGridLayout host ────────────────────────────────
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._stack_host = QWidget()
        self._grid = QGridLayout(self._stack_host)
        self._scroll.setWidget(self._stack_host)
        self._scroll.setVisible(False)          # hidden until first plot
        _ph.addWidget(self._scroll, 1)
        self._split.addWidget(self._plots_host)
        root.addWidget(self._split, 1)

        self.table = _WrapTable(0, 2)
        self.table.setHorizontalHeaderLabels(["field", "value"])
        # The default 100 px columns TRUNCATE every long value while ~550 px of the widget sits
        # empty — measured on the real TTO file the κ_ph row needs 371 px and rendered as
        # "n = 2.03 ± ...", i.e. the headline number with every corrective clause cut off. That
        # is the exact over-claim the integrity slice exists to prevent, so the value column
        # STRETCHES to the free width and every value cell also carries itself as a tooltip
        # (see show_result) for anything still too long for the stretched column.
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        # Stretching alone is not enough: the honest κ_ph row is ~160 chars (809 px measured),
        # longer than the stretched column at any ordinary window size. So the value column also
        # WRAPS, and row heights are recomputed on every repopulate and on every column resize —
        # otherwise the wrapped lines 2..n are clipped by a one-line-tall row.
        self.table.setWordWrap(True)
        # ElideNone belongs WITH the wrap: eliding is what silently drops the tail of a value,
        # and with correct row heights (see _WrapTable) there is nothing left to elide.
        self.table.setTextElideMode(Qt.TextElideMode.ElideNone)
        # (row heights on column resize: deferred inside _WrapTable -- see its docstring)
        self._split.addWidget(self.table)
        self._split.setStretchFactor(0, 3)
        self._split.setStretchFactor(1, 1)
        self.table.setVisible(False)            # an empty grid is noise; shown with rows
        self._user_split = False                # True once the user drags the handle
        self._split.splitterMoved.connect(self._on_split_moved)   # bound: no Qt cycle

        # test/back-compat hooks
        self.placeholder_shown = False
        self.status_stamped = False
        #: plot kinds whose per-plot "controls" expander the user left open (U4c);
        #: session-only, per panel (one panel per tab)
        self._expanded_kinds: set[str] = set()

        # connect toggle + navigation buttons
        self._grid_btn.clicked.connect(self._on_grid_mode)
        self._focus_btn.clicked.connect(self._on_focus_mode)
        # Bound methods, not `lambda: self._step_focus(...)`: a lambda closing over `self` that
        # is stored in a child's connection is a cycle through C++ that Python's gc cannot see,
        # so every OutputPanel ever built lived until interpreter exit and was torn down during
        # finalization -- which aborted the process (0xC0000409) after a passing test run.
        self._focus_prev_btn.clicked.connect(self._focus_prev)
        self._focus_next_btn.clicked.connect(self._focus_next)
        self._update_nav()

    # ── mode handlers ─────────────────────────────────────────────────────────

    def _on_grid_mode(self):
        # QButtonGroup (exclusive) already set check states before this slot runs.
        self._mode = "grid"
        self._apply_mode()

    def _on_focus_mode(self):
        self._mode = "focus"
        self._apply_mode()

    @property
    def last_figure(self):
        """The figure "Save plot" writes: the FOCUSED card's in Focus mode, else the first
        card that has one. A derived property, never a stored snapshot (KNOWN-ISSUES #22):
        it used to be captured once while the layout rendered — first card only, guarded by
        `and self.last_figure is None` — so navigating in Focus mode and pressing Save plot
        silently wrote a different figure than the one on screen."""
        n = len(self._cards)
        if n == 0:
            return None
        if self._mode == "focus":
            return self._cards[max(0, min(self._focus_index, n - 1))].figure
        return next((c.figure for c in self._cards if c.figure is not None), None)

    def _focus_prev(self):
        self._step_focus(-1)

    def _focus_next(self):
        self._step_focus(+1)

    def _on_split_moved(self, *_):
        self._user_split = True

    def _step_focus(self, delta: int):
        """Move the focused card by delta (wraps); only acts in Focus mode."""
        n = len(self._cards)
        if n == 0:
            return
        self._focus_index = (self._focus_index + delta) % n
        if self._mode != "focus":            # navigating implies focusing
            self._mode = "focus"
            self._focus_btn.setChecked(True)
        self._apply_mode()

    def _apply_mode(self):
        """Place the cards for the current mode; keep _focus_index valid.

        Focus mode used to only HIDE the other cards, leaving the focused one in its grid
        cell -- the plot never got bigger (GUI review U1c). Now the focused card is the only
        item in the grid and owns all of it; Grid mode puts every card back in its cell."""
        n = len(self._cards)
        if n:
            self._focus_index = max(0, min(self._focus_index, n - 1))
        self._place_cards()
        self._update_nav()

    def _place_cards(self):
        for c in range(self._grid.columnCount()):
            self._grid.setColumnStretch(c, 0)
        for r in range(self._grid.rowCount()):
            self._grid.setRowStretch(r, 0)
        for card in self._cards:
            self._grid.removeWidget(card)
        n = len(self._cards)
        if n == 0:
            return
        if self._mode == "focus":
            for i, card in enumerate(self._cards):
                card.setVisible(i == self._focus_index)
            self._grid.addWidget(self._cards[self._focus_index], 0, 0)
            self._grid.setColumnStretch(0, 1)
            self._grid.setRowStretch(0, 1)
            return
        ncols = _grid_dims(n, self._grid_width())
        self._ncols = ncols
        nrows = (n + ncols - 1) // ncols
        for i, card in enumerate(self._cards):
            self._grid.addWidget(card, i // ncols, i % ncols)
            card.setVisible(True)
        for col in range(ncols):
            self._grid.setColumnStretch(col, 1)
        for r in range(nrows):
            self._grid.setRowStretch(r, 1)

    def _grid_width(self) -> int | None:
        """Width the grid can use: the panel's own width less the scroll frame and a
        vertical scrollbar. The panel width, not the viewport's, because the viewport is not
        laid out yet when show_result places freshly made cards. None while the panel has
        never been shown (its width is a meaningless default then)."""
        if not self.isVisible():
            return None
        sb = self._scroll.verticalScrollBar().sizeHint().width()
        return max(0, self.width() - 2 * self._scroll.frameWidth() - sb - 24)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        # U1b: re-flow the grid when the width changes the column count
        if self._mode == "grid" and self._cards and \
                _grid_dims(len(self._cards), self._grid_width()) != getattr(self, "_ncols", None):
            self._place_cards()

    def _update_nav(self):
        """Enable nav buttons + label only when Focus mode has >1 card."""
        n = len(self._cards)
        nav_on = self._mode == "focus" and n > 1
        self._focus_prev_btn.setEnabled(nav_on)
        self._focus_next_btn.setEnabled(nav_on)
        if self._mode == "focus" and n:
            self._focus_label.setText(f"{self._focus_index + 1}/{n}")
        else:
            self._focus_label.setText("")

    # ── layout helpers ────────────────────────────────────────────────────────

    def _relayout_grid(self):
        """Re-place every card for the current mode (see _place_cards): in Grid mode at its
        (row, col) with equal stretch so cells fill the viewport evenly, stale stretches from
        a previous (larger) arrangement reset to 0 so empty ghost cells don't claim space."""
        if not self._cards:
            self._place_cards()
            self._update_nav()      # clear stale focus label + disable nav on empty view
            return
        self._apply_mode()

    def _clear_cards(self):
        for c in self._cards:
            # hide BEFORE orphaning: on macOS, reparenting a visible-flagged widget to None
            # briefly realizes it as its own top-level window (flashes + steals activation)
            c.hide()
            self._grid.removeWidget(c); c.setParent(None); c.deleteLater()
        self._cards = []

    # ---- live "model (manual)" overlay (ROADMAP 2b) ----
    # Display-only: it never enters the analysis result, so CSV/JSON/report and the
    # "Export plots…" path (which re-render from the result) can never carry it. It lives
    # and dies with the on-screen figure (_clear_cards / PlotCard.render drop it).

    MANUAL_GID = "manual_model"

    def update_manual_curve(self, kinds, x, y, label) -> None:
        """Draw or update the hand-set model curve on the cards for *kinds*. A model
        evaluation, never a refit: dashed, its own gid, labelled distinctly from the fit."""
        from cryosweep_core.plotting.render import refresh_legend
        for card in self._cards:
            if card.entry.kind not in kinds or card.figure is None:
                continue
            ax = card.figure.axes[0]                     # main axes (insets are appended after)
            ln = card.manual_line
            if ln is not None and ln.axes is ax:
                ln.set_data(x, y)
            else:
                ln, = ax.plot(x, y, ls="--", color="#1f77b4", lw=1.4, zorder=6,
                              gid=self.MANUAL_GID, label=label)
                card.manual_line = ln
                refresh_legend(ax, self.style, card.entry.spec)
            card.canvas.draw_idle()

    def has_manual_curves(self) -> bool:
        return any(card.manual_line is not None for card in self._cards)

    def clear_manual_curves(self) -> None:
        from cryosweep_core.plotting.render import refresh_legend
        for card in self._cards:
            ln = card.manual_line
            if ln is None:
                continue
            try:
                ln.remove()
            except (ValueError, NotImplementedError):
                pass                                     # already gone with a re-render
            card.manual_line = None
            if card.figure is not None:
                refresh_legend(card.figure.axes[0], self.style, card.entry.spec)
                card.canvas.draw_idle()

    def _default_layout(self, result):
        probe = (result.data or {}).get("probe")
        kinds = self._registry.plot_kinds_for(probe)
        return build_default_layout(kinds, result)

    def show_result(self, results, layout=None, overlay=None) -> None:
        results = results if isinstance(results, list) else [results]
        self._clear_cards()
        self.placeholder_shown = False
        primary = results[0]
        self.status_stamped = (overlay is None) and primary.status in ("low_confidence", "gated")
        layout = layout if layout is not None else self._default_layout(primary)
        hint = "" if overlay is not None else _capability_hint(primary.data, self.input_labels)
        self._cap_strip.setText(hint)
        self._cap_strip.setVisible(bool(hint))
        has_plots = len(layout.plots) > 0
        self._empty.setText(_empty_message(primary, self.input_labels))
        self._empty.setVisible(not has_plots)
        self._scroll.setVisible(has_plots)
        for entry in layout.plots:
            card = PlotCard(results, entry, self.style, overlay, parent=self)  # parented -> no window flash
            self._cards.append(card)
            card.edited.connect(self.layout_edited)
            # U4c: a rebuild (refit, tab switch back) keeps the expanders the user opened
            card.strip.set_expanded(entry.kind in self._expanded_kinds)
            card.strip.expanded_changed.connect(
                functools.partial(_remember_expanded_ref, weakref.ref(self), entry.kind))
        if not self._cards or all(c.figure is None for c in self._cards):
            self.placeholder_shown = True
        self._relayout_grid()
        self.show_table(primary)                       # field/value table = the primary/focused file

    def _remember_expanded(self, kind: str, on: bool) -> None:
        if on:
            self._expanded_kinds.add(kind)
        else:
            self._expanded_kinds.discard(kind)

    def show_message(self, text: str) -> None:
        """No result to show (inputs invalid, no file included): drop every card, the
        capability strip and the table, and say why in the plot area -- never leave the
        previous result's plots and numbers standing as if they were current."""
        self._clear_cards()
        self.placeholder_shown = False
        self.status_stamped = False
        self._cap_strip.setText(""); self._cap_strip.setVisible(False)
        self._empty.setText(text); self._empty.setVisible(True)
        self._scroll.setVisible(False)
        self.table.setRowCount(0)
        self.table.setVisible(False)

    def show_table(self, result) -> None:
        """Fill the field/value table from one result (in compare mode: the selected file)."""
        rows = flatten_rows(result.data or {})
        self.table.setRowCount(len(rows))
        for i, (k, v) in enumerate(rows):
            key = QTableWidgetItem(k)
            key.setFlags(key.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(i, 0, key)
            item = QTableWidgetItem(v)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            item.setToolTip(v)          # nothing is unreadable even if the column still elides
            self.table.setItem(i, 1, item)
        was_hidden = self.table.isHidden()
        self.table.setVisible(bool(rows))
        if rows and was_hidden and not self._user_split:
            # stretch factors only share out EXTRA space; size the panes explicitly so the
            # plots keep ~3/4 of the height until the user drags the handle
            total = sum(self._split.sizes()) or self._split.height()
            self._split.setSizes([total * 3 // 4, total - total * 3 // 4])
        self.table.resizeRowsToContents()
