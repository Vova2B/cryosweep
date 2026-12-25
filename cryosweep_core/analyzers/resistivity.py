from __future__ import annotations
import hashlib, pathlib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, PrivateAttr
from cryosweep_core.io.columns import canonicalize_columns, UNIT_OHM_CM, rho_factor
from cryosweep_core.detect.sweeps import segment_sweeps
from cryosweep_core.detect.hall_channel import detect_hall_channel
from cryosweep_core.analyzers.resistive_tc import detect_resistive_tc
from cryosweep_core.analyzers.field_symmetrization import (FieldSymmetrization,
                                                           symmetrize_field_loop,
                                                           DEFAULT_B_SAT_OE, DEFAULT_RHO0_BASELINE,
                                                           DEFAULT_RHO0_DOWN,
                                                           DEFAULT_ZERO_TOL_OE,
                                                           DEFAULT_OUTLIER_K)
from cryosweep_core.fitting.transport import (LinearFitModel, PowerLawRhoModel,
                                         RhoT2FermiLiquidModel, fit_rho_powerlaw_ladder)
from cryosweep_core.fitting.uncertainty import rrr_sigma

_HONESTY_FLAGS = {"window_sensitive", "ladder_incomplete"}   # closed O7: annotations
                                       # that do not revoke capability
from cryosweep_core.remedy import FIXED_PRIOR, status_from_confidence, remedy_for, cli_hint, low_confidence_warning
from cryosweep_core.result import Result, FitResult, Provenance, Diagnostic, Gate
from cryosweep_core.robust import outlier_stats, outlier_mask, is_log_space, OUTLIER_MIN_N
from cryosweep_core.registry import Need
from cryosweep_core.grouping import group_segments_by_setpoint
from cryosweep_core.detect.gaps import chunk_ids
from cryosweep_core.analyzers.hall import _loop_instances, REPEAT_LOOP
from cryosweep_core.fitting.transport import (NO_FIT_LINE_FLAGS, POWER_LAW_DECLINE_FLAGS,
                                              _RHO_LADDER_RUNGS,
                                              fit_arrhenius_ladder,
                                              ARRHENIUS_DECLINE_FLAGS)

from cryosweep_core.units import ZERO_FIELD_OE as _ZERO_FIELD_OE   # single-sourced
from cryosweep_core.units import OE_PER_T
_RRR_K = 5                 # nearest-extreme physical points to median for RRR endpoints
# RRR is a residual-resistivity ratio only when the ramp reaches both ends of the definition
# (2026-11-14 review D2: 18-70 K and 119-181 K fragments were labelled "RRR"). Below these
# bounds the ratio is still reported, under its real name (`rho_ratio`) with both temperatures.
_RRR_T_HIGH_MIN_K = 250.0
_RRR_T_LOW_MAX_K = 20.0
_LOWT_MAX_K = 30.0         # low-T window for power-law / linear fit
_MR_NOISE_FLOOR = 1e-9     # Ohm*cm; rho0 below this -> MR low_confidence
_OUTLIER_WARN_FRACTION = 0.005   # outlier fraction at/above which a diagnostic is severity "warning"
_EXCLUDE_MIN_N = OUTLIER_MIN_N   # below this, MAD is too unstable -> diagnostic-only, never exclude


# ---- typed result models ---------------------------------------------------
class RhoTCurve(BaseModel):
    model_config = ConfigDict(extra="ignore")
    held_field_oe: float | None = None
    direction: int = 0
    n_points: int = 0
    classification: str = "unknown"     # metallic | insulating | non_monotonic | unknown
    temperature: list[float] = []
    rho: list[float] = []               # Ohm*cm
    # resistive superconducting transition (PQ-4); absent => not detected
    tc_onset_k: float | None = None
    tc_mid_k: float | None = None
    tc_zero_k: float | None = None
    tc_rho_normal: float | None = None
    tc_low_confidence: bool | None = None

class RhoHCurve(BaseModel):
    model_config = ConfigDict(extra="ignore")
    held_temp_k: float | None = None
    direction: int = 0
    n_points: int = 0
    # baseline of the ONE-BRANCH (raw) MR: rho(0) interpolated at H = 0 on the widest ramp, so
    # it carries that branch's remanent odd pickup. mr_percent_at_max_field, the raw MR(H)
    # curve and mr_raw_percent_at_common_field divide by it. The even MR's baseline is
    # symmetrization.rho_zero_field (named by symmetrization.rho0_baseline).
    rho_zero_field: float | None = None
    rho_zero_field_basis: str = "one_branch"
    mr_percent_at_max_field: float | None = None
    max_abs_field_oe: float | None = None
    low_confidence: bool = False
    field: list[float] = []
    rho: list[float] = []               # Ohm*cm
    # constituent-ramp sweep directions before DQ-B display grouping (PQ-4 arrow craft)
    directions: list[int] = []
    # --- 0.8.0-dev branch-paired odd/even separation (appended last; additive-only). The
    # legacy one-branch MR above is unchanged; mr_odd_contaminated says whether it carries a
    # resolved odd-in-(B, M) part (Hall pickup) - None when the loop cannot be separated
    # (unknown, not clean). The pickup-free MR is symmetrization.mr_percent_at_max_field. ---
    mr_odd_contaminated: bool | None = None
    symmetrization: FieldSymmetrization | None = None
    # --- 0.8.0-dev loop instances (appended last; additive-only). The drawn loop above still
    # groups every field segment at the setpoint (KNOWN-ISSUES 53). The MR fields and
    # `symmetrization` describe ONE loop instance (hall._loop_instances: temperature cluster x
    # contiguous run, split at time gaps), the one holding the widest ramp: mr_loop_index is
    # its position in time order, n_loops_at_temperature how many instances the setpoint has.
    mr_loop_index: int = 0
    n_loops_at_temperature: int = 1
    # --- 0.8.0 MR at a common field B_c (appended last; additive-only; ResistivityCfg.mr_field_T,
    # docs/physics-reference.md "MR at a common field"). mr_percent_at_common_field = MR at
    # mr_common_field_T (the field it was evaluated at: B_c, or the loop's own reach within 5 %
    # of it), from `mr_common_field_basis` ("even" = branch-paired even part, "raw" = the
    # one-branch loop). mr_raw_percent_at_common_field / mr_odd_percent_at_common_field: the
    # raw loop and the odd part [O(+b) - O(-b)]/2 / rho(0) at the same field, for display.
    # mr_flags: mr_field_short (the loop stops short of B_c: declined, never extrapolated). ---
    mr_percent_at_common_field: float | None = None
    # the same even MR normalised by the second rho(0) (symmetrization.rho0_end0, the 0 T end
    # reading); equal to mr_percent_at_common_field when the loop has no separate end reading
    mr_percent_at_common_field_end0: float | None = None
    # the same even MR normalised by symmetrization.rho0_uncorrected (flag
    # rho0_drift_extrapolated); None when no rho(0) reading is drift-extrapolated
    mr_percent_at_common_field_uncorrected: float | None = None
    mr_common_field_T: float | None = None
    mr_common_field_basis: str | None = None
    # even basis: which time-reversal pair(s) the value comes from - "down+return" (main +b
    # with the return at -b; "up+return" for a loop run the other way) | "both_pairs" (closed
    # loop: both genuine pairs averaged). Virgin-paired values are never used.
    mr_common_field_pairing: str | None = None
    mr_raw_percent_at_common_field: float | None = None
    mr_odd_percent_at_common_field: float | None = None
    mr_flags: list[str] = []
    _raw_H: object = PrivateAttr(default=None)       # the widest ramp (legacy MR basis), Oe
    _raw_rho: object = PrivateAttr(default=None)
    _raw_side: float = PrivateAttr(default=0.0)      # sign of the field legacy MR is taken at

class BridgeResult(BaseModel):
    model_config = ConfigDict(extra="ignore")
    channel: int
    rho_source: str                     # "geometry" | "instrument_column"
    rho_unit: str = "Ohm*cm"
    classification: str = "unknown"
    rrr: float | None = None
    rrr_t_high: float | None = None
    rrr_t_low: float | None = None
    residual_rho: float | None = None   # rho0 from the power-law fit (Ohm*cm)
    rho_t_curves: list[RhoTCurve] = []
    rho_h_curves: list[RhoHCurve] = []
    power_law: FitResult | None = None
    low_t_linear: FitResult | None = None
    rho_t2_linear: FitResult | None = None   # forced-n=2 Fermi-liquid (rho=rho0+beta*T^2), metallic ramp only
    # --- 2026-08-10 uncertainty-honesty additive field (declared LAST: append-only JSON key
    # order). sigma_RRR propagated from the instrument's per-row Std. Dev. column via the
    # shared fitting/uncertainty helpers, on the SAME ramp rows and endpoint policy the
    # shipped RRR uses. None when the std column is absent (e.g. bare-TAB dc-rho files),
    # non-finite in the endpoint windows, or rrr is None. Reporting-only (spec §4). ---
    rrr_std: float | None = None
    # Power-law cutoff ladder (spec §3, closed O7): the primary fit (power_law above) stays
    # byte-identical; the ladder + spread are additive honesty surfaces. window_sensitive on
    # the primary is an annotation, NOT a fit failure (O7). ---
    power_law_ladder: list[dict] | None = None
    power_law_n_spread: float | None = None
    # --- 2026-09-05 activated transport (appended last; additive-only contract). E_a is
    # reported AS MEASURED; the only gap field is params["e_g_assuming_intrinsic_mev"] -
    # the intrinsic assumption travels in the name (extrinsic factor is 1, and transport
    # alone cannot tell the regimes apart). ---
    arrhenius: FitResult | None = None
    arrhenius_ladder: list[dict] | None = None
    arrhenius_ea_spread_mev: float | None = None
    arrhenius_alt_models: dict | None = None
    # --- 2026-11-14 RRR definition (review D2; appended last). rrr_basis says which rho the
    # denominator is: "lowest_t" (rho at the bottom of the ramp) or "normal_state_above_tc"
    # (a detected resistive transition: rho_N just above onset, never the zero-resistance
    # floor). When the ramp does not reach both _RRR_T_* bounds, rrr is None, rrr_declined
    # carries the reason, and the plain endpoint ratio is rho_ratio with its two temperatures.
    rrr_basis: str | None = None
    rrr_declined: str | None = None
    rho_ratio: float | None = None
    rho_ratio_t_high: float | None = None
    rho_ratio_t_low: float | None = None
    # --- 0.8.0-dev (append-only): how rho was obtained. rho_flags carries
    # rho_from_resistance_and_geometry (rho = R*A/L from the user's geometry, echoed in
    # `geometry`) and rho_column_geometry_mismatch (rho_column_consistency = median of
    # rho_column / (R*A/L) is off by more than RHO_CONSISTENCY_TOL). ---
    rho_flags: list[str] = []
    geometry: dict | None = None
    rho_column_consistency: float | None = None

class Capability(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str
    applicable: bool
    reason: str = ""
    # Review D12 (additive): set only where a user input can make this capability
    # applicable -- the structured remedy (cryosweep_core.remedy) for that input. Empty
    # means nothing the user can type changes it, so a front end must not suggest one.
    remedy: dict[str, str] = {}

class ResistivityData(BaseModel):
    model_config = ConfigDict(extra="ignore")
    probe: str = "resistivity"
    rho_source: str = ""                # "geometry" | "instrument_column" | "mixed" | ""
    bridges: list[BridgeResult] = []
    capabilities: list[Capability] = []
    excluded_hall_channel: int | None = None   # bridge routed out as Hall-wired (None = none)
    excluded_hall_source: str = ""             # "detected" | "override" | ""
    # 0.8.0: the common field every loop's MR is evaluated at (tesla) and where it came from:
    # "auto" (smallest |B|max among the loops) | "config" (resistivity.mr_field_T) | "".
    mr_common_field_T: float | None = None
    mr_common_field_source: str = ""


# ---- pure helpers ----------------------------------------------------------
def _sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()[:16] if path else ""

def _physical_mask(rho) -> np.ndarray:
    rho = np.asarray(rho, float)
    return np.isfinite(rho) & (rho > 0)

def _clean_mask(rho, cfg=None, T=None) -> np.ndarray:
    """Physical mask plus rejection of absurd high-side sentinel rows (rho >> curve median).
    When cfg.quality.exclude_outliers is set, ALSO drop robust median±k·MAD outliers so flagged
    points leave curves, MR endpoints, and fits together. Exclusion is skipped on sparse curves
    (n < _EXCLUDE_MIN_N) where MAD is unstable. cfg=None -> byte-identical to the pre-DQ-A path.

    SC exemption (owner-approved 2026-09-01): when `T` is given (rho(T) call sites) and the
    pre-exclusion curve carries a detected resistive transition, points below its tc_onset_k
    are exempt from exclusion — the superconducting state is a phase, not bad data. An accepted
    transition NEEDS a near-flat normal state, so its floor always sits far outside the robust
    band and would otherwise be silently dropped from curves, fits and the CSV. The robust
    center/scale are then computed over the normal state (T >= onset) only, so genuine
    normal-state spikes are still caught. No detected transition (or no T) -> byte-identical."""
    rho = np.asarray(rho, float)
    m = _physical_mask(rho)
    if not m.any():
        return m
    med = float(np.median(rho[m]))
    if med > 0:
        m = m & (rho < med * 1e4)
    q = getattr(cfg, "quality", None)
    if q is not None and q.exclude_outliers and int(m.sum()) >= _EXCLUDE_MIN_N:
        vals = rho
        if T is not None:
            Tarr = np.asarray(T, float)
            tc = detect_resistive_tc(Tarr[m], rho[m])
            onset = (tc or {}).get("tc_onset_k")
            if onset is not None:
                vals = np.where(Tarr < onset, np.nan, rho)   # exempt + keep stats normal-state-only
        mm = m & np.isfinite(vals)
        if int(mm.sum()) >= _EXCLUDE_MIN_N:
            log_space = is_log_space(vals[mm])
            om = outlier_mask(vals, k=q.outlier_k, log_space=log_space)
            m = m & ~om
    return m

def _endpoint(T, rho, lowest: bool, k: int, cfg=None):
    """Median rho over the k physical points nearest the min (lowest) / max T."""
    m = _clean_mask(rho, cfg, T=T) & np.isfinite(T)
    T, rho = np.asarray(T, float)[m], np.asarray(rho, float)[m]
    if T.size == 0:
        return float("nan"), float("nan")
    kk = min(k, T.size)
    order = np.argsort(T)
    sel = order[:kk] if lowest else order[-kk:]
    return float(np.median(T[sel])), float(np.median(rho[sel]))

def _rrr_t_floor(tc: dict | None):
    """Lowest T the RRR denominator may use. None without a transition. With one, one
    transition width (onset - zero) above onset, so the denominator is the normal state and
    not the rounding of the drop; 10 % above onset when the zero crossing is unresolved."""
    onset = (tc or {}).get("tc_onset_k")
    if onset is None:
        return None
    zero = (tc or {}).get("tc_zero_k")
    width = (onset - zero) if (zero is not None and onset > zero) else 0.1 * onset
    return float(onset + width)


def _rrr(T, rho, k: int = _RRR_K, cfg=None):
    """RRR = rho(T_high)/rho(T_low). Returns (rrr, t_high, t_low) or (None,None,None)."""
    t_lo, r_lo = _endpoint(T, rho, True, k, cfg)
    t_hi, r_hi = _endpoint(T, rho, False, k, cfg)
    if not (np.isfinite(r_lo) and np.isfinite(r_hi)) or r_lo <= 0:
        return None, None, None
    return float(r_hi / r_lo), float(t_hi), float(t_lo)

def _classify(T, rho, cfg=None) -> str:
    """metallic if rho rises with T (robust endpoints), insulating if it falls."""
    t_lo, r_lo = _endpoint(T, rho, True, _RRR_K, cfg)
    t_hi, r_hi = _endpoint(T, rho, False, _RRR_K, cfg)
    if not (np.isfinite(r_lo) and np.isfinite(r_hi)) or r_lo <= 0:
        return "unknown"
    ratio = r_hi / r_lo
    if ratio > 1.02:
        return "metallic"
    if ratio < 0.98:
        return "insulating"
    return "non_monotonic"

def _mr_percent(H, rho, cfg=None):
    """MR% = [rho(Hmax)-rho(0)]/rho(0)*100, rho(0) interpolated at H=0.
    Returns (rho0, mr_percent, max_abs_field, low_confidence)."""
    H = np.asarray(H, float); rho = np.asarray(rho, float)
    m = _clean_mask(rho, cfg) & np.isfinite(H)
    H, rho = H[m], rho[m]
    if H.size < 3 or H.min() > 0 or H.max() < 0:
        return None, None, None, True               # cannot bracket H=0
    order = np.argsort(H)
    Hs, rs = H[order], rho[order]
    rho0 = float(np.interp(0.0, Hs, rs))
    j = int(np.argmax(np.abs(Hs)))
    hmax, rmax = float(Hs[j]), float(rs[j])
    if rho0 <= 0:
        return None, None, hmax, True
    mr = (rmax - rho0) / rho0 * 100.0
    low = rho0 < _MR_NOISE_FLOOR
    return rho0, float(mr), float(abs(hmax)), bool(low)


def _outlier_diagnostics(bridges, k: float) -> list:
    """Emits one Diagnostic per ρ(T)/ρ(H) curve with >=1 outlier; severity 'warning' when
    the outlier fraction >= _OUTLIER_WARN_FRACTION, else 'info'. Non-destructive — reads
    curves only."""
    diags = []
    for b in bridges:
        for kind_label, curves in (("ρ(T)", b.rho_t_curves), ("ρ(H)", b.rho_h_curves)):
            for c in curves:
                vals = c.rho
                onset = getattr(c, "tc_onset_k", None)
                if onset is not None:
                    # SC exemption (owner-approved): the superconducting state is a phase, not
                    # bad data — flag only the normal state (T >= onset), whose robust center/
                    # scale are then also computed without the below-Tc floor.
                    tarr = np.asarray(c.temperature, float)
                    vals = [r for t, r in zip(tarr, c.rho) if t >= onset]
                st = outlier_stats(vals, k=k)
                if st["n_outliers"] <= 0:
                    continue
                if kind_label == "ρ(T)":
                    setp = f"{c.held_field_oe:.1f} Oe" if c.held_field_oe is not None else "?"
                else:
                    setp = f"{c.held_temp_k:.1f} K" if c.held_temp_k is not None else "?"
                sev = "warning" if st["fraction"] >= _OUTLIER_WARN_FRACTION else "info"
                diags.append(Diagnostic(
                    kind="outliers", severity=sev,
                    scope=f"bridge{b.channel} {kind_label} {setp}",
                    message=f"{st['n_outliers']} outlier point(s) "
                            f"({st['fraction'] * 100:.1f}%); max/median {st['max_over_median']:.0f}×",
                    data=st))
    return diags


def _duplicate_setpoint_diagnostics(fsegs, cfg) -> list:
    """Always-on separation-sanity check over the field setpoints (bridge-independent).
    'unstable hold' — a single setpoint group's RAW per-segment temperatures span more than
    cfg.quality.setpoint_unstable_k (drift, or two setpoints wrongly merged). 'near-duplicate'
    — two adjacent groups whose RAW temperature intervals are closer than
    cfg.quality.setpoint_near_dup_k (rounding split one hold across a bin boundary). Comparing
    raw intervals — not the quantized keys, which are always >= half the bin width apart.
    Non-destructive: reads grouping only."""
    q = cfg.quality
    groups = group_segments_by_setpoint(fsegs, "temperature", q.setpoint_threshold_k)
    diags = []
    reps = []  # (key, raw_min, raw_max) for groups with at least one finite raw setpoint
    for key, segs in groups:
        raws = [t for s in segs
                if (t := s.setpoint.get("temperature")) is not None and np.isfinite(t)]
        if not raws:
            continue
        lo, hi = float(min(raws)), float(max(raws))
        reps.append((key, lo, hi))
        if len(raws) >= 2 and (hi - lo) > q.setpoint_unstable_k:
            diags.append(Diagnostic(
                kind="duplicate_setpoints", severity="warning",
                scope=f"field setpoint {key:g} K",
                message=f"unstable hold: {len(raws)} segments span {hi - lo:.3f} K "
                        f"(> {q.setpoint_unstable_k:g} K)",
                data={"setpoint": float(key), "spread": hi - lo, "n_segments": len(raws)}))
    for (k0, _lo0, hi0), (k1, lo1, _hi1) in zip(reps, reps[1:]):
        gap = lo1 - hi0
        if gap < q.setpoint_near_dup_k:
            diags.append(Diagnostic(
                kind="duplicate_setpoints", severity="warning",
                scope=f"field setpoints {k0:g}/{k1:g} K",
                message=f"near-duplicate setpoints: groups {k0:g} K and {k1:g} K are "
                        f"{gap:.3f} K apart (< {q.setpoint_near_dup_k:g} K) — likely one hold",
                data={"setpoints": [float(k0), float(k1)], "delta": float(gap)}))
    return diags


_BRIDGES = (1, 2, 3, 4)


def _hall_routing(df, cmap, segs, cfg):
    """Decide which channel (if any) is Hall-wired and should leave the bridge loop.
    Returns (channel|None, source, det) where source is "detected"|"override" and det is
    the raw detect_hall_channel result (kept so an override/detection disagreement is
    visible in the capability reason). Feature fully off -> (None, "", None) with
    detection not even run (byte-identical behavior)."""
    rcfg = getattr(cfg, "resistivity", None)
    if rcfg is None or not (rcfg.exclude_hall_channel or rcfg.hall_channel_override is not None):
        return None, "", None
    det = detect_hall_channel(df, cmap, segs)
    if rcfg.hall_channel_override is not None:
        return int(rcfg.hall_channel_override), "override", det
    if det is not None:
        return int(det[0]), "detected", det
    return None, "", det


def _routing_reason(ch, source, det):
    if source == "override":
        if det is None:
            note = "detection found no clear winner"
        elif det[0] == ch:
            note = f"detection agrees (odd-in-B fraction {det[1]:.2f})"
        else:
            note = f"detection picked Ch{det[0]} (odd-in-B fraction {det[1]:.2f})"
        return (f"Ch{ch} excluded from resistivity by user override ({note}) — "
                f"analyze it as Hall data"
                + cli_hint(f"cryosweep hall <file> --hall-channel {ch}"))
    return (f"Ch{ch} classified as Hall-wired (odd-in-B fraction {det[1]:.2f}) — "
            f"excluded from resistivity; analyze it as Hall data"
            + cli_hint(f"cryosweep hall <file> --hall-channel {ch}"))


#: |rho_column / (R*A/L) - 1| above this flags rho_column_geometry_mismatch: the user's
#: geometry, or the header's unit/geometry, is wrong. The instrument computes its column
#: from the SAME resistance (ratio constant to ~1e-12 on real files), so any honest
#: disagreement is a geometry/unit disagreement, never noise; 3 % leaves room for a
#: geometry typed to two significant figures.
RHO_CONSISTENCY_TOL = 0.03


def _column_rho(df, cmap, ch):
    """(rho_ohm_cm | None, why_not). The instrument resistivity column converted to Ohm*cm
    from the unit its header names; `why_not` says why it is unusable."""
    rty_key = f"resistivity_ch{ch}"
    if rty_key not in cmap.logical:
        return None, "no resistivity column"
    unit = cmap.unit.get(rty_key)
    factor = rho_factor(unit, UNIT_OHM_CM)
    if factor is None:
        return None, f"resistivity column unit '{unit}' is not recognised"
    col = pd.to_numeric(df[cmap.logical[rty_key]], errors="coerce").to_numpy(float) * factor
    if not _physical_mask(col).any():
        return None, "resistivity column is empty"
    return col, ""


def _bridge_rho_ex(df, cmap, cfg, ch):
    """Return (rho_ohm_cm | None, source, info) for bridge `ch`.

    Precedence (docs/physics-reference.md, "rho source"):
      1. complete USER geometry + a resistance column -> rho = R*A/L ("geometry"). The user's
         geometry wins over the instrument column because that column is R times the
         HEADER's geometry, which is often unset (1/1) and then scale-arbitrary.
      2. else the instrument resistivity column, in the unit its header names.
      3. else None -- the caller gates on `info["needs_geometry"]` when a resistance column
         carries data, naming the geometry flags. A geometry is never guessed.
    `info`: flags, the geometry echo, the column/geometry consistency ratio, and why the
    column was not usable."""
    res_key = f"resistance_ch{ch}"
    geom = cfg.geometry
    info = {"flags": [], "geometry": None, "consistency": None,
            "needs_geometry": False, "why_not": ""}
    col, why_not = _column_rho(df, cmap, ch)
    R = (pd.to_numeric(df[cmap.logical[res_key]], errors="coerce").to_numpy(float)
         if res_key in cmap.logical else None)
    a_over_l = geom.a_over_l_m()
    if a_over_l is not None and R is not None:
        rho_geo = R * a_over_l * 100.0            # rho[Ohm*m] = R*A/L; x100 -> Ohm*cm
        m = _physical_mask(rho_geo)
        if m.any():
            info["flags"].append("rho_from_resistance_and_geometry")
            info["geometry"] = geom.echo()
            if col is not None:
                both = m & _physical_mask(col)
                if both.any():
                    ratio = float(np.median(col[both] / rho_geo[both]))
                    info["consistency"] = ratio
                    if abs(ratio - 1.0) > RHO_CONSISTENCY_TOL:
                        info["flags"].append("rho_column_geometry_mismatch")
            return rho_geo, "geometry", info
    if col is not None:
        return col, "instrument_column", info
    info["why_not"] = why_not
    info["needs_geometry"] = R is not None and _physical_mask(R).any()
    return None, "", info


def _bridge_rho(df, cmap, cfg, ch):
    """(rho_ohm_cm | None, source) -- _bridge_rho_ex without the provenance info."""
    rho, source, _ = _bridge_rho_ex(df, cmap, cfg, ch)
    return rho, source


def _bridge_rho_std(df, cmap, ch):
    """(std_ohm_cm ndarray | None, rho_inst_ohm_cm ndarray | None) for channel ch.

    The std column rides the instrument's own resistivity scale, so it is paired with the
    INSTRUMENT resistivity column (same rho_factor() conversion as the rho path,
    each column by the unit its own header names).
    RRR is scale-invariant, so the relative sigmas from this self-consistent pair apply to
    the shipped RRR whichever rho_source (geometry / instrument_column) produced it."""
    std_key = f"rho_std_bridge{ch}" if f"rho_std_bridge{ch}" in cmap.logical else f"rho_std_ch{ch}"
    rty_key = f"resistivity_ch{ch}"
    if std_key not in cmap.logical or rty_key not in cmap.logical:
        return None, None
    f_std = rho_factor(cmap.unit.get(std_key), UNIT_OHM_CM)
    f_rho = rho_factor(cmap.unit.get(rty_key), UNIT_OHM_CM)
    if f_std is None or f_rho is None:
        return None, None
    std = pd.to_numeric(df[cmap.logical[std_key]], errors="coerce").to_numpy(float) * f_std
    rho = pd.to_numeric(df[cmap.logical[rty_key]], errors="coerce").to_numpy(float) * f_rho
    return std, rho


def _rrr_std_for_ramp(df, cmap, cfg, ch, T, idx, rrr):
    """sigma_RRR on the widest zero-field ramp rows, endpoint policy mirroring _rrr (spec §4).

    Pre-masks with resistivity's OWN _clean_mask so the shared helper's selection sees exactly
    the rows behind the shipped RRR endpoints; _endpoint (with cfg) is passed as the endpoint
    function so the k-nearest-median policy is _rrr's own."""
    if rrr is None:
        return None
    std, rho_inst = _bridge_rho_std(df, cmap, ch)
    if std is None:
        return None
    Ti, si, ri = np.asarray(T, float)[idx], std[idx], rho_inst[idx]
    m = _clean_mask(ri, cfg, T=Ti) & np.isfinite(Ti)
    if not m.any():
        return None
    return rrr_sigma(Ti[m], ri[m], si[m], rrr, _RRR_K,
                     lambda Tv, rv, lowest, k: _endpoint(Tv, rv, lowest, k, cfg))


def _build_t_curve(T, rho, seg, cfg=None) -> RhoTCurve:
    idx = seg.idx
    m = _clean_mask(rho[idx], cfg, T=T[idx]) & np.isfinite(T[idx])
    keep = idx[m]
    tc = detect_resistive_tc(T[keep], rho[keep]) if keep.size else None
    return RhoTCurve(held_field_oe=seg.setpoint.get("field"), direction=int(seg.direction),
                     n_points=int(keep.size), classification=_classify(T[keep], rho[keep], cfg),
                     temperature=T[keep].tolist(), rho=rho[keep].tolist(), **(tc or {}))


_SYM_DISABLED_REASON = ("branch-paired odd/even separation disabled by the user "
                        "(resistivity.mr_symmetrization = false / --no-mr-symmetrization): "
                        "the one-branch MR may contain odd Hall pickup")


def _symmetrize_group(H, rho, keep, cfg=None, t=None, T=None) -> FieldSymmetrization:
    """Branch-paired odd/even separation over ALL the group's cleaned readings in acquisition
    order (the pairing needs the virgin/down/return branches together, not the widest ramp).
    T: the temperatures, for the pre-loop rho(0) fallback's guard -- the loop's own
    temperature tolerance is the loop-instance one (hall.temp_interval)."""
    rcfg = getattr(cfg, "resistivity", None)
    if not getattr(rcfg, "mr_symmetrization", True):
        return FieldSymmetrization(
            applicable=False, flags=["disabled_by_user", "odd_not_removed"],
            reason=_SYM_DISABLED_REASON)
    b_sat = getattr(rcfg, "mr_drift_bmin_oe", DEFAULT_B_SAT_OE)
    ztol = getattr(rcfg, "mr_zero_field_tol_oe", DEFAULT_ZERO_TOL_OE)   # None = auto per loop
    base = getattr(rcfg, "mr_rho0_baseline", DEFAULT_RHO0_BASELINE)
    down = getattr(rcfg, "mr_rho0_down", DEFAULT_RHO0_DOWN)
    t_tol = getattr(getattr(cfg, "hall", None), "temp_interval", None)
    # the drift fit is clipped with the outlier rule's own k (quality.outlier_k)
    k_out = getattr(getattr(cfg, "quality", None), "outlier_k", DEFAULT_OUTLIER_K)
    order = np.sort(keep)
    return symmetrize_field_loop(H[order], rho[order], None if t is None else t[order],
                                 b_sat_oe=b_sat, zero_tol_oe=ztol, rho0_baseline=base,
                                 rho0_down=down, temp=None if T is None else T[order],
                                 temp_tol_k=t_tol, outlier_k=float(k_out))


def _build_h_curve_grouped(H, rho, group_segs, key, cfg=None, t=None,
                           instances=None, T=None) -> RhoHCurve:
    """One combined display loop per setpoint. Points = cleaned concatenation of the group's
    field segments (direction=0). MR%/rho0/etc. are computed on the WIDEST constituent ramp
    (largest field span = the full bidirectional sweep) so the numbers are byte-identical to
    the pre-grouping per-ramp value (owner decision: grouping is display-only, MR stays per-ramp).
    The branch-paired even part (pickup-free MR, measured rho(0)) is added alongside in
    `symmetrization`; it never overwrites the legacy fields.

    `instances` (the group's loop instances in time order, _field_loop_instances): when the
    setpoint was measured in more than one, the separation runs on the instance holding the
    widest ramp only -- the loop the legacy MR comes from -- instead of declining the whole
    group as repeated loops. Pairing branches of two series (another day, another mount) would
    mix them; one instance is one measurement."""
    idx = np.concatenate([s.idx for s in group_segs])
    m = _clean_mask(rho[idx], cfg) & np.isfinite(H[idx])
    keep = idx[m]
    rep = max(group_segs, key=lambda s: float(np.ptp(H[s.idx])) if s.idx.size else 0.0)
    rho0, mr, hmax, low = _mr_percent(H[rep.idx], rho[rep.idx], cfg)
    loop_index, n_loops, sym_keep = 0, 1, keep
    if instances and len(instances) > 1:
        n_loops = len(instances)
        loop_index = next(i for i, segs in enumerate(instances) if any(s is rep for s in segs))
        sidx = np.concatenate([s.idx for s in instances[loop_index]])
        sym_keep = sidx[_clean_mask(rho[sidx], cfg) & np.isfinite(H[sidx])]
    sym = _symmetrize_group(H, rho, sym_keep, cfg, t, T)
    if n_loops > 1:
        sym.flags = [*sym.flags, REPEAT_LOOP]
    contaminated = (sym.odd_significant if sym.applicable and mr is not None else None)
    curve = RhoHCurve(held_temp_k=float(key), direction=0,
                      n_points=int(keep.size), rho_zero_field=rho0,
                      mr_percent_at_max_field=mr, max_abs_field_oe=hmax, low_confidence=low,
                      field=H[keep].tolist(), rho=rho[keep].tolist(),
                      directions=sorted({int(s.direction) for s in group_segs}),
                      mr_odd_contaminated=contaminated, symmetrization=sym,
                      mr_loop_index=loop_index, n_loops_at_temperature=n_loops)
    rm = _clean_mask(rho[rep.idx], cfg) & np.isfinite(H[rep.idx])
    curve._raw_H, curve._raw_rho = H[rep.idx][rm], rho[rep.idx][rm]
    if curve._raw_H.size:
        curve._raw_side = float(np.sign(curve._raw_H[int(np.argmax(np.abs(curve._raw_H)))]))
    return curve


#: a loop whose reach is within this fraction below B_c is evaluated at its own reach (same
#: 5 % as the Hall fit_bmax_varies / fit_bmax_short rule); further short it is declined
MR_FIELD_REL_TOL = 0.05
#: setpoint jitter: a reading this fraction below b still counts as reaching b
_MR_JITTER = 1e-3


def _side_interp(F, Y, side, b):
    """Y at |B| = b on one field sign, linear in |B| over that side's readings; None when the
    side does not reach b (no extrapolation) or has no readings."""
    F = np.asarray(F, float); Y = np.asarray(Y, float)
    m = (np.sign(F) == side) & np.isfinite(F) & np.isfinite(Y)
    if int(m.sum()) < 1:
        return None
    a, y = np.abs(F[m]), Y[m]
    o = np.argsort(a, kind="stable")
    a, y = a[o], y[o]
    if a[-1] < b * (1 - _MR_JITTER):
        return None
    if a[0] > b:
        return None
    return float(np.interp(min(b, a[-1]), a, y))


def _even_reach(c):
    s = c.symmetrization
    if (s is None or not s.applicable or s.mr_percent_at_max_field is None
            or not s.max_abs_field_oe or not s.mr_percent):
        return None
    return float(s.max_abs_field_oe)


def _mr_basis(c):
    """(basis, reach_oe): the even part when the loop was separated, else the raw loop."""
    r = _even_reach(c)
    if r is not None:
        return "even", r
    if c.mr_percent_at_max_field is not None and c.max_abs_field_oe:
        return "raw", float(c.max_abs_field_oe)
    return None, None


def _no_hole(F, side, b):
    """False when |B| = b falls inside a hole of the genuine pairs on one side: between two
    consecutive genuine fields more than 1.5 local spacings apart (pairs declined as
    "return_gap" leave such holes) and not on a genuine field itself. The down(0) bracket
    rule: never interpolate across a hole."""
    from cryosweep_core.analyzers.field_symmetrization import _BRACKET_STEPS
    F = np.asarray(F, float)
    a = np.sort(np.abs(F[(np.sign(F) == side) & np.isfinite(F)]))
    if a.size < 3:
        return True
    j = int(np.searchsorted(a, b))
    if j <= 0 or j >= a.size:
        return True                                   # reach is _side_interp's business
    jit = _MR_JITTER * max(b, 1.0)
    if min(b - a[j - 1], a[j] - b) <= jit:
        return True
    d = np.diff(a)
    nb = np.concatenate([d[max(0, j - 4): j - 1], d[j: j + 3]])
    nb = nb[nb > jit]
    return not nb.size or (a[j] - a[j - 1]) <= _BRACKET_STEPS * float(np.median(nb)) + jit


def _mr_even_at(c, b):
    """Even MR at |B| = b from the genuine time-reversal pair(s) only (owner decision R9):
    main(s*b) with the RETURN at -s*b. Returns (value, pairing) or (None, None) when no
    genuine pair reaches b. A side whose mirror came from the virgin curve is never used."""
    s = c.symmetrization
    F = np.asarray(s.field, float)
    src = np.asarray(s.pair_source or [], dtype=object)
    if src.size != F.size:
        return None, None
    M = np.asarray(s.mr_percent, float)
    g = src == "return"
    vals = {sd: (_side_interp(F[g], M[g], sd, b) if _no_hole(F[g], sd, b) else None)
            for sd in (1.0, -1.0)}
    got = {sd: v for sd, v in vals.items() if v is not None}
    if not got:
        return None, None
    if len(got) == 2:
        return 0.5 * (got[1.0] + got[-1.0]), "both_pairs"
    return next(iter(got.values())), f"{s.main_branch or 'main'}+return"


def _mr_odd_at(c, b):
    s = c.symmetrization
    if s is None or not s.applicable or not s.rho_odd or not s.rho_zero_field:
        return None
    hi = _side_interp(s.field, s.rho_odd, 1.0, b)
    lo = _side_interp(s.field, s.rho_odd, -1.0, b)
    if hi is None or lo is None:
        return None
    return 100.0 * 0.5 * (hi - lo) / s.rho_zero_field


def _mr_raw_at(c, b):
    if c._raw_H is None or not c._raw_side or not c.rho_zero_field or c.rho_zero_field <= 0:
        return None
    v = _side_interp(c._raw_H, c._raw_rho, c._raw_side, b)
    return None if v is None else 100.0 * (v - c.rho_zero_field) / c.rho_zero_field


def _apply_common_field(bridges, cfg, warnings):
    """Evaluate every loop's MR at one field B_c (see ResistivityCfg.mr_field_T).
    Returns (B_c in tesla | None, source)."""
    curves = [c for b in bridges for c in b.rho_h_curves]
    bases = {id(c): _mr_basis(c) for c in curves}
    reaches = [r for (bs, r) in bases.values() if bs is not None]
    user = getattr(getattr(cfg, "resistivity", None), "mr_field_T", None)
    if user is not None and not (np.isfinite(user) and user > 0):
        warnings.append(f"resistivity.mr_field_T={user!r} is not a positive field; ignored "
                        "(the common field is the smallest |B|max among the loops)")
        user = None
    if not reaches:
        return None, ""
    bc = float(user) * OE_PER_T if user is not None else min(reaches)
    source = "config" if user is not None else "auto"
    short, no_pair = [], []
    for c in curves:
        basis, reach = bases[id(c)]
        if basis is None:
            continue
        c.mr_common_field_basis = basis
        if reach < bc * (1 - MR_FIELD_REL_TOL):
            c.mr_flags = [*c.mr_flags, "mr_field_short"]
            short.append(c.held_temp_k)
            continue
        b = min(bc, reach)
        if basis == "even":
            val, pairing = _mr_even_at(c, b)
            if val is None:
                c.mr_flags = [*c.mr_flags, "mr_no_time_reversal_pair"]
                no_pair.append(c.held_temp_k)
                continue
            c.mr_common_field_pairing = pairing
        else:
            val = _mr_raw_at(c, b)
        if val is None:
            c.mr_flags = [*c.mr_flags, "mr_field_short"]
            short.append(c.held_temp_k)
            continue
        c.mr_percent_at_common_field = float(val)
        s_ = c.symmetrization
        if basis == "even" and s_ is not None and s_.rho0_end0 and s_.rho_zero_field:
            c.mr_percent_at_common_field_end0 = float(
                ((1.0 + val / 100.0) * s_.rho_zero_field / s_.rho0_end0 - 1.0) * 100.0)
        if basis == "even" and s_ is not None and s_.rho0_uncorrected and s_.rho_zero_field:
            c.mr_percent_at_common_field_uncorrected = float(
                ((1.0 + val / 100.0) * s_.rho_zero_field / s_.rho0_uncorrected - 1.0) * 100.0)
        c.mr_common_field_T = b / OE_PER_T
        c.mr_raw_percent_at_common_field = _mr_raw_at(c, b)
        c.mr_odd_percent_at_common_field = _mr_odd_at(c, b) if basis == "even" else None
    if no_pair:
        temps = ", ".join("%.4g K" % t for t in no_pair if t is not None)
        warnings.append(f"MR at the common field |B| = {bc / OE_PER_T:.4g} T declined for "
                        f"{len(no_pair)} loop(s) with no time-reversal pair (main branch + "
                        f"return) reaching it ({temps}; flag mr_no_time_reversal_pair): a "
                        "virgin-paired even value is never used.")
    if short:
        temps = ", ".join("%.4g K" % t for t in short if t is not None)
        warnings.append(f"MR at the common field |B| = {bc / OE_PER_T:.4g} T declined for "
                        f"{len(short)} loop(s) that stop short of it ({temps}; flag "
                        f"mr_field_short): never extrapolated. mr_percent_at_max_field is "
                        f"still reported at each loop's own field.")
    return bc / OE_PER_T, source


def _field_loop_instances(df, cmap, cfg, T, H, fgroups) -> dict:
    """{group key: [[segments of one loop instance], ...] in time order} -- the field-sweep Hall
    analyzer's loop-instance rule (hall._loop_instances; temperature excursion tolerance
    hall.temp_interval, time gaps from stability.max_gap_s), applied to the resistivity
    setpoint groups so one rule decides what a "repeated loop" is for both probes."""
    withT = sorted(((s, key) for key, segs in fgroups for s in segs if s.idx.size),
                   key=lambda sk: int(sk[0].idx.min()))
    if not withT:
        return {}
    labels = [float(k) for _s, k in withT]
    out: dict = {}
    for lab, segs, _joined in _loop_instances(withT, labels, T, H, chunk_ids(df, cmap, cfg),
                                              cfg.hall.temp_interval):
        out.setdefault(lab, []).append(segs)
    return out


def _widest_zero_field_ramp(T, tsegs):
    zf = [s for s in tsegs if abs(s.setpoint.get("field") or 0.0) < _ZERO_FIELD_OE]
    if not zf:
        return None
    return max(zf, key=lambda s: float(np.ptp(T[s.idx])) if s.idx.size else 0.0)


def _time_seconds(df):
    """Acquisition time (s) from the QD `Time Stamp (sec)` column, or None. Read here rather
    than through canonicalize_columns: only the MR drift fit needs it."""
    for c in df.columns:
        if str(c).strip().lower() in ("time stamp (sec)", "time stamp (s)", "time (sec)"):
            t = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
            return t if np.isfinite(t).any() else None
    return None


def _power_law_window(cfg, warnings):
    """The user's (lo, hi) power-law window from cfg.resistivity, or None (automatic).

    A bound that is not finite and positive, or lo >= the top, is ignored with a warning
    naming the keys (a typo must not silently fit nothing)."""
    rcfg = getattr(cfg, "resistivity", None)
    lo = getattr(rcfg, "power_law_fit_min_k", None)
    hi = getattr(rcfg, "power_law_fit_max_k", None)
    if lo is None and hi is None:
        return None
    top = hi if hi is not None else _LOWT_MAX_K
    if (any(v is not None and not (np.isfinite(v) and v > 0) for v in (lo, hi))
            or (lo is not None and lo >= top)):
        warnings.append(f"resistivity.power_law_fit_min_k={lo!r}, "
                        f"resistivity.power_law_fit_max_k={hi!r} is not a valid temperature "
                        f"window; ignored (the power law uses the automatic window, "
                        f"T <= {_LOWT_MAX_K:g} K)")
        return None
    return (lo, hi)


def _bridge_result(df, cmap, cfg, ch, T, H, tsegs, fgroups, needs_geometry=None, t=None,
                   instances=None, pl_window=None, notes=None):
    rho, source, info = _bridge_rho_ex(df, cmap, cfg, ch)
    if rho is None:
        if info["needs_geometry"] and needs_geometry is not None:
            needs_geometry.append((ch, info["why_not"]))
        return None
    t_curves = [_build_t_curve(T, rho, s, cfg) for s in tsegs]
    t_curves = [c for c in t_curves if c.n_points >= 2]
    h_curves = [_build_h_curve_grouped(H, rho, segs, key, cfg, t, (instances or {}).get(float(key)),
                                       T)
                for key, segs in fgroups]
    h_curves = [c for c in h_curves if c.n_points >= 3]
    br = BridgeResult(channel=ch, rho_source=source, rho_t_curves=t_curves, rho_h_curves=h_curves,
                      rho_flags=info["flags"], geometry=info["geometry"],
                      rho_column_consistency=info["consistency"])
    ramp = _widest_zero_field_ramp(T, tsegs)
    if ramp is not None:
        idx = ramp.idx
        _mr = _clean_mask(rho[idx], cfg, T=T[idx]) & np.isfinite(T[idx])
        _tc_r = detect_resistive_tc(T[idx][_mr], rho[idx][_mr]) if _mr.any() else None
        t_floor = _rrr_t_floor(_tc_r)
        sub = idx if t_floor is None else idx[T[idx] >= t_floor]
        ratio, t_hi, t_lo = _rrr(T[sub], rho[sub], cfg=cfg)
        full_span = (_mr.any() and float(np.min(T[idx][_mr])) <= _RRR_T_LOW_MAX_K
                     and float(np.max(T[idx][_mr])) >= _RRR_T_HIGH_MIN_K)
        if ratio is not None and full_span:
            br.rrr, br.rrr_t_high, br.rrr_t_low = ratio, t_hi, t_lo
            br.rrr_basis = "lowest_t" if t_floor is None else "normal_state_above_tc"
            br.rrr_std = _rrr_std_for_ramp(df, cmap, cfg, ch, T, sub, ratio)
        elif ratio is not None:
            br.rrr_declined = "partial_ramp"
            br.rho_ratio, br.rho_ratio_t_high, br.rho_ratio_t_low = ratio, t_hi, t_lo
        br.classification = _classify(T[idx], rho[idx], cfg)
        # low-T fits on the physical low-T portion of the zero-field ramp
        # user window (resistivity.power_law_fit_min_k/max_k), else the automatic <= 30 K
        w_lo, w_hi = pl_window if pl_window is not None else (None, None)
        top_k = w_hi if w_hi is not None else _LOWT_MAX_K
        m = _clean_mask(rho[idx], cfg, T=T[idx]) & np.isfinite(T[idx]) & (T[idx] > 0) & (T[idx] <= top_k)
        if w_lo is not None:
            m = m & (T[idx] >= w_lo)
        # SC gate (owner-approved, same rule as the outlier exemption): these fits describe
        # the METALLIC normal state, and below a detected transition the ramp is
        # superconducting - fitting rho0 + A*T^n through the drop yields a meaningless
        # exponent (measured: n = 0.83 at r2 = 0.54 on the SC example, neither Fermi-liquid
        # nor phonon). Fit the normal state (T >= tc_onset_k) only; no transition -> unchanged.
        _mfull = _clean_mask(rho[idx], cfg, T=T[idx]) & np.isfinite(T[idx])
        _tc_ramp = detect_resistive_tc(T[idx][_mfull], rho[idx][_mfull]) if _mfull.any() else None
        _onset = (_tc_ramp or {}).get("tc_onset_k")
        if _onset is not None:
            m = m & (T[idx] >= _onset)
        Tk, Rk = T[idx][m], rho[idx][m]
        if Tk.size >= 2 and np.ptp(Tk) > 0:
            try:
                br.low_t_linear = LinearFitModel().fit(Tk, Rk)
            except ValueError:
                pass
        if (pl_window is not None and notes is not None and br.classification == "metallic"
                and Tk.size < 4):
            notes.append(f"ch{ch}: the power-law window resistivity.power_law_fit_min_k="
                         f"{w_lo!r} .. power_law_fit_max_k={w_hi!r} leaves {int(Tk.size)} "
                         f"point(s) (4 needed): no power-law fit; widen the window")
        if br.classification == "metallic" and Tk.size >= 4:
            try:
                # Tk is already masked to <= _LOWT_MAX_K (30 K), so the ladder's primary
                # (30 K) rung reproduces the pre-ladder shipped fit exactly (U1).
                # Ladder rungs must span the window ACTUALLY fitted. The fixed 10/15/20/30 K
                # cutoffs are measured from 0, so when a transition gates the window from below
                # (onset 8.8 K on the SC example) three of the four rungs land inside a 1-11 K
                # stub and pin at the search bound - the ladder then reports a spread of 0.118
                # for an exponent that truly runs 0.5->0.99. Relative rungs only when gated, so
                # every ungated curve keeps the absolute cutoffs byte-identically.
                # A user window: the ladder runs INSIDE it, rungs relative to the points
                # actually fitted, the top rung = the window's top (the primary fit).
                rungs = _RHO_LADDER_RUNGS
                if (_onset is not None or pl_window is not None) and Tk.size:
                    lo, hi = float(Tk.min()), float(Tk.max())
                    if hi > lo:
                        rungs = tuple(lo + f * (hi - lo)
                                      for f in (0.25, 0.5, 0.75)) + (top_k,)
                pl, pl_ladder, pl_spread = fit_rho_powerlaw_ladder(Tk, Rk, rungs=rungs,
                                                                   primary=top_k)
                br.power_law = pl
                br.power_law_ladder = pl_ladder or None
                br.power_law_n_spread = pl_spread
                if not (set(pl.quality_flags) & NO_FIT_LINE_FLAGS):
                    br.residual_rho = pl.params["rho0"]   # only report a resolved residual
            except (ValueError, RuntimeError):
                pass
            try:
                br.rho_t2_linear = RhoT2FermiLiquidModel().fit(Tk, Rk)
            except ValueError:
                pass
        if br.classification == "insulating":
            # Activated transport is a WHOLE-WINDOW statement (no 30 K cap: the exponential
            # regime is the high-T side); fit the full physical zero-field ramp.
            mi = (_clean_mask(rho[idx], cfg, T=T[idx]) & np.isfinite(T[idx])
                  & (T[idx] > 0))
            Ti, Ri = T[idx][mi], rho[idx][mi]
            if Ti.size >= 4 and np.ptp(Ti) > 0:
                try:
                    fit, ladder, spread, alts = fit_arrhenius_ladder(Ti, Ri)
                    br.arrhenius = fit
                    br.arrhenius_ladder = ladder or None
                    br.arrhenius_ea_spread_mev = spread
                    br.arrhenius_alt_models = alts
                except (ValueError, RuntimeError):
                    pass
    return br


_ARRHENIUS_DECLINE_TEXT = {
    "insufficient_rho_span": ("under one e-fold of rho change in the window (an exponential "
                              "is indistinguishable from a straight line there)"),
    "ea_unresolved": "sigma swamps E_a (slope not resolved by this window)",
}


def _activated_transport_cap(bridges, has_insulating) -> Capability:
    fits = [b.arrhenius for b in bridges if b.arrhenius is not None]
    clean = [f for f in fits if not (set(f.quality_flags) & ARRHENIUS_DECLINE_FLAGS)]
    if clean:
        return Capability(
            name="activated_transport", applicable=True,
            reason=("Arrhenius E_a reported as measured; E_g = 2*E_a only under the "
                    "intrinsic-conduction assumption (extrinsic factor is 1) - transport "
                    "alone cannot tell the regimes apart"))
    if fits:
        why = "; ".join(sorted({_ARRHENIUS_DECLINE_TEXT.get(fl, fl)
                                for f in fits
                                for fl in set(f.quality_flags) & ARRHENIUS_DECLINE_FLAGS}))
        return Capability(name="activated_transport", applicable=False,
                          reason=f"insulating rho(T) but the Arrhenius fit declined: {why}")
    return Capability(name="activated_transport", applicable=False,
                      reason=("insulating rho(T) detected but no fittable zero-field ramp"
                              if has_insulating
                              else "not applicable: no insulating rho(T) segment"))


def _capabilities(bridges, tsegs, fsegs) -> list[Capability]:
    has_zero_field_ramp = any(b.rrr is not None for b in bridges)
    partial = [b for b in bridges if b.rrr is None and b.rrr_declined == "partial_ramp"]
    has_field_loop = len(fsegs) > 0
    has_metallic = any(b.classification == "metallic" for b in bridges)
    has_insulating = any(c.classification == "insulating"
                         for b in bridges for c in b.rho_t_curves)
    # Closed O7: window_sensitive is an honesty annotation, not a fit failure — without the
    # carve-out the flag would flip power_law_fit to non-applicable on all three real files.
    has_clean_powerlaw = any(
        b.power_law and not (set(b.power_law.quality_flags) - _HONESTY_FLAGS)
        for b in bridges)
    has_tc = any(c.tc_mid_k is not None for b in bridges for c in b.rho_t_curves)
    caps = [
        Capability(name="curve_separation", applicable=True,
                   reason=f"{len(tsegs)} temperature sweeps + {len(fsegs)} field sweeps"),
        Capability(name="RRR", applicable=has_zero_field_ramp,
                   reason=("zero-field temperature ramp present" if has_zero_field_ramp
                           else (f"partial zero-field ramp ({partial[0].rho_ratio_t_low:.3g}-"
                                 f"{partial[0].rho_ratio_t_high:.3g} K) does not reach "
                                 f"<= {_RRR_T_LOW_MAX_K:g} K and >= {_RRR_T_HIGH_MIN_K:g} K; "
                                 "the endpoint ratio is reported as rho_ratio")
                           if partial else "no wide zero-field temperature ramp")),
        Capability(name="magnetoresistance", applicable=has_field_loop,
                   reason="field sweep(s) present" if has_field_loop else "no field sweep present"),
        Capability(name="power_law_fit", applicable=has_clean_powerlaw,
                   reason=("clean metallic low-T power-law fit obtained" if has_clean_powerlaw
                           else "metallic ramp present but residual rho0 unresolved (low-T window too high)"
                           if has_metallic
                           else "no metallic ramp (rho falls with T)")),
        Capability(name="linear_fit", applicable=len(tsegs) > 0,
                   reason="temperature ramp present" if tsegs else "no temperature ramp"),
        # recognized-but-not-yet-implemented analyses: report data applicability + reason
        _activated_transport_cap(bridges, has_insulating),
        Capability(name="superconducting_transition", applicable=has_tc,
                   reason=("resistive drop detected" if has_tc
                           else "no resistive drop")),
        _symmetrization_cap(bridges),
    ]
    return caps


def _symmetrization_cap(bridges) -> Capability:
    """Branch-paired odd/even separation of the field loops (pickup-free MR)."""
    syms = [c.symmetrization for b in bridges for c in b.rho_h_curves
            if c.symmetrization is not None]
    if not syms:
        return Capability(name="mr_field_symmetrization", applicable=False,
                          reason="no field loop")
    if all("disabled_by_user" in s.flags for s in syms):
        return Capability(name="mr_field_symmetrization", applicable=False,
                          reason=_SYM_DISABLED_REASON)
    done = [s for s in syms if s.applicable]
    declined = sorted({s.reason for s in syms if not s.applicable})
    if not done:
        return Capability(name="mr_field_symmetrization", applicable=False,
                          reason="odd part (Hall pickup) not removed: " + "; ".join(declined))
    n_odd = sum(1 for s in done if s.odd_significant)
    n_interp = sum(1 for s in done if s.rho_zero_field_source == "interpolated")
    n_nodrift = sum(1 for s in done if "drift_not_estimable" in s.flags)
    parts = [f"branch-paired even part on {len(done)} of {len(syms)} loops "
             f"(symmetrization.mr_percent_at_max_field)",
             f"odd part resolved on {n_odd} - their legacy one-branch MR is flagged "
             f"mr_odd_contaminated"]
    if n_interp:
        parts.append(f"rho(0) interpolated on {n_interp} (no 0 T reading on both branches)")
    if n_nodrift:
        parts.append(f"drift not estimable on {n_nodrift}")
    if declined:
        parts.append("not separated: " + "; ".join(declined))
    return Capability(name="mr_field_symmetrization", applicable=True, reason="; ".join(parts))


def _header_geometry_unset(header, ch: int) -> bool:
    """Spec §11: `SampleN Cross Section = 1` / `Length = 1` (or absent) means the user did
    not change the geometry settings in the PPMS software — UNSET data, not a malformed
    file. With unity geometry the instrument's resistivity column is resistance times an
    arbitrary factor."""
    info = getattr(header, "info", None) or {}

    def _unset(v):
        if v is None:
            return True
        try:
            return float(str(v)) == 1.0
        except (TypeError, ValueError):
            return True
    return (_unset(info.get(f"Sample{ch} Cross Section"))
            and _unset(info.get(f"Sample{ch} Length")))


def _geometry_unset_warnings(bridges, header) -> list[str]:
    """One §11 warning per instrument-column bridge whose header geometry is unset.
    Always-on, purely additive — nothing already reported changes in value. States what the
    arbitrary scale does and does not touch, and names the app's own remedy."""
    warns = []
    for b in bridges:
        if b.rho_source == "instrument_column" and _header_geometry_unset(header, b.channel):
            warns.append(
                f"ch{b.channel}: ρ scale is arbitrary — the file's resistivity column was "
                "computed with unset instrument geometry (Cross Section = Length = 1) and no "
                "sample geometry was supplied. Ratios are unaffected (RRR, MR%); absolute ρ "
                "and the power-law residual ρ₀ are scale-arbitrary. Supply the sample "
                "width, thickness and length to recompute ρ from geometry."
                + cli_hint("--width-mm W --thickness-mm T --length-mm L"))
    return warns


def _withhold_declined_power_law(data: dict) -> dict:
    """Decline rather than fabricate, in the JSON too (2026-11-14 review D1): a power law
    flagged n_at_bound / n_unresolved publishes null params and sigma; the numbers behind
    the refusal move to power_law.withheld, the Hall `withheld` pattern."""
    for b in data.get("bridges", []):
        pl = b.get("power_law")
        if pl and set(pl.get("quality_flags") or []) & POWER_LAW_DECLINE_FLAGS:
            pl["withheld"] = {"params": dict(pl.get("params") or {}),
                              "sigma": dict(pl.get("sigma") or {})}
            pl["params"] = {k: None for k in (pl.get("params") or {})}
            pl["sigma"] = {k: None for k in (pl.get("sigma") or {})}
    return data


_GEOMETRY_FLAGS = "--area-mm2 (or --width-mm and --thickness-mm) and --length-mm"
_GEOMETRY_EXAMPLE = "--area-mm2 0.25 --length-mm 1.5"


def _geometry_gate(needs_geometry) -> Gate:
    what = "; ".join(f"ch{ch}: {why}" for ch, why in needs_geometry)
    return Gate(need="sample_geometry",
                reason=(f"no usable resistivity column ({what}); rho = R*A/L from the "
                        f"resistance column needs the sample cross-section A and the "
                        f"voltage-contact distance L"),
                remedy={"flag": _GEOMETRY_FLAGS, "example": _GEOMETRY_EXAMPLE})


def _skipped_bridge_warnings(needs_geometry, bridges) -> list[str]:
    """A bridge left out for want of geometry, while others were analysed, must be said."""
    if not bridges:
        return []
    return [f"ch{ch}: not analysed — {why}; supply {_GEOMETRY_FLAGS} to compute rho = R*A/L "
            f"from its resistance column" for ch, why in needs_geometry]


def _geometry_consistency_warnings(bridges) -> list[str]:
    warns = []
    for b in bridges:
        if "rho_column_geometry_mismatch" in b.rho_flags:
            warns.append(
                f"ch{b.channel}: the instrument resistivity column is "
                f"{b.rho_column_consistency:.3g}× ρ = R·A/L from the supplied geometry "
                f"(tolerance ±{RHO_CONSISTENCY_TOL:.0%}). ρ is reported from the supplied "
                f"geometry; check it, and the header's SampleN Cross Section/Length/Units.")
    return warns


class ResistivityAnalyzer:
    probe = "resistivity"
    needs = (Need("sample_width_mm", scope="sample", required=False),
             Need("sample_thickness_mm", scope="sample", required=False),
             Need("sample_length_mm", scope="sample", required=False))

    def analyze(self, rawtable, cfg) -> Result:
        df, cmap = canonicalize_columns(rawtable.df, rawtable.header)
        header = rawtable.header
        prov = Provenance(file=getattr(rawtable, "path", None) or header.title or "",
                          sha256=_sha256(getattr(rawtable, "path", None)),
                          app_version=header.app_version, config=cfg.model_dump(mode="json"))
        T = pd.to_numeric(df[cmap.logical["temperature"]], errors="coerce").to_numpy(float) \
            if "temperature" in cmap.logical else None
        H = pd.to_numeric(df[cmap.logical["field"]], errors="coerce").to_numpy(float) \
            if "field" in cmap.logical else None
        if T is None:
            return Result(status="error", errors=["resistivity needs a temperature column"],
                          data={"probe": "resistivity"}, provenance=prov)
        if H is None:
            # Bare zero-field rho(T) export (no Field column): treat as H=0 so the single
            # ramp yields rho(T)/RRR; no field loops -> magnetoresistance reports inapplicable.
            H = np.zeros(len(df), float)
        segs = segment_sweeps(df, cmap, cfg)
        tsegs = [s for s in segs if s.swept.name == "temperature"]
        fsegs = [s for s in segs if s.swept.name == "field"]
        fgroups = group_segments_by_setpoint(fsegs, "temperature", cfg.quality.setpoint_threshold_k)
        bridges = []
        needs_geometry: list = []        # (ch, why the column was unusable) with R data present
        t_s = _time_seconds(df)
        instances = _field_loop_instances(df, cmap, cfg, T, H, fgroups)
        notes: list[str] = []
        pl_window = _power_law_window(cfg, notes)
        for ch in _BRIDGES:
            br = _bridge_result(df, cmap, cfg, ch, T, H, tsegs, fgroups, needs_geometry, t_s,
                                instances, pl_window, notes)
            if br is not None:
                bridges.append(br)
        if not bridges and needs_geometry:
            # A measured resistance without a usable resistivity column is a missing USER
            # INPUT (the geometry), not a broken file: gate with the remedy, never guess A/L.
            return Result(status="gated", confidence=0.0, data={"probe": "resistivity"},
                          gate=[_geometry_gate(needs_geometry)], provenance=prov)
        if not bridges:
            return Result(status="error", errors=["no populated resistivity bridge found"],
                          data={"probe": "resistivity"}, provenance=prov)
        # Hall-channel routing: a clear odd-in-B winner (or user override) is Hall-wired,
        # not longitudinal — route it out of resistivity. Never leaves zero bridges.
        excl_ch, excl_src, det = _hall_routing(df, cmap, segs, cfg)
        excluded_channel, excluded_source, routing_cap = None, "", None
        if excl_ch is not None and any(b.channel == excl_ch for b in bridges):
            kept = [b for b in bridges if b.channel != excl_ch]
            reason = _routing_reason(excl_ch, excl_src, det)
            if kept:
                bridges = kept
                excluded_channel, excluded_source = excl_ch, excl_src
                routing_cap = Capability(name="hall_channel_excluded", applicable=True,
                                         reason=reason)
            else:
                routing_cap = Capability(
                    name="hall_channel_excluded", applicable=False,
                    reason=f"Ch{excl_ch} scores as Hall-wired but is the only populated "
                           f"bridge — kept in resistivity (exclusion would leave no bridges)")
        mr_bc, mr_bc_src = _apply_common_field(bridges, cfg, notes)
        sources = {b.rho_source for b in bridges}
        top_source = next(iter(sources)) if len(sources) == 1 else "mixed"
        caps = _capabilities(bridges, tsegs, fsegs)
        if routing_cap is not None:
            caps.append(routing_cap)
        rdata = ResistivityData(probe="resistivity", rho_source=top_source,
                                bridges=bridges, capabilities=caps,
                                excluded_hall_channel=excluded_channel,
                                excluded_hall_source=excluded_source,
                                mr_common_field_T=mr_bc, mr_common_field_source=mr_bc_src)
        # confidence: only CLEAN power-law fits (no quality flags) count; otherwise fall
        # back to RRR presence. A marginal/unresolved fit must not inflate confidence.
        clean_r2s = [b.power_law.r2 for b in bridges
                     if b.power_law and b.power_law.r2 is not None
                     and not (set(b.power_law.quality_flags) - _HONESTY_FLAGS)]
        # Q17a / D11b: without a clean fit the confidence is a SET value (0.7 with an RRR or
        # rho ratio, 0.4 with neither), labelled `fixed_prior` and named when it binds.
        parts = {"detector": 1.0, "segmentation": 1.0,
                 "fit": (float(np.mean(clean_r2s)) if clean_r2s else None)}
        if clean_r2s:
            conf, prior_why = float(np.mean(clean_r2s)), ""
        elif any(b.rrr is not None or b.rho_ratio is not None for b in bridges):
            conf, prior_why = 0.7, "no clean power-law fit; an RRR or rho ratio is present"
            parts[FIXED_PRIOR] = conf
        else:
            conf, prior_why = 0.4, "no clean power-law fit and no RRR or rho ratio"
            parts[FIXED_PRIOR] = conf
        diags = (_outlier_diagnostics(bridges, cfg.quality.outlier_k)
                 + _duplicate_setpoint_diagnostics(fsegs, cfg))
        status, why = status_from_confidence(conf, cfg.confidence_min, parts, prior_why)
        return Result(status=status, confidence=conf,
                      confidence_parts=parts,
                      data=_withhold_declined_power_law(rdata.model_dump(mode="json")),
                      provenance=prov,
                      warnings=(_geometry_unset_warnings(bridges, header)
                                + _geometry_consistency_warnings(bridges)
                                + _skipped_bridge_warnings(needs_geometry, bridges)
                                + notes + why),
                      diagnostics=diags)
