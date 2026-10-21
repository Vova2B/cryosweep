"""hall_tempdep.py — result models + fixed-field interpolation helper for SP-7 temp-dep Hall.

Responsibility: Pydantic result models (Capability, HallTDepPoint, HallTDepStage,
DualMethodPoint, InterpCurve, HallTempDepData) and the pure helper
_interp_fixed_field_curves that groups temperature-ramp segments by held field and
interpolates each onto a common T grid masked to its native range.

The reconstruction core and HallTempDepAnalyzer come in Tasks 5/6.
"""
from __future__ import annotations
import hashlib, math, pathlib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from cryosweep_core.detect.sweeps import segment_sweeps
from cryosweep_core.analyzers.hall import (_carrier_n, _mobility,
                                      _long_rho_xx, rho_xx_provenance, field_sweep_points,
                                      _mobility_gap_reason, _RHO_XX_NO_ZERO_FIELD,
                                      WithheldDerived, decline_unresolved, is_resolved,
                                      hall_confidence, degenerate_residual_sigma,
                                      published_r2s, fit_quality_unavailable_warning,
                                      FIT_QUALITY_UNAVAILABLE, annotate_carrier_uncertainty,
                                      sign_confidence_warning, same_bridge_warning)
from cryosweep_core.fitting.transport import LinearFitModel
from cryosweep_core.result import Result, Provenance, Gate
from cryosweep_core.registry import Need
from cryosweep_core.io.loader import load_dat
from cryosweep_core.io.columns import canonicalize_columns
from cryosweep_core.grouping import cluster_field_setpoints
from cryosweep_core.analyzers.hall_sigma import (row_sigma_R, slope_sigma_ols,
                                                 skip_row_warning, resolve_skip_rows,
                                                 auto_skip_warning)

from cryosweep_core.units import OE_PER_T as _OE_PER_T   # single-sourced


# ---- typed result models ---------------------------------------------------

class Capability(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str
    applicable: bool
    reason: str = ""


class HallTDepPoint(BaseModel):
    """One temperature point in the temp-dep Hall reconstruction."""
    model_config = ConfigDict(extra="ignore")
    temperature: float
    field_count: int = 0
    antisym_points: int = 0
    slope_pos_ohm_per_T: float | None = None
    slope_neg_ohm_per_T: float | None = None
    slope_ohm_per_T: float | None = None
    r2: float | None = None
    R_H: float | None = None              # m^3/C
    carrier_n: float | None = None        # 1/m^3
    carrier_type: str | None = None
    rho_xx: float | None = None           # Ohm*m
    sigma: float | None = None            # S/m
    mobility: float | None = None         # m^2/(V*s)
    current_density_J: float | None = None  # A/m^2 (optional)
    antisymmetrized: bool = False
    low_confidence: bool = False
    # Sub-feature B (append-only): 2-point zero-subtracted R_H fallback provenance
    r_h_method: str | None = None          # "antisym" | "2point" | None
    slope_2point_ohm_per_T: float | None = None
    # --- 2026-08-10 uncertainty-honesty additive fields (spec §2.2, closed O4; declared
    # LAST: append-only JSON key order). NB `sigma` above is CONDUCTIVITY in S/m (U5) —
    # uncertainty fields never reuse that name. ---
    # Residual (fit-quality) sigma — None unless >= 3 antisym points (zero-DOF: U4)
    slope_sigma_ohm_per_T: float | None = None
    r_h_sigma: float | None = None
    # LINEARIZED symmetric propagation, n * sigma/|R_H|: valid only for sigma/|R_H| << 1.
    # n is a reciprocal, so the true +-1 sigma excursion is asymmetric and the upper side
    # exceeds this by 1/(1 - rel^2) -- see carrier_n_ci_low/high below for the exact one.
    carrier_n_sigma: float | None = None
    mobility_sigma: float | None = None
    # Instrument repeat-noise sigma (closed O4) — a WEAKER, DIFFERENT claim than the
    # residual sigma above: propagated from the file's Bridge N Std. Dev. column, it
    # measures instrument noise, NOT fit quality. The _instrument suffix is load-bearing.
    slope_sigma_instrument_ohm_per_T: float | None = None
    r_h_sigma_instrument: float | None = None
    carrier_n_sigma_instrument: float | None = None
    mobility_sigma_instrument: float | None = None
    sigma_zero_dof: bool = False
    # --- KNOWN-ISSUES 21 (2026-09-05, appended last: append-only JSON key order) ---
    # Instrument-REPORTED excitation current at this T (median of the hall channel's
    # rows within +-temp_interval/2). What the instrument reports need not equal the
    # requested drive. current_density_J above becomes I/(w*t) when sample width AND
    # thickness are both supplied; otherwise it stays None (gated, never guessed).
    excitation_uA: float | None = None
    # 2026-09-10 (spec Sec 4.1, append-only): decline reasons for the derived quantities, and
    # what was withheld. Mirrors HallTempPoint; ["r_h_unresolved"] means sigma >= |R_H|.
    derived_flags: list[str] = []
    withheld: WithheldDerived | None = None
    # Carried over from Task 1: the field rho_xx came from, the temp-dep counterpart of
    # HallTempPoint.rho_xx_field_oe. Task 1 could not add it here because this model had no
    # per-point decline vocabulary; it does now.
    rho_xx_field_oe: float | None = None
    # 2026-09-14 (append-only): the antisym fit's residual sigma was float noise from a
    # zero-residual fit (relative sigma < hall.SIGMA_REL_FLOOR) or non-finite, and was set
    # to None with this as the reason. DISTINCT from sigma_zero_dof (< 3 antisym points):
    # here the fit had residual DOF to spare and the residuals still vanished. Same field,
    # same meaning as HallTempPoint.sigma_degenerate.
    sigma_degenerate: bool = False
    # 2026-09-14 (append-only): a sign claim and a reciprocal are not a symmetric error
    # bar. carrier_sign_confidence = Phi(|R_H|/sigma), the normal CDF -- the probability
    # the published carrier SIGN is right; published wherever carrier_type is, so the type
    # is never again a bare unqualified string. carrier_n_ci_low/high are the EXACT
    # +-1 sigma transform of n = 1/(e|R_H|): 1/(e(|R_H| +- sigma)) -- a transform, not a
    # propagation; the linearized carrier_n_sigma above is valid only for sigma/|R_H| << 1
    # (see annotate_carrier_uncertainty). All three use the SAME sigma the decline judges
    # by (resolved_sigma), and are None on a declined point.
    carrier_sign_confidence: float | None = None
    carrier_n_ci_low: float | None = None            # 1/m^3
    carrier_n_ci_high: float | None = None           # 1/m^3


class HallTDepStage(BaseModel):
    """Intermediate stage data at one temperature (for diagnostics / plotting)."""
    model_config = ConfigDict(extra="ignore")
    temperature: float
    fields_T: list[float] = []
    R_raw: list[float] = []
    R_zero_sub: list[float] = []
    R_asym: list[float] = []
    fit_slope: float | None = None
    fit_intercept: float | None = None


class DualMethodPoint(BaseModel):
    """Combined result at one temperature from both the field-sweep and temp-dep methods."""
    model_config = ConfigDict(extra="ignore")
    temperature: float
    R_H_tempdep: float | None = None
    R_H_fieldsweep: float | None = None
    R_H_combined: float | None = None
    n_combined: float | None = None


class InterpCurve(BaseModel):
    """Interpolated R(T) curve at one fixed field, on the common temperature grid."""
    model_config = ConfigDict(extra="ignore")
    field_oe: float
    temperature: list[float] = []
    R: list[float] = []                   # interpolated transverse resistance (Ohm)


class HallTempDepData(BaseModel):
    """Top-level result container for temp-dep Hall analysis."""
    model_config = ConfigDict(extra="ignore")
    probe: str = "hall_tdep"
    hall_channel: int | None = None
    thickness_m: float | None = None
    geometry_sign: int = 1
    temp_interval: float = 1.0
    longitudinal_source: str | None = None
    points: list[HallTDepPoint] = []
    stages: list[HallTDepStage] = []
    interp_curves: list[InterpCurve] = []
    dual_method: list[DualMethodPoint] = []
    capabilities: list[Capability] = []
    sample_width_m: float | None = None     # provenance of J = I/(w*t); None -> J gated off
    # 2026-09-10 (task 4b, append-only): how many leading rows HallCfg.skip_rows dropped
    # before this analysis ran. Same field as HallData.skipped_rows -- one flag, one
    # meaning, across both Hall analyzers.
    skipped_rows: int = 0
    # 2026-09-14 (append-only): result-level machine-readable flags, same field and meaning
    # as HallData.flags (e.g. fit_quality_unavailable).
    flags: list[str] = []
    # 0.8.0-dev (append-only): same fields and meaning as HallData.rho_xx_source /
    # rho_xx_geometry -- one rho_xx rule across both Hall analyzers.
    rho_xx_source: str | None = None
    rho_xx_geometry: dict | None = None


#: Result-level flag: every published carrier density came from the 2point fallback.
TWO_POINT_ONLY_PUBLISHED = "two_point_only_published"


# ---- pure helpers ----------------------------------------------------------

def _sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()[:16] if path else ""


def _interp_fixed_field_curves(
    df, cmap, cfg, hall_channel: int, temp_interval: float
) -> dict[float, tuple[np.ndarray, np.ndarray]]:
    """Map held_field_oe -> (T_grid, R_grid) for each fixed-field temperature ramp.

    Each curve is masked to its native [T_min, T_max] — no extrapolation.
    Duplicate T values within a field group are collapsed by mean before interpolation
    so that np.interp receives a monotone grid.

    Uses segment_sweeps to identify temperature-swept segments and reads the held-field
    setpoint from the segment metadata — the same production path on real files. Fields
    whose ramp is shorter than the stability window are not resolved by the segmenter and
    are simply absent from the result (the reconstruction's sparsity guard handles this).

    Parameters
    ----------
    df          : DataFrame from canonicalize_columns
    cmap        : ColumnMap from canonicalize_columns
    cfg         : RunConfig (passed to segment_sweeps)
    hall_channel: bridge number carrying the transverse (Hall) signal
    temp_interval: spacing (K) for the common temperature grid

    Returns
    -------
    dict mapping float(field_oe) -> (T_grid, R_grid), both 1-D arrays of equal length >= 2.
    Fields with fewer than 2 usable points are omitted.
    """
    T = pd.to_numeric(df[cmap.logical["temperature"]], errors="coerce").to_numpy(float)
    R = pd.to_numeric(df[cmap.logical[f"resistance_ch{hall_channel}"]], errors="coerce").to_numpy(float)

    # Segmenter-based grouping: each fixed-field temperature ramp surfaces as a
    # temperature-swept segment carrying its held-field setpoint.
    tsegs = [s for s in segment_sweeps(df, cmap, cfg) if s.swept.name == "temperature"]
    # #19 (2026-09-02): held fields are clustered across segments, not round()-binned —
    # two ramps of the same physical field whose medians straddle an integer edge (e.g.
    # 40000.887 / 39999.586 Oe, the measured VSM case) must form ONE curve. Same
    # cluster-to-group / setpoint_key-to-label rule and defaults as the VSM fix (3d722ff);
    # verified identical grouping to the old round() on every in-tree and real file.
    withF = [(s, float(f)) for s in tsegs
             if (f := s.setpoint.get("field")) is not None]
    flabels = cluster_field_setpoints([f for _s, f in withF])
    by_field: dict[float, list] = {}
    for (s, _f), lab in zip(withF, flabels):
        if np.isfinite(lab):
            by_field.setdefault(float(lab), []).append(s.idx)

    curves: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for f, idxs in by_field.items():
        idx = np.concatenate(idxs)
        Ti, Ri = T[idx], R[idx]
        m = np.isfinite(Ti) & np.isfinite(Ri)
        Ti, Ri = Ti[m], Ri[m]
        if Ti.size < 2:
            continue
        order = np.argsort(Ti)
        Ti, Ri = Ti[order], Ri[order]
        # collapse duplicate T values by mean -> monotone grid for np.interp
        uT = np.unique(Ti)
        uR = np.array([Ri[Ti == t].mean() for t in uT])
        grid = np.arange(uT.min(), uT.max() + temp_interval, temp_interval)
        grid = grid[(grid >= uT.min()) & (grid <= uT.max())]   # no extrapolation
        if grid.size < 2:
            continue
        curves[float(f)] = (grid, np.interp(grid, uT, uR))

    return curves


def _interp_fixed_field_sigma_curves(df, cmap, cfg, hall_channel: int, temp_interval: float):
    """Instrument sigma_R curves per held field, aligned with _interp_fixed_field_curves.

    sigma_R (Ohm) = std_column * (Resistance/Resistivity), std brought into the
    resistivity column's own unit (Ohm-m or Ohm-cm, row_sigma_R) — the file's own exact
    geometry factor. Measured 2026-08-10 on both real files: the per-row ratio is constant
    to ~1e-12 relative spread (1000 exactly); the header geometry fields are NOT a valid
    source (unset dummies predicting a 10x-wrong factor).

    HARDENING (required): the ratio's relative spread must be < 1e-6, else this function
    DECLINES (returns None) and every *_sigma_instrument field stays None — the measured
    constancy is a runtime gate, not an assumption. Also None when any needed column is
    absent. Collapse of duplicate T rows uses the mean (conservative vs mean/sqrt(k))."""
    sigma_R = row_sigma_R(df, cmap, hall_channel)
    if sigma_R is None:
        return None

    T = pd.to_numeric(df[cmap.logical["temperature"]], errors="coerce").to_numpy(float)
    tsegs = [s for s in segment_sweeps(df, cmap, cfg) if s.swept.name == "temperature"]
    # #19 (2026-09-02): held fields are clustered across segments, not round()-binned —
    # two ramps of the same physical field whose medians straddle an integer edge (e.g.
    # 40000.887 / 39999.586 Oe, the measured VSM case) must form ONE curve. Same
    # cluster-to-group / setpoint_key-to-label rule and defaults as the VSM fix (3d722ff);
    # verified identical grouping to the old round() on every in-tree and real file.
    withF = [(s, float(f)) for s in tsegs
             if (f := s.setpoint.get("field")) is not None]
    flabels = cluster_field_setpoints([f for _s, f in withF])
    by_field: dict[float, list] = {}
    for (s, _f), lab in zip(withF, flabels):
        if np.isfinite(lab):
            by_field.setdefault(float(lab), []).append(s.idx)
    out: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for f, idxs in by_field.items():
        idx = np.concatenate(idxs)
        Ti, Si = T[idx], sigma_R[idx]
        m = np.isfinite(Ti) & np.isfinite(Si)
        Ti, Si = Ti[m], Si[m]
        if Ti.size < 2:
            continue
        order = np.argsort(Ti)
        Ti, Si = Ti[order], Si[order]
        uT = np.unique(Ti)
        uS = np.array([Si[Ti == t].mean() for t in uT])
        grid = np.arange(uT.min(), uT.max() + temp_interval, temp_interval)
        grid = grid[(grid >= uT.min()) & (grid <= uT.max())]
        if grid.size < 2:
            continue
        out[float(f)] = (grid, np.interp(grid, uT, uS))
    return out or None


def _reconstruct_points(
    curves: dict[float, tuple[np.ndarray, np.ndarray]],
    thickness_m: float | None,
    geometry_sign: int,
    min_antisym: int,
    want_stages: bool,
    two_point_fallback: bool = False,
    sd_curves: dict[float, tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[list[HallTDepPoint], list[HallTDepStage]]:
    """Reconstruct Hall coefficients at each common temperature across all fixed-field curves.

    At each common T:
    1. Collect R(T, field) for every curve via np.interp (tolerant of offset T grids).
    2. Antisymmetrize over fuzzy-matched +/-|B| pairs (tolerance 200 Oe — handles real-
       instrument rounding like +20000 vs -19999 Oe).
    3. Linear-fit R_asym vs B (B in Tesla) → slope.
    4. R_H = slope * thickness_m * geometry_sign.
    5. Set field_count, antisym_points, low_confidence, carrier.

    R_H = None when antisym_points == 0 (no ± pair to antisymmetrize) or thickness_m
    is None. A single ± pair (#18) fits through the origin (R_asym(0) = 0 exactly).
    By antisym construction slope_pos == slope_neg == slope_avg; all three set to slope.

    Common T grid: integer-step range spanning the strict intersection of paired-field
    T ranges (zero/near-zero fields not constrained — avoids spurious zero-field-only
    ramps from pulling the common range to a non-overlapping region).
    """
    if not curves:
        return [], []

    _PAIR_TOL = 200.0   # Oe tolerance for fuzzy ±B pairing

    fields = sorted(curves)

    # --- fuzzy antisym pairing ------------------------------------------------
    # For each positive field, claim the closest still-unclaimed negative field
    # within _PAIR_TOL. Each negative is consumed once (del below) so two positive
    # setpoints within tolerance of one negative can't both pair to it (which would
    # double-count a magnitude and inflate antisym_points).
    neg_fields: dict[float, float] = {abs(f): f for f in fields if f < 0}
    pos_fields = sorted(f for f in fields if f > 0)
    paired_mags: list[tuple[float, float]] = []   # (pos_field_oe, neg_field_oe)
    for pf in pos_fields:
        if not neg_fields:
            break
        closest_mag = min(neg_fields.keys(), key=lambda m, _pf=pf: abs(m - _pf))
        if abs(closest_mag - pf) <= _PAIR_TOL:
            paired_mags.append((pf, neg_fields[closest_mag]))
            del neg_fields[closest_mag]            # consume — never reuse a negative

    paired_field_set = {f for pair in paired_mags for f in pair}

    # --- common T grid: paired ranges, optionally widened by (zero ∩ other) -----
    # Zero/near-zero fields alone must NEVER constrain the grid (spurious zero-only
    # ramps would pull it to a non-overlapping region). When two_point_fallback is on,
    # widen to include temperatures where a near-zero field AND >=1 other field overlap.
    zero_fields = [f for f in fields if abs(f) <= _PAIR_TOL]
    other_fields = [f for f in fields if abs(f) > _PAIR_TOL]

    lo_hi: list[tuple[float, float]] = []
    if paired_field_set:
        pl = max(float(curves[f][0].min()) for f in paired_field_set)
        ph = min(float(curves[f][0].max()) for f in paired_field_set)
        if ph >= pl:
            lo_hi.append((pl, ph))
    if two_point_fallback and zero_fields and other_fields:
        for zf in zero_fields:
            zlo, zhi = float(curves[zf][0].min()), float(curves[zf][0].max())
            for of in other_fields:
                olo = max(zlo, float(curves[of][0].min()))
                ohi = min(zhi, float(curves[of][0].max()))
                if ohi >= olo:
                    lo_hi.append((olo, ohi))            # zero ∩ other, never zero-alone
    if not lo_hi and not paired_field_set:
        # legacy no-paired fallback: intersection of ALL curves
        allo = max(float(curves[f][0].min()) for f in fields)
        alhi = min(float(curves[f][0].max()) for f in fields)
        if alhi >= allo:
            lo_hi.append((allo, alhi))
    if not lo_hi:
        return [], []

    T_lo = min(lo for lo, _ in lo_hi)
    T_hi = max(hi for _, hi in lo_hi)

    T_start = int(np.ceil(T_lo - 1e-9))
    T_end = int(np.floor(T_hi + 1e-9))
    common_T = [float(t) for t in range(T_start, T_end + 1)]
    if not common_T:
        return [], []

    pts: list[HallTDepPoint] = []
    stages: list[HallTDepStage] = []

    for T in common_T:
        # Collect R at T from every curve that covers T, via interpolation
        Rmap: dict[float, float] = {}
        for f in fields:
            Tg, Rg = curves[f]
            if float(Tg.min()) - 1e-9 <= T <= float(Tg.max()) + 1e-9:
                Rmap[f] = float(np.interp(T, Tg, Rg))

        field_count = len(Rmap)

        # O4: interpolate the instrument sigma_R onto the SAME per-T grid (SDmap ~ Rmap)
        SDmap: dict[float, float] = {}
        if sd_curves:
            for f, (Tg, Sg) in sd_curves.items():
                if float(Tg.min()) - 1e-9 <= T <= float(Tg.max()) + 1e-9:
                    v = float(np.interp(T, Tg, Sg))
                    if np.isfinite(v):
                        SDmap[f] = v

        # Antisymmetrize over fuzzy-matched ±B pairs (both must be in Rmap at this T)
        B: list[float] = []
        Rasym: list[float] = []
        Rraw: list[float] = []
        Sasym: list[float | None] = []   # per-pair instrument sigma of the antisym point
        for pf, nf in paired_mags:
            if pf in Rmap and nf in Rmap:
                B.append(pf / _OE_PER_T)                      # use positive magnitude, Oe → T
                Rasym.append((Rmap[pf] - Rmap[nf]) / 2.0)    # antisymmetric part
                Rraw.append(Rmap[pf])
                Sasym.append(math.sqrt(SDmap[pf] ** 2 + SDmap[nf] ** 2) / 2.0
                             if (pf in SDmap and nf in SDmap) else None)

        antisym_points = len(B)

        pt = HallTDepPoint(
            temperature=float(T),
            field_count=field_count,
            antisym_points=antisym_points,
            antisymmetrized=antisym_points >= 1,
            low_confidence=antisym_points < min_antisym,
        )

        if antisym_points >= 2:
            fit = LinearFitModel().fit(np.array(B), np.array(Rasym), xunit="T", yunit="Ohm")
            slope = float(fit.params["slope"])
            pt.slope_ohm_per_T = slope
            pt.slope_pos_ohm_per_T = slope    # by antisym construction pos==neg==avg
            pt.slope_neg_ohm_per_T = slope
            pt.R_H = (slope * thickness_m * geometry_sign) if thickness_m is not None else None
            pt.carrier_n, pt.carrier_type = _carrier_n(pt.R_H)
            pt.r_h_method = "antisym"
            # Residual sigma (spec §2.2): >= 3 antisym points -> linregress stderr; exactly
            # 2 -> zero residual DOF, stderr is 0.0 -> None + sigma_zero_dof (U4). Spec
            # §4.5(a): r2 at exactly 2 points is the same tautology -- a line through two
            # points fits them exactly regardless of how linear the underlying data really
            # is -- so it stays None there too, not `fit.r2` (measured: this is the ONLY
            # source of a non-None r2 hall-tdep ever reports, and every one of them was
            # exactly 1.0).
            if antisym_points >= 3:
                ssig = float(fit.sigma["slope"])
                # Same rule as hall._stage_fit, via the same helper: a residual sigma the
                # residuals could not support (float noise from an exactly linear fit, or
                # non-finite) is None with `sigma_degenerate` as its reason -- is_resolved
                # would otherwise read a sigma of exactly 0.0 as maximally resolved and
                # certify a carrier density from the ABSENCE of scatter. Measured on the
                # noiseless shipped example: the whole relative-sigma population is
                # {0.0, 1.49e-8}. Distinct from sigma_zero_dof below (< 3 points).
                if degenerate_residual_sigma(ssig, slope):
                    pt.sigma_degenerate = True
                else:
                    pt.slope_sigma_ohm_per_T = ssig
                pt.r2 = float(fit.r2)
            else:
                pt.sigma_zero_dof = True
            # Instrument sigma (closed O4): exact linear propagation through the same
            # OLS-with-intercept estimator as the residual sigma above -- shared with the
            # field-sweep analyzer via slope_sigma_ols (hall_sigma.py).
            if all(s is not None for s in Sasym):
                pt.slope_sigma_instrument_ohm_per_T = slope_sigma_ols(B, Sasym)

        elif antisym_points == 1:
            # KNOWN-ISSUES #18 (2026-09-02): a single symmetric ± pair IS an
            # antisymmetrization — R_asym = [R(+B) − R(−B)]/2 cancels the even-in-B
            # admixture exactly, and the antisym construction forces R_asym(0) = 0,
            # so the fit is anchored through the origin: slope = R_asym/B. On the
            # real Hall file 121 of 138 T points live here and were previously
            # mislabelled "2point"/low_confidence (bit-identical numbers, disowned).
            slope = float(Rasym[0] / B[0])
            pt.slope_ohm_per_T = slope
            pt.slope_pos_ohm_per_T = slope
            pt.slope_neg_ohm_per_T = slope
            pt.R_H = (slope * thickness_m * geometry_sign) if thickness_m is not None else None
            pt.carrier_n, pt.carrier_type = _carrier_n(pt.R_H)
            pt.r_h_method = "antisym"
            # r2 stays None (one point through the origin makes no linearity claim)
            # and residual sigma stays None — zero residual DOF (U4).
            pt.sigma_zero_dof = True
            # Instrument sigma through the same through-origin estimator:
            # var(slope) = sigma_asym^2 / B^2.
            if Sasym[0] is not None:
                pt.slope_sigma_instrument_ohm_per_T = float(Sasym[0] / B[0])

        # --- Sub-feature B: zero-field-subtracted 2-point R_H fallback -----------
        # Only where NO antisym fit ran (r_h_method is None, i.e. zero ± pairs), a
        # near-zero field plus >=1 other field are present at this T. Through-origin
        # least squares over zero-subtracted points: slope = Σ(B_i·y_i)/Σ(B_i²) with
        # y_i = R(f_i) − R(0). The single (0, one-field) case reduces to (R(B)−R(0))/B.
        # Never overwrites an antisym R_H (single-pair included, #18).
        if two_point_fallback and pt.r_h_method is None:
            zero_here = [f for f in Rmap if abs(f) <= _PAIR_TOL]
            other_here = [f for f in Rmap if abs(f) > _PAIR_TOL]
            if zero_here and other_here:
                R0 = Rmap[min(zero_here, key=abs)]
                Bx = np.array([f / _OE_PER_T for f in other_here])
                yy = np.array([Rmap[f] - R0 for f in other_here])
                denom = float(np.sum(Bx * Bx))
                if denom > 0:
                    slope2 = float(np.sum(Bx * yy) / denom)
                    pt.slope_2point_ohm_per_T = slope2
                    pt.r_h_method = "2point"
                    pt.low_confidence = True
                    if thickness_m is not None:
                        pt.R_H = slope2 * thickness_m * geometry_sign
                        pt.carrier_n, pt.carrier_type = _carrier_n(pt.R_H)
                    # Instrument sigma (closed O4), through-origin estimator on
                    # y_i = R(B_i) - R(0). Every y_i shares the SAME R(0), so the y_i are
                    # CORRELATED and the shared term does not sum independently:
                    #   var(slope) = [ sum_i B_i^2 sigma_{B_i}^2 + (sum_i B_i)^2 sigma_0^2 ]
                    #                / (sum_i B_i^2)^2
                    # F4 (final-review): this used (sum B_i^2) sigma_0^2 in place of
                    # (sum B_i)^2 sigma_0^2, i.e. treated the shared zero-field point as k
                    # independent measurements. On the real Hall file the fallback runs at 121 of 138
                    # points with k = 2 fields at exactly +-9 T, where sum B_i = 0 and the
                    # correct coefficient is 0 — so sigma_inst was sqrt(2) too large on 88 %
                    # of the R_H(T) curve. (Identical at k = 1, which is why the synthetic
                    # closed-form fixture could not see it.) The estimator is now exact, as
                    # the code comment and physics-reference.md always claimed.
                    # Residual sigma stays None — zero residual DOF by construction (U4).
                    zf = min(zero_here, key=abs)
                    if zf in SDmap and all(f in SDmap for f in other_here):
                        s0sq = SDmap[zf] ** 2
                        sB2 = np.array([SDmap[f] ** 2 for f in other_here])
                        var2 = float((np.sum(Bx ** 2 * sB2)
                                      + float(np.sum(Bx)) ** 2 * s0sq) / denom ** 2)
                        if np.isfinite(var2):
                            pt.slope_sigma_instrument_ohm_per_T = math.sqrt(var2)

        # Derived sigma companions, each family independently (spec §2.2): x thickness for
        # R_H (|sign| = 1, thickness carries no sigma — U9), pure relative for carrier n.
        if thickness_m is not None:
            if pt.slope_sigma_ohm_per_T is not None:
                pt.r_h_sigma = pt.slope_sigma_ohm_per_T * thickness_m
            if pt.slope_sigma_instrument_ohm_per_T is not None:
                pt.r_h_sigma_instrument = pt.slope_sigma_instrument_ohm_per_T * thickness_m
        if pt.R_H and pt.carrier_n is not None:
            if pt.r_h_sigma is not None:
                pt.carrier_n_sigma = float(pt.carrier_n * pt.r_h_sigma / abs(pt.R_H))
            if pt.r_h_sigma_instrument is not None:
                pt.carrier_n_sigma_instrument = float(
                    pt.carrier_n * pt.r_h_sigma_instrument / abs(pt.R_H))

        if want_stages:
            stages.append(HallTDepStage(
                temperature=float(T),
                fields_T=list(B),
                R_raw=list(Rraw),
                R_zero_sub=list(Rraw),   # zero-field subtraction is identity here
                R_asym=list(Rasym),
                fit_slope=pt.slope_ohm_per_T,
                fit_intercept=None,
            ))

        pts.append(pt)

    return pts, stages


# ---- derived quantities helper --------------------------------------------

def _sigma_mu_J(pt, rho_fn, rho_reason=None, long_channel=None):
    """Fill sigma / mobility in-place on a HallTDepPoint from a rho_fn(T) -> (rho_xx,
    field_oe) callable (review round 1: rho_fn now also declines PER TEMPERATURE, not
    just file-wide -- see _long_rho_xx). Returns pt for convenience (mutation is the
    primary effect).

    2026-09-10 (Task 5 follow-on): HallTDepPoint now carries the same rho_xx_field_oe /
    derived_flags provenance HallTempPoint already has, so a per-setpoint decline is
    stamped here exactly as field_sweep_points stamps it -- rho_xx_field_oe on success,
    _RHO_XX_NO_ZERO_FIELD when this setpoint's own zero-field row is missing (a per-point
    decline within an otherwise-covered file), or the file-level rho_reason (channel
    missing vs. no zero-field row anywhere) when no rho_fn could be built at all."""
    if rho_fn is not None:
        rho_val, field_oe = rho_fn(pt.temperature)
        pt.rho_xx = rho_val
        if pt.rho_xx and pt.rho_xx > 0:
            pt.rho_xx_field_oe = field_oe
            pt.sigma = 1.0 / pt.rho_xx
            pt.mobility = _mobility(pt.R_H, pt.rho_xx)
            # sigma companions (each family; rho_xx sigma NOT folded — deferred §10)
            if pt.mobility is not None and pt.R_H:
                if pt.r_h_sigma is not None:
                    pt.mobility_sigma = float(pt.mobility * pt.r_h_sigma / abs(pt.R_H))
                if pt.r_h_sigma_instrument is not None:
                    pt.mobility_sigma_instrument = float(
                        pt.mobility * pt.r_h_sigma_instrument / abs(pt.R_H))
        elif long_channel is not None:
            pt.derived_flags = [*pt.derived_flags, _RHO_XX_NO_ZERO_FIELD]
    elif long_channel is not None:
        pt.derived_flags = [*pt.derived_flags, rho_reason or _RHO_XX_NO_ZERO_FIELD]
    return pt


def _fill_excitation_and_J(points, df, cmap, hall_channel, temp_interval,
                           width_m, thickness_m):
    """Report the instrument's excitation current per T point, and J when geometry allows.

    I = median of the hall channel's finite `Bridge N Excitation (uA)` rows within
    +-temp_interval/2 of the point's grid T — a local median over measured rows, never an
    interpolation (nothing is fabricated between rows). J = I/(w*t) activates only when
    sample width AND thickness are both supplied (KNOWN-ISSUES 21, owner decision): an
    ungated J on unset geometry would be scale-arbitrary, the exact failure the
    resistivity geometry-unset warning names. uA/mm^2 == A/m^2, so with w and t in metres
    J[A/m^2] = I[uA]*1e-6 / (w*t).
    """
    ekey = f"excitation_ch{hall_channel}"
    if ekey not in cmap.logical:
        return
    T = pd.to_numeric(df[cmap.logical["temperature"]], errors="coerce").to_numpy(float)
    I = pd.to_numeric(df[cmap.logical[ekey]], errors="coerce").to_numpy(float)
    m = np.isfinite(T) & np.isfinite(I)
    T, I = T[m], I[m]
    if not len(T):
        return
    half = temp_interval / 2.0
    for pt in points:
        sel = np.abs(T - pt.temperature) <= half
        if not sel.any():
            continue
        pt.excitation_uA = float(np.median(I[sel]))
        if width_m is not None and thickness_m is not None:
            area_m2 = width_m * thickness_m
            if area_m2 > 0:
                pt.current_density_J = float(pt.excitation_uA * 1e-6 / area_m2)


# ---- capabilities assembler -----------------------------------------------

def _capabilities(points, has_thickness, long_source, has_dual, min_antisym_pts=3,
                  rho_reason=None):
    """Assemble a list of Capability objects describing what this analysis can offer."""
    any_RH = any(p.R_H is not None for p in points)
    any_anti = any(p.antisym_points >= 1 for p in points)
    # 2026-09-10 (fix round 1): any_RH used to be an accurate proxy for "carrier_n is
    # published somewhere" -- decline_unresolved() broke that equivalence on purpose (R_H
    # stays; carrier_n does not), which left carrier_concentration's `applicable` stale: a
    # fully noise-dominated file could report applicable=True while publishing carrier_n
    # on ZERO points. Key it on the live field instead, same as `mobility` already does.
    any_n = any(p.carrier_n is not None for p in points)
    any_mu = any(p.mobility is not None for p in points)
    enough = any(p.antisym_points >= 2 and not p.low_confidence for p in points)
    caps = [
        Capability(name="hall_coefficient", applicable=any_RH,
                   reason="R_asym(B) line fits with thickness" if any_RH
                   else ("thickness required" if not has_thickness else "no fittable T point")),
        Capability(name="antisymmetrization", applicable=any_anti,
                   reason="fixed-field family spans +/-B" if any_anti else "no +/-B pairs"),
        Capability(name="carrier_concentration", applicable=any_n,
                   reason="n=1/(e|R_H|)" if any_n
                   else ("needs R_H" if not any_RH
                         else "R_H resolved, but every point's sigma >= |R_H| "
                              "(r_h_unresolved) -- see point.withheld")),
        Capability(name="mobility", applicable=any_mu,
                   reason=f"mu=|R_H|/rho_xx ({long_source})" if any_mu
                   # 2026-09-10 (Task 5 follow-on): HallTDepPoint now carries derived_flags,
                   # so this call site can climb the same evidence ladder field_sweep_points
                   # already does instead of staying on its "no per-point evidence" rung.
                   else _mobility_gap_reason(long_source, rho_reason, points)),
        Capability(name="dual_method", applicable=has_dual,
                   reason="field-sweep loops also present" if has_dual
                   else "no field sweeps in file"),
    ]
    any_J = any(p.current_density_J is not None for p in points)
    any_I = any(p.excitation_uA is not None for p in points)
    caps.append(Capability(
        name="current_density",
        applicable=any_J,
        reason=("J = I/(w*t) from --width-mm and thickness; I is the instrument-reported "
                "excitation, which need not equal the requested drive" if any_J else
                ("sample width required (--width-mm); excitation current I is still "
                 "reported per point" if any_I else
                 "no excitation column in this file"))))
    n_two_point = sum(1 for p in points if getattr(p, "r_h_method", None) == "2point")
    caps.append(Capability(name="two_point_extended", applicable=n_two_point > 0,
                reason=(f"{n_two_point} extra T via 0-field+1 estimate" if n_two_point
                        else "no 0-field+1 fallback points added")))
    if not enough:
        caps.append(Capability(name="rich_field_recommended", applicable=True,
                    reason="no confident T point has >= 2 antisym pairs (a single-pair "
                           "R_H cannot check its own linearity); supply a Hall file "
                           "with more fixed fields"))
    return caps


# ---- analyzer class --------------------------------------------------------

class HallTempDepAnalyzer:
    probe = "hall_tdep"
    needs = (Need("hall_channel", scope="sample", required=True),
             Need("thickness_mm", scope="sample", required=False),
             Need("longitudinal_channel", scope="sample", required=False),
             Need("longitudinal_file", scope="sample", required=False))

    def analyze(self, rawtable, cfg) -> Result:
        df, cmap = canonicalize_columns(rawtable.df, rawtable.header)
        header = rawtable.header
        hc = cfg.hall
        prov = Provenance(file=getattr(rawtable, "path", None) or header.title or "",
                          sha256=_sha256(getattr(rawtable, "path", None)),
                          app_version=header.app_version, config=cfg.model_dump(mode="json"))

        # --- guards ---
        if hc.hall_channel is None:
            # Missing user input gates with a remedy (see hall.py) — never a bare error.
            return Result(status="gated", confidence=0.5, data={"probe": "hall_tdep"},
                          gate=[Gate(need="hall_channel",
                                     reason="which bridge carries the transverse (Hall) signal is not stated in the file",
                                     remedy={"flag": "--hall-channel", "example": "--hall-channel 1"})],
                          provenance=prov)
        rkey = f"resistance_ch{hc.hall_channel}"
        if rkey not in cmap.logical or "temperature" not in cmap.logical or "field" not in cmap.logical:
            return Result(status="error",
                          errors=[f"hall channel {hc.hall_channel} resistance / T / H not found"],
                          data={"probe": "hall_tdep"}, provenance=prov)

        # The leading-row skip -- see hall.py's HallAnalyzer.analyze for the full
        # rationale. Same resolver, same flag, applied here too so one config field means
        # one thing across both Hall analyzers (the real file's bad row was measured to
        # leave this analyzer byte-identical either way, but it still honours the flag for
        # consistency rather than because it needs it).
        n_skip, from_auto = resolve_skip_rows(hc.skip_rows, df, cmap)
        skip_warn = (auto_skip_warning(df, cmap, n_skip) if from_auto
                     else (skip_row_warning(df, cmap, hc.hall_channel, n_skip) if n_skip
                           else None))
        if n_skip:
            df = df.iloc[n_skip:].reset_index(drop=True)

        thickness_m = (hc.thickness_mm * 1e-3) if hc.thickness_mm else None

        # --- longitudinal source for sigma / mobility ---
        long_df = long_cmap = None
        long_source = None
        if hc.longitudinal_file:
            lrt = load_dat(hc.longitudinal_file)
            long_df, long_cmap = canonicalize_columns(lrt.df, lrt.header)
            long_source = f"file:{pathlib.Path(hc.longitudinal_file).name}:ch{hc.longitudinal_channel}"
        elif hc.longitudinal_channel is not None:
            long_source = f"same_file:ch{hc.longitudinal_channel}"
        rho_fn, rho_reason = _long_rho_xx(df, cmap, hc.longitudinal_channel, long_df, long_cmap, cfg)
        # Both leading warnings ride on every branch below (same rule as hall.py).
        lead_warns = [w for w in (skip_warn, same_bridge_warning(hc)) if w]

        # --- build fixed-field curves → reconstruct temp-dep Hall points ---
        curves = _interp_fixed_field_curves(df, cmap, cfg, hc.hall_channel, hc.temp_interval)
        # O4: instrument sigma_R curves from the file's own std column + Resistance/
        # Resistivity ratio (None -> every *_sigma_instrument field stays None)
        sd_curves = _interp_fixed_field_sigma_curves(df, cmap, cfg, hc.hall_channel,
                                                     hc.temp_interval)
        points, stages = _reconstruct_points(curves, thickness_m, hc.geometry_sign,
                                             hc.tdep_min_antisym_points, want_stages=True,
                                             two_point_fallback=hc.tdep_two_point_fallback,
                                             sd_curves=sd_curves)
        for p in points:
            _sigma_mu_J(p, rho_fn, rho_reason, hc.longitudinal_channel)
        # Spec Sec 4.1: sigma >= |R_H| means the +-1 sigma interval contains zero, so n is
        # unbounded above and the carrier sign is undetermined. Applied AFTER _sigma_mu_J
        # so nothing above repopulates a withheld field afterwards -- same rule and shared
        # helper as the field-sweep analyzer's field_sweep_points.
        for p in points:
            decline_unresolved(p)
            annotate_carrier_uncertainty(p)      # same sigma the decline judged by
        width_m = (cfg.geometry.width_mm * 1e-3) if cfg.geometry.width_mm else None
        _fill_excitation_and_J(points, df, cmap, hc.hall_channel, hc.temp_interval,
                               width_m, thickness_m)

        # --- dual-method: field sweeps present in same file ---
        fsegs = [s for s in segment_sweeps(df, cmap, cfg) if s.swept.name == "field"]
        dual = []
        if fsegs and thickness_m is not None:
            fs_pts = field_sweep_points(df, cmap, cfg, hc, thickness_m, rho_fn, rho_reason)
            # One field-sweep loop instance per temperature pairs with the R(T) point; where
            # a temperature carries several instances (repeated series) there is no single
            # field-sweep value to pair, and averaging them is exactly the merge the
            # instance split exists to prevent -- the field-sweep side is left empty and the
            # instances stay readable in the field-sweep analysis itself.
            fs_by_T: dict = {}
            for p in fs_pts:
                if p.R_H is not None:
                    fs_by_T.setdefault(round(p.temperature, 1), []).append(p.R_H)
            multi = sorted(k for k, v in fs_by_T.items() if len(v) > 1)
            if multi:
                lead_warns = [*lead_warns,
                              "dual-method: no field-sweep R_H paired at "
                              + ", ".join(f"{k:g} K" for k in multi)
                              + " -- more than one field-loop instance there (repeated "
                                "series); see the field-sweep `hall` analysis per instance"]
            fs_by_T = {k: v[0] for k, v in fs_by_T.items() if len(v) == 1}
            for p in points:
                rf = fs_by_T.get(round(p.temperature, 1))
                if p.R_H is not None or rf is not None:
                    vals = [v for v in (p.R_H, rf) if v is not None]
                    comb = float(np.mean(vals)) if vals else None
                    n_c, _ = _carrier_n(comb)
                    dual.append(DualMethodPoint(
                        temperature=p.temperature,
                        R_H_tempdep=p.R_H,
                        R_H_fieldsweep=rf,
                        R_H_combined=comb,
                        n_combined=n_c,
                    ))

        has_dual = len(dual) > 0
        caps = _capabilities(points, thickness_m is not None, long_source, has_dual,
                             hc.tdep_min_antisym_points, rho_reason)
        interp = [InterpCurve(field_oe=float(f), temperature=Tg.tolist(), R=Rg.tolist())
                  for f, (Tg, Rg) in sorted(curves.items())]
        rx_src, rx_geom, rx_flags = rho_xx_provenance(rho_fn, cfg)
        data = HallTempDepData(
            probe="hall_tdep",
            hall_channel=hc.hall_channel,
            thickness_m=thickness_m,
            geometry_sign=hc.geometry_sign,
            temp_interval=hc.temp_interval,
            longitudinal_source=long_source,
            points=points,
            stages=stages,
            interp_curves=interp,
            dual_method=dual,
            capabilities=caps,
            sample_width_m=width_m,
            skipped_rows=n_skip,
            flags=rx_flags,
            rho_xx_source=rx_src,
            rho_xx_geometry=rx_geom,
        )

        # thickness omitted -> R_H is unscaled (all None); a missing thickness is a missing
        # USER INPUT (same rule as hall_channel above): gate with a remedy, and keep the
        # slope-only points in data so the reconstruction work is not discarded.
        if thickness_m is None:
            return Result(status="gated", confidence=0.4,
                          gate=[Gate(need="thickness_mm",
                                     reason="R_H = slope x thickness; without a thickness "
                                            "only the slope is measured",
                                     remedy={"flag": "--thickness",
                                             "example": "--thickness 0.07 --thickness-unit mm"})],
                          warnings=lead_warns,
                          data=data.model_dump(mode="json"), provenance=prov)

        fitted = [p for p in points if p.R_H is not None]
        if not fitted:
            return Result(status="low_confidence", confidence=0.2,
                          warnings=lead_warns +
                                   ["no fittable T point (need >=2 antisym points)"],
                          data=data.model_dump(mode="json"), provenance=prov)

        # "antisym_fraction": of the carrier densities this result PUBLISHES, the fraction
        # resting on a trusted antisym fit that met tdep_min_antisym_points. None -- never
        # 0.0 or 1.0 asserted over nothing -- when no point published at all.
        #
        # History, because the basis moved twice: D8 first took it over the TRUSTED
        # antisym points only, so that a 2-point tail EXTENDING coverage could not deflate
        # a status it then drove (#18: single-pair points are labelled "antisym" and count).
        # Spec §4.5 later stopped it driving confidence at all -- it was 1.0 by construction
        # whenever every fitted point met the default threshold of 1. 2026-09-14: as a
        # diagnostic of the published result its denominator must be the published points.
        # Measured on the real Hall file, channel 2: the sigma >= |R_H| decline withholds
        # all 137 antisym carrier densities and publishes exactly ONE, from the 2point
        # fallback, and the old basis reported antisym_fraction = 1.0 beside it -- the
        # headline diagnostic contradicting the envelope, because the 2point points were
        # exactly the ones its denominator excluded. On the published basis that reads 0.0.
        published = [p for p in points if p.carrier_n is not None]
        frac = (sum(1 for p in published if p.r_h_method != "2point" and not p.low_confidence)
                / len(published) if published else None)
        # Say when the ONLY published values came from the estimator this analyzer trusts
        # least: a reader of the real file's channel 2 would otherwise see one clean carrier
        # density and nothing marking it as the sparse fallback's survivor.
        two_point_only = bool(published) and all(p.r_h_method == "2point" for p in published)
        # Spec §4.5: confidence = min(fit quality, resolved fraction), same rule as `hall`.
        # 2026-09-14: fit_quality is the mean r2 over the points that PUBLISHED a carrier
        # density (published_r2s -- a declined point's r2 stays on the point but does not
        # move the published result's ceiling), with `fit_n` saying how many went in. When
        # none did, hall_confidence drops the term, caps the status and returns the flag:
        # the old `else 1.0` scored the absence of fit evidence as a perfect fit beside a
        # `fit: None` that said otherwise. `resolved` is computed over ALL points (not
        # `fitted`): a point with no R_H at all counts as unresolved, never silently
        # excluded (§4.1).
        pub_r2s = published_r2s(points)
        fit_quality = float(np.mean(pub_r2s)) if pub_r2s else None
        resolved_fraction = (sum(1 for p in points if is_resolved(p)) / len(points)
                             if points else 0.0)
        status, conf, rflags = hall_confidence(fit_quality, resolved_fraction,
                                               cfg.confidence_min)
        # Closed O4 + hardening 2: honest aggregate warning when the instrument sigma says
        # the R_H(T) points are noise-dominated (> 50 % relative). EXPECTED to fire on the
        # real Hall file's channel (nV-level signal, median std/rho 61 %) — flag, never drop.
        warns: list[str] = list(lead_warns)
        scored = [(p, p.r_h_sigma_instrument / abs(p.R_H)) for p in fitted
                  if p.r_h_sigma_instrument is not None and p.R_H]
        rels = [rel for _, rel in scored]
        noisy = [(p, rel) for p, rel in scored if rel > 0.5]
        if noisy:
            # Graduated verdict (2026-09-14): this warning fires above 50 % relative sigma
            # while the §4.1 decline withholds the carrier density at 100 %, so a single
            # "treat these R_H as noise, not a carrier density" was addressed to points
            # that still published one — measured on the real file's channel 1 as 138/138
            # warned against 66 carrier densities reported in the same envelope. Split the
            # verdict by what was actually PUBLISHED (carrier_n is None), not by a second
            # threshold, so the sentence cannot disagree with the numbers beside it.
            n_withheld = sum(1 for p, _ in noisy if p.carrier_n is None)
            n_kept = len(noisy) - n_withheld
            if n_kept and n_withheld:
                verdict = (f"{n_withheld} of them carry no carrier density at all (withheld "
                           f"as noise, not a carrier density); interpret the other "
                           f"{n_kept} with care")
            elif n_kept:
                verdict = ("elevated uncertainty; interpret these carrier densities "
                           "with care")
            else:
                verdict = "treat these R_H as noise, not a carrier density"
            warns.append(
                f"{len(noisy)}/{len(rels)} R_H(T) points carry > 50% relative instrument "
                f"sigma (median {float(np.median(rels)) * 100:.0f}%) — instrument noise, "
                f"not fit quality; {verdict}")
        sign_warn = sign_confidence_warning(points)
        if sign_warn:
            warns.append(sign_warn)
        if FIT_QUALITY_UNAVAILABLE in rflags:
            warns.append(fit_quality_unavailable_warning(points, len(published)))
        if two_point_only:
            n_anti_withheld = sum(1 for p in points
                                  if p.r_h_method == "antisym" and p.carrier_n is None)
            n_anti = sum(1 for p in points if p.r_h_method == "antisym")
            basis = (f"all {n_anti_withheld} antisym-fitted points were withheld "
                     f"(r_h_unresolved)" if n_anti
                     else "no temperature has a +/-B pair to antisymmetrize")
            plural = "y" if len(published) == 1 else "ies"
            warns.append(
                f"the only {len(published)} published carrier densit{plural} come{'s' if len(published) == 1 else ''} "
                f"from the 2point zero-field-subtracted fallback estimator, not from an "
                f"antisymmetrized fit: {basis} — interpret {'it' if len(published) == 1 else 'them'} "
                f"as the sparse fallback's estimate, not as a trusted Hall coefficient")
            rflags = [*rflags, TWO_POINT_ONLY_PUBLISHED]
        data.flags = [*data.flags, *rflags]
        return Result(
            status=status,
            confidence=conf,
            warnings=warns,
            confidence_parts={
                "detector": 1.0,
                "segmentation": 1.0,
                "antisym_fraction": (float(frac) if frac is not None else None),
                "fit": fit_quality,
                "resolved": float(resolved_fraction),
                "fit_n": float(len(pub_r2s)),
            },
            data=data.model_dump(mode="json"),
            provenance=prov,
        )
