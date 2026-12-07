from __future__ import annotations
import hashlib, math, pathlib
from types import SimpleNamespace
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from cryosweep_core.io.columns import canonicalize_columns, rho_factor, UNIT_OHM_M
from cryosweep_core.detect.sweeps import segment_sweeps
from cryosweep_core.detect.gaps import (chunk_ids, describe_gaps, max_gap_s, time_origin,
                                        time_seconds)
from cryosweep_core.fitting.transport import LinearFitModel
from cryosweep_core.remedy import FIXED_PRIOR, status_from_confidence, remedy_for, cli_hint, low_confidence_warning
from cryosweep_core.result import Result, Provenance, Gate
from cryosweep_core.registry import Need
from cryosweep_core.io.loader import load_dat
from cryosweep_core.grouping import cluster_field_setpoints
from cryosweep_core.analyzers.hall_sigma import (row_sigma_R, slope_sigma_ols,
                                                 skip_row_warning, resolve_skip_rows,
                                                 auto_skip_warning)

E_CHG = 1.602176634e-19     # Coulomb
from cryosweep_core.units import OE_PER_T as _OE_PER_T   # single-sourced
from cryosweep_core.units import ZERO_FIELD_OE as _ZERO_FIELD_OE   # single-sourced
# Branch-resolved anomalous Hall lives in hall_ahe.py (2026-11-15, review m8); every name
# is re-exported here so imports from this module keep working.
from cryosweep_core.analyzers.hall_ahe import (  # noqa: F401
    HallAHEBranch, HallAHE, _AHE_VIRGIN_START_FRAC, _AHE_MIN_FIT_POINTS, _AHE_STEP_INNER_T,
    _AHE_STEP_OUTER_T, _AHE_SWITCH_CONTRAST, _AHE_VIRGIN_SAFE_PAST_HC_T,
    _AHE_CROSSING_MAX_GAP, _AHE_SCAN_MIN_SIGNIFICANCE, _AHE_STEP_BACKGROUND_TOL,
    _AHE_HC_AGREE_T, _AHE_LADDER_STEPS_T, _AHE_LADDER_REL_FLOOR, _AHE_REPEAT_OVERLAP_STEPS,
    _AHE_REPEAT_MIN_OVERLAP_T, _time_seconds, _ahe_sweeps, _ahe_repeated_interval,
    _ahe_switch_field, _ahe_drift, _ahe_drift_degenerate, _interp_flagged, _ahe_pair,
    _ahe_resolved, _ahe_line_fit, _ahe_fit_down, _ahe_fit_flags, _ahe_fit_ladder,
    _ahe_crossing, _ahe_remanence, _ahe_branch_noise, _ahe_step, _ahe_step_background_ok,
    _ahe_hc_from_config, _ahe_branch_analysis, _ahe_capability, ahe_stage_b_warning,
    ahe_degenerate_sigma_warning, _AHE_CFG_FLAGS, ahe_config_warnings)


# ---- typed result models ---------------------------------------------------
class WithheldDerived(BaseModel):
    """What the decline rule withheld, kept so it can be INSPECTED, never published.

    The canonical carrier_n / carrier_type / mobility fields are None whenever this is
    populated. These are not measurements: at sigma >= |R_H| the +-1 sigma interval on
    R_H contains zero, so n is unbounded above and the carrier sign is undetermined
    (spec Sec 4.1).
    """
    model_config = ConfigDict(extra="ignore")
    carrier_n: float | None = None
    carrier_type: str | None = None
    mobility: float | None = None


class HallTempPoint(BaseModel):
    model_config = ConfigDict(extra="ignore")
    temperature: float
    n_points: int = 0
    # Stage A (raw R_xy vs B linear fit)
    slope_raw_ohm_per_T: float | None = None
    r2_raw: float | None = None
    R_H_raw: float | None = None
    # Stage B (antisymmetrized — trusted)
    antisymmetrized: bool = False
    slope_ohm_per_T: float | None = None
    r2: float | None = None
    R_H: float | None = None            # m^3/C, from Stage B
    # Stage C (derived from Stage B R_H)
    carrier_n: float | None = None      # 1/m^3
    carrier_type: str | None = None     # electrons | holes
    rho_xx: float | None = None         # Ohm*m (longitudinal, matched to this T)
    mobility: float | None = None       # m^2/(V*s)
    # SP-2: per-T field-sweep arrays (additive; for plotting only)
    field_raw_T: list[float] = []       # signed B (Tesla), finite-masked, len == n_points
    R_xy_raw: list[float] = []          # raw R_xy (Ohm), same order
    field_asym_T: list[float] = []      # positive |B| (Tesla) at antisym grid
    R_asym: list[float] = []            # antisymmetrized R (Ohm)
    asym_intercept_ohm: float | None = None   # Stage-B fit intercept (None if Stage B skipped)
    # SP-#2: per-T LONGITUDINAL field sweep (additive; for the two-panel plot only)
    field_rxx_T: list[float] = []       # signed B (Tesla), finite-masked
    R_xx_raw: list[float] = []          # longitudinal resistance (Ohm), same order
    # --- 2026-08-10 uncertainty-honesty additive fields (spec §2.1, declared LAST:
    # append-only JSON key order). Residual (fit-quality) sigma from the linregress stderr
    # that _stage_fit previously discarded. None (never 0.0) at n_points < 3 — zero residual
    # DOF (U4). carrier_n_sigma/mobility_sigma are exact relative propagation from r_h_sigma
    # of the trusted stage; rho_xx sigma is NOT folded into mobility_sigma (deferred §10). ---
    slope_sigma_raw_ohm_per_T: float | None = None   # Stage A residual sigma (Ohm/T)
    r_h_sigma_raw: float | None = None               # Stage A: sigma_slope * thickness (m^3/C)
    slope_sigma_ohm_per_T: float | None = None       # Stage B (antisym) residual sigma (Ohm/T)
    r_h_sigma: float | None = None                   # Stage B: sigma_slope * thickness (m^3/C)
    # LINEARIZED symmetric propagation, n * sigma/|R_H|: valid only for sigma/|R_H| << 1.
    # n is a reciprocal, so the true +-1 sigma excursion is asymmetric and the upper side
    # exceeds this by 1/(1 - rel^2) -- see carrier_n_ci_low/high below for the exact one.
    carrier_n_sigma: float | None = None             # 1/m^3 (linearized, from r_h_sigma)
    mobility_sigma: float | None = None              # m^2/(V*s) (rho_xx sigma NOT folded, §10)
    sigma_zero_dof: bool = False                     # trusted stage had < 3 points (U4)
    # #20 (2026-09-02, append-only): decline reasons for Stage C. ["antisym_r_h_missing"]
    # = Stage B produced no R_H, so carrier_n/carrier_type/mobility are WITHHELD rather
    # than derived from the untrusted Stage A raw fit. Empty list = nothing withheld.
    derived_flags: list[str] = []
    # 2026-09-07 (spec §4.3): the (interpolated) median |H| (Oe) of the zero-field-masked
    # longitudinal rows AT THIS POINT's temperature -- a per-point figure, not a file-wide
    # one. mu = |R_H|/rho_xx is a zero-field statement; recording the field makes the claim
    # auditable from the output alone. None whenever rho_xx is also None (no zero-field
    # coverage at this setpoint, review round 1 Important #1).
    rho_xx_field_oe: float | None = None
    # 2026-09-07 (spec §4.2): instrument repeat-noise sigma, the same four names
    # HallTDepPoint uses so one parser reads both envelopes. A WEAKER, DIFFERENT claim
    # than the residual sigma above -- instrument noise, not fit quality. The
    # _instrument suffix is load-bearing.
    slope_sigma_instrument_ohm_per_T: float | None = None
    r_h_sigma_instrument: float | None = None
    carrier_n_sigma_instrument: float | None = None
    mobility_sigma_instrument: float | None = None
    # 2026-09-10 (spec Sec 4.1, append-only): what the r_h_unresolved decline withheld, kept
    # for inspection. None whenever nothing was withheld -- see decline_unresolved() below.
    withheld: WithheldDerived | None = None
    # 2026-09-07 (spec §4.6): field-window ladder. Rungs refit R_asym vs B over
    # |B| <= f * B_max. r_h_spread is max-min over RESOLVED rungs and is None -- never
    # 0.0 -- when fewer than two resolved. Judged against each rung's OWN sigma: narrower
    # rungs have fewer points, and comparing to the full fit's sigma makes sample size
    # look like window sensitivity.
    # Fix round 1, Minor: None (never []) when the ladder did not run, matching the
    # sibling convention (power_law_ladder in resistivity.py, cw_ladder in mag.py) so a
    # parser reading all three envelopes never has to special-case Hall.
    r_h_ladder: list[dict] | None = None
    r_h_spread: float | None = None
    # 2026-09-14 (append-only): the trusted stage's residual sigma was float noise from a
    # zero-residual fit (relative sigma < SIGMA_REL_FLOOR) or non-finite, and was set to
    # None with this as the reason. DISTINCT from sigma_zero_dof (n < 3): here the fit had
    # residual DOF to spare and the residuals still vanished.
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
    # 2026-10 (append-only): branch-resolved anomalous-Hall analysis. None unless
    # HallCfg.ahe_branch is on; then always a HallAHE, whose flags say why it is empty.
    ahe: HallAHE | None = None
    # 2026-11-19 (append-only): the headline fit's window and model. fit_bmax_T = the top
    # |B| (T) the Stage-B line was fitted over (HallCfg.fit_bmax_T, or this loop's own
    # B_max). r_h_fit_model = which line R_H is ("free_intercept" | "through_origin"); BOTH
    # are always computed on the same window, with the free fit's intercept, so the
    # difference is visible whatever was chosen. asym_intercept_ohm stays the intercept of
    # the line R_H came from (0.0 through the origin) -- the one the figures draw.
    fit_bmax_T: float | None = None
    r_h_fit_model: str | None = None
    R_H_free_intercept: float | None = None
    R_H_through_origin: float | None = None
    asym_intercept_free_ohm: float | None = None
    # Append-only: which LOOP INSTANCE this point is. Loops repeated at one temperature (a
    # second series, another excitation, a repeat hours later) are separate points, never
    # one antisymmetrisation -- see _loop_instances. loop_index counts the instances at this
    # temperature in time order from 0; n_loops_at_temperature is how many were measured
    # there (> 1 on a combined point too, see HallCfg.combine_repeat_loops). t_start_h /
    # t_end_h: first and last reading of the instance, hours after the file's first timed
    # row (None without a usable time column).
    loop_index: int = 0
    n_loops_at_temperature: int = 1
    t_start_h: float | None = None
    t_end_h: float | None = None

class Capability(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str
    applicable: bool
    reason: str = ""
    # Review D12 (additive): set only where a user input can make this capability
    # applicable -- the structured remedy (cryosweep_core.remedy) for that input. Empty
    # means nothing the user can type changes it, so a front end must not suggest one.
    remedy: dict[str, str] = {}

class HallData(BaseModel):
    model_config = ConfigDict(extra="ignore")
    probe: str = "hall"
    hall_channel: int | None = None
    thickness_m: float | None = None
    geometry_sign: int = 1
    longitudinal_source: str | None = None     # "same_file:chN" | "file:<path>:chN" | None
    points: list[HallTempPoint] = []
    capabilities: list[Capability] = []
    # 2026-09-10 (task 4b, append-only): how many leading rows HallCfg.skip_rows dropped
    # before this analysis ran. Always present -- a silent skip is the one thing the
    # design must not do, so a reader never has to be told separately what was excluded.
    skipped_rows: int = 0
    # 2026-09-14 (append-only): result-level machine-readable flags -- reasons that apply to
    # the whole result rather than to one point (e.g. FIT_QUALITY_UNAVAILABLE). Same field,
    # same meaning on HallTempDepData.
    flags: list[str] = []
    # 0.8.0-dev (append-only): where rho_xx came from -- "instrument_column" (the
    # longitudinal resistivity column, in its header's unit) or "geometry" (R*A/L from
    # RunConfig.geometry, echoed in rho_xx_geometry; flags then carries
    # rho_xx_from_resistance_and_geometry). None when no rho_xx source resolved.
    rho_xx_source: str | None = None
    rho_xx_geometry: dict | None = None
    # Append-only: the time-gap guard (StabilityCfg.max_gap_s, None = off) and the gaps it
    # acted on in the analysed rows: {row (raw-file row after the gap), t_h, gap_h}.
    max_gap_s: float | None = None
    time_gaps: list[dict] = []


def _sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()[:16] if path else ""


# ---- pure helpers ----------------------------------------------------------
def _antisymmetrize(H, R, sigma_R=None):
    """R_asym(H) = [R(+H) - R(-H)]/2 over the positive-H overlap, via interpolation
    (tolerant of non-symmetric / unevenly-spaced sweeps). Returns (H_pos, R_asym, sigma_asym).
    NOTE: on a concatenated up+down loop the same |H| appears on both branches; np.interp
    after argsort silently averages the two branches (correct for negligible-hysteresis
    samples). For a hysteretic sample the branch-separated path is _ahe_branch_analysis,
    opt-in via HallCfg.ahe_branch; it runs BESIDE this one, which stays the Stage B default.

    sigma_R (optional, per-row, Ohm) is interpolated onto the SAME Hp query grid and
    combined as sigma_asym = sqrt(sigma(+H)^2 + sigma(-H)^2)/2 -- the exact propagation
    for R_asym = [R(+H) - R(-H)]/2 with independent per-branch noise. sigma_asym is None
    whenever sigma_R is None.

    Fix round 1 (2026-09): sigma_R's own finite-mask is kept STRICTLY SEPARATE from H,R's.
    A row can carry a perfectly good resistance reading beside a missing/NaN std-dev (the
    two columns' validity does not track each other on real files), and dropping that row
    from R,H because its sigma is bad would silently move R_asym/R_H/r2/field_asym_T for a
    point Task 4 was only supposed to add a sigma family to, not re-fit. Hp and R_asym are
    therefore computed from the H,R mask alone, bit-identical to before sigma_R existed;
    sigma is interpolated from ITS OWN valid rows (mirroring hall_tempdep's fully
    independent _interp_fixed_field_curves / _interp_fixed_field_sigma_curves). If sigma
    cannot be formed at all (fewer than 2 sigma-valid rows), sigma_asym stays None -- a
    sigma problem never reaches back to move R.

    Note what that interpolation means pointwise: a SINGLE missing/NaN std-dev sitting
    between two valid ones is BACKFILLED from its neighbours, not declined at that grid
    point. So a resolved sigma_asym may contain values standing in for a reading the file
    never supplied. This is deliberate and matches hall_tempdep: instrument noise is a
    smooth, slowly varying property (on a real file the p10-p90 band is 1.5e-6 to 2.3e-6
    Ohm about a 1.9e-6 median), so a neighbour's value is a far better estimate than
    nothing -- but it IS an estimate, and a caller reasoning about which points carry a
    genuinely measured sigma should not assume every entry does."""
    H = np.asarray(H, float); R = np.asarray(R, float)
    m = np.isfinite(H) & np.isfinite(R)
    Hm, Rm = H[m], R[m]
    order = np.argsort(Hm)
    Hs, Rs = Hm[order], Rm[order]
    hi = min(Hs.max(), -Hs.min()) if Hs.size else 0.0   # symmetric overlap
    if hi <= 0:
        return np.empty(0), np.empty(0), None
    Hp = np.unique(np.abs(Hs[(Hs > 0) & (Hs <= hi)]))
    if Hp.size < 2:
        return np.empty(0), np.empty(0), None
    r_pos = np.interp(Hp, Hs, Rs)
    r_neg = np.interp(-Hp, Hs, Rs)
    s_asym = None
    if sigma_R is not None:
        S = np.asarray(sigma_R, float)
        ms = np.isfinite(H) & np.isfinite(S)          # sigma's OWN mask, never mixed with R's
        Hms, Sms = H[ms], S[ms]
        if Hms.size >= 2:
            orders = np.argsort(Hms)
            Hss, Ss = Hms[orders], Sms[orders]
            s_pos = np.interp(Hp, Hss, Ss)
            s_neg = np.interp(-Hp, Hss, Ss)
            s_asym = np.sqrt(s_pos ** 2 + s_neg ** 2) / 2.0
    return Hp, (r_pos - r_neg) / 2.0, s_asym

#: A residual slope sigma whose RELATIVE size on R_H (sigma_slope / |slope| -- thickness
#: cancels) sits below this is float noise from a zero-residual fit, not an uncertainty
#: estimate. Measured: the noiseless shipped example's whole relative-sigma population is
#: {0.0, 1.49e-8}; the smallest relative residual sigma on any real file is ~2.7e-2. 1e-6
#: sits in a gap more than three orders of magnitude wide on BOTH sides, so it is not
#: finely tuned (test_floor_is_not_finely_tuned pins that any floor in [1e-7, 1e-5]
#: declines the identical set on every file). A RELATIVE floor, never `== 0.0`: an exact-
#: zero test is itself a float-noise predicate -- on that example it would decline 19
#: points and publish the other 4 as certain to eight significant digits.
SIGMA_REL_FLOOR = 1e-6


def degenerate_residual_sigma(ssig, slope) -> bool:
    """True when a residual slope sigma is NOT an uncertainty estimate: non-finite, or
    smaller than SIGMA_REL_FLOOR relative to the slope it qualifies (a zero-slope,
    zero-sigma constant-y fit counts too: 0/0 is no estimate either). Shared by both Hall
    analyzers so the rule cannot drift between them -- the asymmetry that let one probe
    hold "absent evidence never certifies" while the other read a sigma of exactly 0.0 as
    maximally resolved is how this drifted in the first place. Read the module constant at
    call time so a test can move the floor."""
    ssig = float(ssig)
    if not np.isfinite(ssig):
        return True
    slope = abs(float(slope))
    if slope == 0.0:
        return ssig == 0.0
    return (ssig / slope) < SIGMA_REL_FLOOR


def _origin_line(B, R):
    """Least squares R = slope*B (no intercept): slope = sum(BR)/sum(B^2), residual slope
    sigma = sqrt(SSR/(n-1)/sum(B^2)) (one parameter, n-1 DOF), r2 = 1 - SSR/SS_tot about
    the mean (the same definition as the free fit, so the two r2 compare; it can be lower
    than the free fit's, and negative on data a line through 0 cannot follow)."""
    sxx = float(np.sum(B * B))
    slope = float(np.sum(B * R) / sxx)
    resid = R - slope * B
    ssr = float(np.sum(resid ** 2))
    sst = float(np.sum((R - R.mean()) ** 2))
    r2 = 1.0 - ssr / sst if sst > 0 else (1.0 if ssr == 0 else 0.0)
    sig = float(np.sqrt(ssr / (B.size - 1) / sxx)) if B.size > 1 else float("nan")
    return slope, r2, sig


def _stage_fit(H, R, thickness_m, geometry_sign, through_origin=False):
    """Linear fit R vs B (B=H/10000); returns slope (Ohm/T), r2, R_H = slope*thickness*sign.
    `through_origin` (Stage B only, HallCfg.fit_through_origin): R = slope*B, intercept 0;
    zero residual DOF then means n < 2 instead of n < 3."""
    H = np.asarray(H, float); R = np.asarray(R, float)
    m = np.isfinite(H) & np.isfinite(R)
    H, R = H[m], R[m]
    if H.size < 2 or np.ptp(H) == 0:
        return None
    B = H / _OE_PER_T
    if through_origin:
        if not np.any(B != 0):
            return None
        slope, r2o, sig_o = _origin_line(B, R)
        fit = SimpleNamespace(params={"slope": slope, "intercept": 0.0}, r2=r2o,
                              sigma={"slope": sig_o})
    else:
        fit = LinearFitModel().fit(B, R, xunit="T", yunit="Ohm")
    slope = fit.params["slope"]
    R_H = (slope * thickness_m * geometry_sign) if thickness_m else None
    out = {"slope_ohm_per_T": float(slope), "r2": float(fit.r2),
           "intercept": float(fit.params["intercept"]),
           "R_H": (float(R_H) if R_H is not None else None), "n_points": int(H.size)}
    # 2026-08-10 spec §2.1: the residual slope sigma was already computed by linregress and
    # previously discarded here. n < 3 -> zero residual DOF, linregress stderr 0.0 (measured):
    # 0.0 would assert perfect certainty, so it is None + sigma_zero_dof (U4).
    out["sigma_zero_dof"] = False
    out["sigma_degenerate"] = False
    if H.size < (2 if through_origin else 3):
        out["slope_sigma_ohm_per_T"] = None
        out["r_h_sigma"] = None
        out["sigma_zero_dof"] = True
        # Spec §4.5(a): the same zero-residual-DOF fact that makes sigma dishonest at 0.0
        # makes r2 dishonest at 1.0 -- a line through two points fits them exactly no
        # matter how noisy the underlying data is, so r2 == 1.0 here is a tautology, not
        # a measurement.
        out["r2"] = None
    else:
        ssig = float(fit.sigma["slope"])
        # A sigma the residuals could not support -- float noise from an exactly linear
        # fit, or non-finite -- is None with its reason, never a number: is_resolved reads
        # abs(0.0) < abs(R_H) as maximally resolved, which would certify a carrier density
        # from the ABSENCE of scatter. `sigma_degenerate` is distinct from `sigma_zero_dof`
        # above: that one means n < 3, this one means the residuals vanished with DOF to
        # spare. Both may be False; they never mean the same thing.
        # 2026-11-14 owner decision (CLI review Q6): a FINITE float-noise sigma is published
        # with the sigma_degenerate flag (and a warning), as VSM does; only a non-finite one,
        # which cannot be published, stays None.
        if degenerate_residual_sigma(ssig, slope):
            out["sigma_degenerate"] = True
            if not np.isfinite(ssig):
                ssig = None
        out["slope_sigma_ohm_per_T"] = ssig
        out["r_h_sigma"] = (ssig * thickness_m) if (ssig is not None and thickness_m) else None
    return out

def _carrier_n(R_H):
    if not R_H:                                   # None or 0
        return None, None
    n = 1.0 / (E_CHG * abs(R_H))
    return float(n), ("electrons" if R_H < 0 else "holes")

def _mobility(R_H, rho_xx):
    if not R_H or not rho_xx:
        return None
    return float(abs(R_H) / rho_xx)               # |R_H| * sigma = |R_H| / rho_xx


def resolved_sigma(pt):
    """The sigma the decline rule judges by, or None when there is nothing to judge.

    Spec Sec 4.1: instrument sigma where the file supports it (it is the stronger
    constraint and the one the noise warning uses), residual sigma otherwise. None when
    R_H is absent, or when NEITHER family exists -- an unquantified uncertainty is not
    evidence of a small one, so such a point is treated as unresolved (spec Sec 4.5, which
    reuses this same definition for the confidence fraction)."""
    if getattr(pt, "R_H", None) is None:
        return None
    inst = getattr(pt, "r_h_sigma_instrument", None)
    if inst is not None:
        return inst
    return getattr(pt, "r_h_sigma", None)


def is_resolved(pt) -> bool:
    """True iff R_H's own uncertainty is strictly smaller than R_H itself (spec Sec 4.1:
    sigma >= |R_H| means the +-1 sigma interval on R_H contains zero)."""
    s = resolved_sigma(pt)
    return s is not None and pt.R_H is not None and abs(s) < abs(pt.R_H)


def decline_unresolved(pt) -> None:
    """Withhold carrier_n / carrier_type / mobility (and their sigma companions) in place
    when R_H's own sigma is not resolved (spec Sec 4.1). R_H and its sigma stay visible --
    the fit happened, and hiding it would hide the evidence for the decline. A point with
    no R_H at all is skipped here: it already carries its own decline reason
    (antisym_r_h_missing), and spec Sec 4.1 says it keeps that reason rather than gaining
    a second one. Shared by both Hall analyzers -- HallTempPoint and HallTDepPoint carry
    the identical field set this function touches."""
    if pt.R_H is None or is_resolved(pt):
        return
    pt.withheld = WithheldDerived(carrier_n=pt.carrier_n, carrier_type=pt.carrier_type,
                                  mobility=pt.mobility)
    pt.carrier_n = pt.carrier_type = pt.mobility = None
    pt.carrier_n_sigma = pt.mobility_sigma = None
    pt.carrier_n_sigma_instrument = pt.mobility_sigma_instrument = None
    pt.derived_flags = [*pt.derived_flags, "r_h_unresolved"]


#: Below this sign confidence a published carrier type is a coin the reader should see.
#: Not a decline threshold: the sigma >= |R_H| rule (Phi(1) = 0.841) stands unchanged.
SIGN_CONFIDENCE_WARN = 0.95

#: The linearized symmetric carrier_n_sigma understates the exact upper bound by exactly
#: 1/(1 - rel^2), rel = sigma/|R_H|. DERIVED, not tuned: n = n0/(1 -+ rel) exactly, so the
#: exact upper excursion is n0/(1 - rel) while the symmetric one is n0(1 + rel), and their
#: ratio is 1/((1 - rel)(1 + rel)) = 1/(1 - rel^2). "Materially understates" is taken as
#: that ratio exceeding 1.1, i.e. rel > sqrt(1 - 1/1.1) = 0.3015.
LINEARIZED_UNDERSTATEMENT_MAX = 1.1
CARRIER_N_SIGMA_LINEARIZED = "carrier_n_sigma_linearized"


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def annotate_carrier_uncertainty(pt) -> None:
    """A sign claim and a reciprocal are not a symmetric error bar. Called on every point
    AFTER decline_unresolved, by both analyzers, with the SAME sigma the decline judged by
    (resolved_sigma) -- so a point can never be resolved on one sigma and sign-scored on
    another. Measured on the real Hall file (channel 1, temperature-dependent): published
    points span relative sigma 0.721-0.997, median 0.905, at which the carrier sign has a
    13.5 % chance of being wrong and the reported symmetric carrier_n_sigma/n of 0.91
    understates the true upper excursion, which is 10.5x n0.

    * carrier_sign_confidence = Phi(|R_H|/sigma): the probability the published sign is
      right, published wherever carrier_type is.
    * carrier_n_ci_low/high = 1/(e(|R_H| +- sigma)): the EXACT +-1 sigma transform of the
      reciprocal, not a propagation. Both None when sigma >= |R_H| -- but that point was
      already declined: carrier_n_ci_high diverges precisely as sigma -> |R_H|, so the
      existing sigma >= |R_H| decline rule already IS "the upper bound on n becomes
      unbounded". No new threshold is added here.
    * CARRIER_N_SIGMA_LINEARIZED in derived_flags when the symmetric propagation
      materially understates the exact upper bound (see LINEARIZED_UNDERSTATEMENT_MAX).
    carrier_n_sigma itself is unchanged: it is the linearized symmetric propagation and
    stays documented as such."""
    if pt.carrier_type is None or not pt.R_H:
        return
    sig = resolved_sigma(pt)
    if sig is None:
        return                       # cannot happen for a published point; never guess
    a, s = abs(pt.R_H), abs(sig)
    if s >= a:
        return                       # already declined -- see decline_unresolved
    # s == 0 only on a float-noise sigma, published with sigma_degenerate (Q6): the
    # confidence is then formally 1 and the flag + warning say what that is worth
    pt.carrier_sign_confidence = float(_norm_cdf(a / s)) if s > 0 else 1.0
    pt.carrier_n_ci_low = float(1.0 / (E_CHG * (a + s)))
    pt.carrier_n_ci_high = float(1.0 / (E_CHG * (a - s)))
    rel = s / a
    if 1.0 / (1.0 - rel ** 2) > LINEARIZED_UNDERSTATEMENT_MAX:
        pt.derived_flags = [*pt.derived_flags, CARRIER_N_SIGMA_LINEARIZED]


def sign_confidence_warning(points) -> str | None:
    """One warning when the MAJORITY of a result's published carrier types sit below
    SIGN_CONFIDENCE_WARN, naming the median so the number is on the surface."""
    conf = sorted(p.carrier_sign_confidence for p in points
                  if p.carrier_sign_confidence is not None)
    if not conf:
        return None
    low = sum(1 for c in conf if c < SIGN_CONFIDENCE_WARN)
    if low * 2 <= len(conf):
        return None
    med = float(np.median(conf))
    return (f"{low}/{len(conf)} published carrier types have a sign confidence below "
            f"{SIGN_CONFIDENCE_WARN:.2f} (median {med:.2f}, i.e. Phi(|R_H|/σ) with the same "
            f"σ the decline judges by) — the carrier SIGN is itself uncertain on most "
            f"points, not only the density")


#: Result-level flag: no published point carried a finite r2, so the fit ceiling could
#: not be established. Annotates and caps; never revokes (see hall_confidence).
FIT_QUALITY_UNAVAILABLE = "fit_quality_unavailable"


def same_bridge_warning(hc) -> str | None:
    """`--long-channel` equal to `--hall-channel`, in the SAME file, means rho_xx is read
    from the transverse (Hall) wiring: mu = |R_H|/rho_xx then divides by the Hall
    channel's own resistance, not by a longitudinal resistivity. Measured on the real
    Hall file: median mobility 0.008734 against 0.0002382 m^2/Vs from the longitudinal
    bridge -- a factor of 37 -- with `mobility applicable: true` and no warning at all.
    Warn, do not decline: a user may have a genuine reason (a single-bridge arrangement,
    a deliberate check), and a declined number cannot be inspected. A --long-file with the
    same channel NUMBER is a different file and a different bridge, so it is not this."""
    if (hc.longitudinal_channel is None or hc.longitudinal_file
            or hc.longitudinal_channel != hc.hall_channel):
        return None
    ch = hc.hall_channel
    return (f"--long-channel {ch} is the same bridge as --hall-channel {ch}: rho_xx is "
            f"being read from the TRANSVERSE (Hall) wiring, so mobility = |R_H|/rho_xx "
            f"divides by the Hall channel's own resistance, not by a longitudinal "
            f"resistivity — supply the longitudinal bridge (or --long-file) unless this "
            f"is intended")


def published_r2s(points) -> list[float]:
    """The r2 values the `fit` ceiling averages: finite, and from points that actually
    PUBLISHED a carrier density. A declined point contributes nothing to the published
    result, so its r2 must not move the published result's fit ceiling -- but r2 STAYS on
    the point itself: sigma and r2 are different claims and are never conflated; this is
    only about what the aggregate averages. A non-finite r2 (a constant-y channel: ss_tot
    is zero) is no evidence either, not a number that happens to be nan."""
    return [float(p.r2) for p in points
            if p.carrier_n is not None and p.r2 is not None and np.isfinite(p.r2)]


def hall_confidence(fit_quality: float | None, resolved_fraction: float,
                     confidence_min: float) -> tuple[str, float, list[str]]:
    """Spec Sec 4.5: confidence = min(fit quality, resolved fraction) -- two ceilings, and
    a result cannot be more trustworthy than either. Shared by both Hall analyzers so the
    rule cannot drift between them the way it did before this helper existed: Task 6 wrote
    the same four lines twice, and hall_tempdep's copy hardcoded "ok if conf >= 0.5"
    instead of reading confidence_min from RunConfig the way hall.py's copy (and every
    other confidence_min consumer) already did -- harmless at the default of 0.5, but it
    silently forked which threshold a raised --confidence-min actually moved.

    2026-09-14: `fit_quality` is None (or non-finite) when no published point carries an
    r2 -- absent BY CONSTRUCTION for the one-pair-per-temperature protocol (138/138 points
    on the real Hall file, 130/130 on the shipped subset), so not an edge case. Both
    callers used to substitute 1.0, scoring the absence of fit evidence as a PERFECT fit
    while the envelope beside it reported `fit: None`. Substituting 0.0 is the same
    conflation inverted: min() makes it absorbing, so confidence would pin at exactly 0.0
    on every such file and erase the informative `resolved` term -- against this repo's
    own convention (power_law_n_spread is None, never 0.0, plus a flag that annotates
    without revoking). So: the fit term is DROPPED from the min, confidence is the
    remaining ceiling, the status is CAPPED at low_confidence (absent evidence can never
    certify `ok`), and FIT_QUALITY_UNAVAILABLE is returned for the caller to publish.
    Changed here, once, so the rule cannot fork again."""
    flags: list[str] = []
    if fit_quality is None or not np.isfinite(fit_quality):
        conf = float(resolved_fraction)
        flags.append(FIT_QUALITY_UNAVAILABLE)
        return "low_confidence", conf, flags
    conf = float(min(fit_quality, resolved_fraction))
    status = "ok" if conf >= confidence_min else "low_confidence"
    return status, conf, flags


def degenerate_sigma_warning(points) -> str | None:
    """One warning for the points whose residual sigma is float noise (owner decision Q6,
    2026-11-14: published, flagged, said out loud). Also tags each such point."""
    # only where the residual sigma is the one the decline judged by: with an instrument
    # sigma on the point, that sigma decides and the residual one is not quoted
    deg = [p for p in points if getattr(p, "sigma_degenerate", False)
           and getattr(p, "r_h_sigma", None) is not None
           and getattr(p, "r_h_sigma_instrument", None) is None]
    for p in deg:
        if "sigma_degenerate" not in p.derived_flags:
            p.derived_flags = [*p.derived_flags, "sigma_degenerate"]
    if not deg:
        return None
    return (f"{len(deg)}/{len(points)} R_H point(s) carry a residual σ at the float-noise "
            f"floor (relative σ < {SIGMA_REL_FLOOR:g}): the input has no scatter there, so "
            "σ_stat and the carrier-sign confidence derived from it are not uncertainty "
            "estimates (flag sigma_degenerate)")


def fit_quality_unavailable_warning(points, n_published: int) -> str:
    """Why no r2 reached the fit ceiling, in the reader's terms."""
    n_zero_dof = sum(1 for p in points if getattr(p, "sigma_zero_dof", False))
    n_nonfinite = sum(1 for p in points
                      if p.r2 is not None and not np.isfinite(p.r2))
    why = []
    if n_zero_dof:
        why.append(f"{n_zero_dof} of {len(points)} points fit through fewer than three "
                   f"antisymmetrized points, where r² is undefined")
    if n_nonfinite:
        why.append(f"{n_nonfinite} carry a non-finite r² (constant signal)")
    if not n_published:
        why.append("no point published a carrier density")
    return (f"fit quality could not be established: none of the {n_published} published "
            f"point(s) carries a usable r² ({'; '.join(why) or 'no r² available'}) — "
            f"confidence rests on the resolved fraction alone and the status is capped at "
            f"low_confidence")


_LADDER_FRACTIONS = (1.00, 0.75, 0.50, 0.25)
_LADDER_MIN_POINTS = 5
#: Floor on the spread, RELATIVE to |R_H| of the full-window rung, so float noise on exact
#: data cannot trip the flag. Relative, not absolute: R_H spans many decades across samples
#: and an absolute floor would be a different rule at each scale (the TTO kappa_ph floor is
#: absolute only because its quantity, an exponent, is already dimensionless).
#: Pinned 2026-09-07 by measurement on the real Hall file: 3*sigma, not the floor, is the
#: binding term at every one of the file's 9 temperatures -- spread/(3*sig_max) ratios ran
#: 0.003-0.087, nowhere near either term, so `window_sensitive` is quiet across the whole
#: file (spec §4.6 expected it "quiet except possibly at 200/300 K"; measurement corrects
#: that to quiet everywhere -- see test_real_file_ladder_is_quiet). The floor exists to
#: backstop the degenerate case 3*sigma cannot cover: an exactly-linear fit where BOTH
#: sigma and spread collapse toward float noise together (the straight synthetic fixture,
#: spread ~1e-23 against a 3-sigma of ~1e-16 -- 3-sigma alone already wins there too, but
#: not by construction). The flag's verdict is identical for any floor from 0.005 to 0.5 on
#: both synthetic fixtures and the real file (test_ladder_floor_is_not_finely_tuned).
_LADDER_REL_FLOOR = 0.05


def _r_h_ladder(Hp, R_asym, S_asym, thickness_m, geometry_sign, through_origin=False):
    """Refit R_asym vs B over |B| <= f*B_max for f in _LADDER_FRACTIONS. Returns
    (rungs, spread, flags). spread is max-min over RESOLVED rungs, None (never 0.0) when
    fewer than two resolve.

    RULING (controller audit item 3, 2026-09-07; fix round 1, Important #1): a rung's own
    sigma is judged by calling the SAME `resolved_sigma()`/`is_resolved()` this module
    already uses to decide whether a whole point's R_H is resolved -- not a textual
    reimplementation of their precedence. A rung is a bare `_stage_fit` dict, not a
    HallTempPoint, so it has no `r_h_sigma_instrument` attribute to read; a lightweight
    `SimpleNamespace` carrying the three attributes those two functions actually read
    (R_H, r_h_sigma, r_h_sigma_instrument) is passed through them instead. This is not
    cosmetic: fix round 1 found the first version re-derived the identical precedence
    inline, so nothing enforced the two stayed in sync -- if `is_resolved`'s comparison,
    its zero-sigma handling, or its "neither family available" fallback ever changes, a
    hand-rolled copy would not follow, silently. Routing through the real functions closes
    that gap with no behaviour change (same values in, same verdict out).

    MEASURED on the real Hall file before choosing instrument-preferred over residual-only
    (the audit's two options): the rules are NOT equivalent. Residual sigma excluded ZERO
    rungs at every one of the file's 9 temperatures; instrument sigma excluded the f=0.25
    rung at 2-50 K and both f<=0.5 rungs at 100-300 K (e.g. T=100 K, f=0.25: R_H=7.58e-12,
    residual sigma 6.25e-12 [resolved] vs instrument sigma 2.91e-11 [not]). A residual-only
    rule would report every narrow rung "resolved" on a file whose points the point-level
    rule sometimes calls unresolved -- the same word backed by weaker evidence.

    "ladder_thin" (fix round 1, Important #2): at the three temperatures above where
    instrument sigma excludes BOTH narrower rungs, `good` holds exactly the two WIDEST
    windows -- the least-different pair the ladder can compare, sitting right at the
    `ladder_incomplete` floor of two. `window_sensitive`'s absence there is real (verified:
    even folding the excluded rungs back in, 3*sigma still grows faster than the spread
    does), but it is a verdict over half the window range, not the full f=1.00->0.25 span
    the other six points get -- and nothing distinguished the two before this flag. On a
    noisier sample MORE points would fall to two rungs, so the ladder would read quieter
    exactly as the data gets worse; that anti-correlation is worth flagging even though it
    does not change today's verdict on this file.
    """
    rungs, flags = [], []
    if Hp.size == 0:
        return rungs, None, ["ladder_incomplete"]
    bmax = float(np.max(np.abs(Hp)))
    for f in _LADDER_FRACTIONS:
        m = np.abs(Hp) <= f * bmax * (1 + 1e-12)
        if m.sum() < _LADDER_MIN_POINTS or np.unique(np.abs(Hp[m])).size < 2:
            continue
        fit = _stage_fit(Hp[m], R_asym[m], thickness_m, geometry_sign,
                         through_origin=through_origin)
        if fit is None or fit["R_H"] is None:
            continue
        sig_inst = None
        if S_asym is not None:
            ssig_i = slope_sigma_ols(Hp[m] / _OE_PER_T, S_asym[m], through_origin=through_origin)
            if ssig_i is not None and thickness_m:
                sig_inst = float(ssig_i * thickness_m)
        # The real is_resolved()/resolved_sigma() -- not a look-alike -- via a stand-in
        # carrying only the attributes those two functions read.
        rung_pt = SimpleNamespace(R_H=fit["R_H"], r_h_sigma=fit.get("r_h_sigma"),
                                  r_h_sigma_instrument=sig_inst)
        sig = resolved_sigma(rung_pt)
        unresolved = not is_resolved(rung_pt)
        # Task 8: which family backed this rung's sigma -- exported verbatim in the
        # sibling .hall_ladder.csv so a reader is never left to guess from magnitude.
        # Same precedence resolved_sigma() applies (instrument preferred): sig_inst is
        # None whenever this window's rung had no usable instrument sigma at all.
        # Fix round 1 (Minor): keyed off `sig` itself, not off sig_inst alone -- a window
        # can drop below _stage_fit's own n<3 floor internally (its isfinite mask can
        # discard positions this loop's cruder window-count already accepted), leaving
        # BOTH families None. Calling that "residual" would claim a family was tried and
        # came back empty, which is not what happened; sigma_kind is None whenever
        # neither family produced a number.
        if sig is None:
            sigma_kind = None
        else:
            sigma_kind = "instrument" if sig_inst is not None else "residual"
        rungs.append({"f": f, "R_H": fit["R_H"], "sigma": sig, "sigma_kind": sigma_kind,
                      "r2": fit["r2"], "n_points": fit["n_points"], "unresolved": unresolved})
    good = [r for r in rungs if not r["unresolved"]]
    if len(good) < 2:
        # A rung whose own sigma is unresolved is not a measurement, and several such rungs
        # agree with each other for the wrong reason -- the resistivity precedent, where
        # bound-pinned rungs faked a window-stable exponent. They stay IN the ladder
        # carrying unresolved: True, so nothing is hidden.
        return rungs, None, ["ladder_incomplete"]
    vals = [r["R_H"] for r in good]
    spread = float(max(vals) - min(vals))
    sig_max = max(abs(r["sigma"]) for r in good)
    full = next((r for r in good if r["f"] == 1.00), good[0])
    floor = _LADDER_REL_FLOOR * abs(full["R_H"])
    if spread > max(3.0 * sig_max, floor):
        flags.append("window_sensitive")
    if len(good) == 2:
        # The spread rests on the two WIDEST windows only -- the minimum before
        # ladder_incomplete would fire instead, and the least-different pair available.
        # Distinct from ladder_incomplete (fewer than two): here a spread IS reported, but
        # over half the window range, not the full ladder every other point compares.
        flags.append("ladder_thin")
    return rungs, spread, flags


# Review round 1 (2026-09-07), Important #3: `derived_flags` tokens for the two distinct
# ways a longitudinal source can fail to produce rho_xx. Never collapse them into one
# message -- "channel missing" means the user pointed at data that isn't there; "no zero
# field" means the data exists but never sat near H=0.
_RHO_XX_CHANNEL_MISSING = "rho_xx_channel_missing"
_RHO_XX_NO_ZERO_FIELD = "rho_xx_no_zero_field"
# KNOWN-ISSUES 52: the column exists but its header unit is not a recognised resistivity
# unit -- decline rather than assume Ohm-m (an Ohm-cm column read as Ohm-m is 100x off).
_RHO_XX_UNIT_UNKNOWN = "rho_xx_unit_unrecognized"

def _long_rho_xx(df, cmap, long_channel, long_df, long_cmap, cfg):
    """Return (T -> (rho_xx, field_oe) | (None, None) callable, decline reason), or
    (None, reason) if no callable could be built at all.

    rho_xx is the ZERO-FIELD longitudinal resistivity, evaluated PER TEMPERATURE (spec
    §4.3): mu = |R_H|/rho_xx is a zero-field statement, and on a magnetoresistive channel
    the field-averaged value is a different quantity. Measured on the real Hall file at
    2 K: the old loop-averaged rho_xx was 1.493x the zero-field value -- the SAME ratio
    read as "49% above" from the zero-field side and "33% low" for mu from the
    loop-averaged side (not two independent measurements); 21% low for mu at 10 K; and
    the reported rho_xx was non-monotonic in T (2 K above 5 K).

    A setpoint with no zero-field row of its own must decline rather than receive a
    different setpoint's value. Review round 1 Important #1 measured the old
    file-wide-only decline handing a 10 K point 50 K's zero-field rho_xx outright
    (np.interp's CLAMP past the zero-field grid's actual range), 3x wrong, with
    rho_xx_field_oe=0.0 stamped as if a real zero-field row existed at 10 K -- a
    fabricated number wearing a provenance stamp, exactly what this project's rules exist
    to prevent. The returned callable therefore refuses (returns (None, None)) whenever
    the NEAREST zero-field temperature node sits farther than HallCfg.temp_interval
    (config.py, default 1.0 K) from the query -- ruling, not my first pass: that first cut
    used StabilityCfg.drift_max["temperature"] (0.25 K), which is the WRONG quantity here.
    drift_max describes how much the INSTRUMENT is allowed to drift while HOLDING one
    setpoint; it says nothing about how close a longitudinal row must sit to count as
    measuring the SAME temperature as a Hall-channel setpoint, and at 0.25 K it would
    decline legitimately-matched rows (a 2 K setpoint whose longitudinal rows sit at
    2.3 K is a normal file, not a defect). temp_interval is this probe's own declared
    temperature resolution -- the same spacing `_interp_fixed_field_curves` already grids
    fixed-field curves at, and user-settable via --temp-interval, so a coarser real
    sequence widens it without a new flag. The nearest-node check subsumes any separate
    "within the grid span" test: a query outside the grid has an endpoint as its nearest
    node, and if that endpoint is within tolerance the clamp is returning a genuinely
    nearby measurement, which is the honest case (a query strictly BETWEEN two zero-field
    points that both sit farther than temp_interval away -- e.g. two held setpoints with
    a wide gap between them -- declines too, not just off-grid queries).

    The |H| < ZERO_FIELD_OE mask is the same convention resistivity's RRR endpoints use,
    with one difference worth stating exactly: resistivity masks a SEGMENT's setpoint
    field, one value per ramp (`resistivity.py:413`, `s.setpoint.get("field")`), while
    this masks raw per-row field readings directly. Coupled in spirit, not byte-for-byte.

    `reason` is None on success (a callable was returned), else one of
    _RHO_XX_CHANNEL_MISSING (the resistivity/temperature/field column isn't present at
    all -- e.g. --long-channel points at a bridge with no data), _RHO_XX_UNIT_UNKNOWN (the
    column's header unit is not a recognised resistivity unit; the returned rho_xx is
    always Ohm*m, converted from Ohm-m / Ohm-cm / ... by io.columns.rho_factor), or
    _RHO_XX_NO_ZERO_FIELD (the columns exist but not one row anywhere satisfies the mask).
    Important #3: keep
    these apart, so a wrong --long-channel doesn't get diagnosed as a physics finding. A
    per-setpoint decline (file-wide success, but THIS temperature isn't covered) is
    signalled by the callable's own (None, None) return, not by this reason.
    """
    if long_channel is None:
        return None, None
    src_df, src_cmap = (long_df, long_cmap) if long_df is not None else (df, cmap)
    if "temperature" not in src_cmap.logical or "field" not in src_cmap.logical:
        return None, _RHO_XX_CHANNEL_MISSING
    rho, source, reason = _long_rho_array(src_df, src_cmap, long_channel, cfg)
    if rho is None:
        return None, reason
    T = pd.to_numeric(src_df[src_cmap.logical["temperature"]], errors="coerce").to_numpy(float)
    H = pd.to_numeric(src_df[src_cmap.logical["field"]], errors="coerce").to_numpy(float)
    m = (np.isfinite(T) & np.isfinite(rho) & (rho > 0)
         & np.isfinite(H) & (np.abs(H) < _ZERO_FIELD_OE))
    if m.sum() < 1:
        return None, _RHO_XX_NO_ZERO_FIELD   # DECLINE: no zero-field rho_xx exists in this file
    Tg, Rg, Hg = T[m], rho[m], H[m]
    order = np.argsort(Tg)
    Tg, Rg, Hg = Tg[order], Rg[order], Hg[order]
    uT = np.unique(Tg)
    uR = np.array([Rg[Tg == t].mean() for t in uT])
    uH = np.array([float(np.median(np.abs(Hg[Tg == t]))) for t in uT])
    # HallCfg.temp_interval, NOT StabilityCfg.drift_max["temperature"] -- see the
    # docstring above for why (drift_max is instrument-hold noise, not "same setpoint").
    tol = cfg.hall.temp_interval
    def rho_and_field_at(temp):
        nearest = uT[int(np.argmin(np.abs(uT - temp)))]
        if abs(nearest - temp) > tol:
            return None, None     # DECLINE: no zero-field row within temp_interval of this setpoint
        return float(np.interp(temp, uT, uR)), float(np.interp(temp, uT, uH))
    rho_and_field_at.source = source          # "geometry" | "instrument_column"
    return rho_and_field_at, None


def _long_rho_array(src_df, src_cmap, long_channel, cfg):
    """(rho_xx[Ohm*m] per row | None, source, decline reason) for the longitudinal channel.

    Same precedence as the resistivity probe (resistivity._bridge_rho_ex): complete user
    geometry (RunConfig.geometry) + the channel's resistance column -> R*A/L ("geometry");
    else its resistivity column in the unit its header names ("instrument_column"); else
    decline -- _RHO_XX_UNIT_UNKNOWN for a column whose unit is unknown, otherwise
    _RHO_XX_CHANNEL_MISSING. Never a guessed geometry, never an assumed Ohm-m."""
    rk, Rk = f"resistivity_ch{long_channel}", f"resistance_ch{long_channel}"
    a_over_l = cfg.geometry.a_over_l_m()
    if a_over_l is not None and Rk in src_cmap.logical:
        R = pd.to_numeric(src_df[src_cmap.logical[Rk]], errors="coerce").to_numpy(float)
        return R * a_over_l, "geometry", None
    if rk not in src_cmap.logical:
        return None, None, _RHO_XX_CHANNEL_MISSING
    to_ohm_m = rho_factor(src_cmap.unit.get(rk), UNIT_OHM_M)
    if to_ohm_m is None:
        return None, None, _RHO_XX_UNIT_UNKNOWN
    rho = pd.to_numeric(src_df[src_cmap.logical[rk]], errors="coerce").to_numpy(float)
    return rho * to_ohm_m, "instrument_column", None


def rho_xx_provenance(rho_fn, cfg):
    """(rho_xx_source, rho_xx_geometry echo | None, result flags) for both Hall analyzers."""
    source = getattr(rho_fn, "source", None)
    if source == "geometry":
        return source, cfg.geometry.echo(), ["rho_xx_from_resistance_and_geometry"]
    return source, None, []


# Review round 1, Important #2: the mobility capability's decline reason must name the
# ACTUAL cause. `longitudinal_source` is stamped from the requested channel/file before
# `_long_rho_xx` ever runs, so "no longitudinal channel/file supplied" was self-
# contradicting whenever a source WAS supplied but produced nothing. Shared with
# hall_tempdep.py's own _capabilities (imported there) so the two probes never drift.
#
# Review round 2, Important #1 (a regression round 1's per-point decline introduced, not
# a pre-existing gap): `rho_reason` is a FILE-LEVEL signal -- None means _long_rho_xx
# found zero-field rows SOMEWHERE -- and says nothing about whether any of them fell
# within temp_interval of an actual Hall setpoint.
#
# Review round 3: round 2's own fix over-generalised -- it reported the misalignment
# cause whenever ANY declining point carried the flag, an existential claim asserted as a
# universal one, false whenever some points declined for an unrelated reason (their rho_xx
# was fine; their R_H fit failed). It was also unreachable from hall_tempdep.py's call
# site, which passes only two arguments (HallTDepPoint has no derived_flags until Task 5),
# so that probe fell straight through to the very "carries no |H| < ... row" text round 2
# set out to remove -- just from the other probe. Restructured as a ladder, strongest
# evidence first: a file-level fact is reported outright (the two checks right below); a
# per-point cause is reported only when EVERY declining point carries it (universal claim,
# universal evidence); a mix is described as a mix rather than generalised from a subset;
# and with no per-point evidence at all -- today, hall_tempdep.py -- no per-point cause is
# asserted. Weaker and true beats specific and false. hall_tempdep.py stays on the last
# rung until Task 5 gives HallTDepPoint the same per-point flags HallTempPoint already
# has; once it can pass `points`, it climbs the ladder like hall.py already does, with no
# new logic.
def _mobility_gap_reason(long_source, rho_reason, points=None):
    if not long_source:
        return "no longitudinal channel/file supplied for rho_xx"
    if rho_reason == _RHO_XX_CHANNEL_MISSING:
        return (f"{long_source}: longitudinal resistivity/temperature/field column not found "
                f"(with a resistance column, --area-mm2 and --length-mm give rho_xx = R*A/L)")
    if rho_reason == _RHO_XX_UNIT_UNKNOWN:
        return (f"{long_source}: longitudinal resistivity column's unit is not a recognised "
                f"resistivity unit (Ohm-m, Ohm-cm, mOhm-cm, uOhm-cm); --area-mm2 and "
                f"--length-mm give rho_xx = R*A/L from its resistance column instead")
    if rho_reason == _RHO_XX_NO_ZERO_FIELD:
        return f"{long_source} carries no |H| < {_ZERO_FIELD_OE:.0f} Oe row for rho_xx"
    # rho_reason is None: the file-level check succeeded -- rho_fn resolves somewhere in
    # the file -- yet mobility is unavailable everywhere. Climb on per-point evidence, and
    # only as far as that evidence actually reaches.
    if points is not None:
        declining = [p for p in points if p.mobility is None]
        flagged = [p for p in declining
                   if _RHO_XX_NO_ZERO_FIELD in p.derived_flags
                   or _RHO_XX_CHANNEL_MISSING in p.derived_flags]
        if declining and len(flagged) == len(declining):
            # every mobility-less point's own rho_xx missed temp_interval: a universal
            # claim, backed by universal evidence.
            return (f"{long_source} has zero-field rows, but none fall within "
                    f"temp_interval of any Hall setpoint's temperature")
        if flagged:
            # only SOME do -- naming that one cause for all of them would assert something
            # untrue of the rest, which failed for a different, unestablished reason.
            return (f"{long_source}: some setpoints have no temp_interval-aligned "
                    f"zero-field rho_xx row, the rest failed for a different reason")
    # No points supplied (hall_tempdep.py, pending Task 5) or none of the declining points
    # carry an rho_xx-specific flag: there is no per-point evidence to name a cause from.
    return (f"{long_source}: mobility did not resolve at any setpoint "
            f"(cause not established per point)")


def _capabilities(points, has_thickness, long_source, rho_reason=None,
                  ahe_requested=False) -> list[Capability]:
    any_anti = any(p.antisymmetrized for p in points)
    any_RH = any(p.R_H is not None for p in points)
    # 2026-09-10 (fix round 1): any_RH used to be an accurate proxy for "carrier_n is
    # published somewhere" -- decline_unresolved() broke that equivalence on purpose (R_H
    # stays; carrier_n does not), which left carrier_concentration's `applicable` stale: a
    # fully noise-dominated file could report applicable=True while publishing carrier_n
    # on ZERO points. Key it on the live field instead, same as `mobility` already does.
    any_n = any(p.carrier_n is not None for p in points)
    any_mu = any(p.mobility is not None for p in points)
    return [
        Capability(name="hall_coefficient", applicable=any_RH,
                   reason="Stage A/B R_xy(B) line fits with thickness" if any_RH
                   else ("thickness required for R_H (slope-only)" if not has_thickness
                         else "no field loop could be fit"),
                   remedy=({} if any_RH or has_thickness else remedy_for("hall_thickness"))),
        Capability(name="antisymmetrization", applicable=any_anti,
                   reason="field loops contain both +H and -H" if any_anti
                   else "no loop spans both field signs; Stage B skipped"),
        Capability(name="carrier_concentration", applicable=any_n,
                   reason="n = 1/(e|R_H|) from Stage B" if any_n
                   else ("needs R_H" if not any_RH
                         else "R_H resolved, but every point's sigma >= |R_H| "
                              "(r_h_unresolved) -- see point.withheld")),
        Capability(name="mobility", applicable=any_mu,
                   reason=f"mu = |R_H|/rho_xx ({long_source})" if any_mu
                   else _mobility_gap_reason(long_source, rho_reason, points),
                   remedy=({} if any_mu or long_source else remedy_for("long_channel"))),
        _ahe_capability(points, has_thickness, ahe_requested),
    ]


#: derived_flags tokens for loop instances (see _loop_instances / _combine_repeat_loops)
REPEAT_LOOP = "repeat_loop_at_temperature"
REPEAT_COMBINED = "repeat_loops_combined"
REPEAT_OFFSET_MISMATCH = "repeat_loops_offset_mismatch"
ONE_SIDED_JOINED = "one_sided_sweeps_joined"
REPEAT_EXCITATION_MISMATCH = "repeat_loops_excitation_mismatch"
#: |mean even-part difference| <= this x its standard error counts as "agree within noise"
_COMBINE_K = 3.0
#: excitation medians further apart than this ratio are different measurements
_COMBINE_EXC_RATIO = 1.1


def _loop_instances(withT, labels, T, H, chunk, tol_k):
    """Group field segments into LOOP INSTANCES: temperature cluster x contiguous run.

    Grouping by clustered temperature alone merged every loop ever measured at a setpoint
    into one antisymmetrisation. Loops measured under different conditions
    (another excitation current, hours apart) were merged, which can move Stage B R_H by an
    order of magnitude, and rows logged before the contacts settled could join a loop
    measured hours later.

    Walking the segments in row order, a segment STARTS A NEW INSTANCE of its cluster when
    any of these lies between it and the previous segment of that cluster:
      * a field segment at another temperature (another loop was measured in between);
      * a time gap (detect/gaps.py; the two are in different gap chunks);
      * a temperature excursion: a row between the two more than tol_k from the setpoint
        (HallCfg.temp_interval; the sample left the setpoint and came back).
    Two loops back to back at one setpoint with none of these between them are one
    continuous measurement and stay one instance -- the previous behaviour.

    One exception, so that a loop measured in pieces is still analysable: two consecutive
    instances of a temperature in the SAME gap chunk (no time gap between them) are joined
    again when at least one of them does not reach both field signs on its own (|B| beyond
    _ZERO_FIELD_OE on each side). A one-sided sweep cannot be antisymmetrised alone; its
    same-session partner is the only way to an R_H, and pairing them is what the analysis
    always did (e.g. a -B half-loop, other temperatures, then the +B half). Two complete
    loops are never joined, and nothing is ever joined across a time gap. A joined instance
    is returned with joined=True and flagged one_sided_sweeps_joined.

    Returns [(label, [segments in row order], joined), ...] sorted by (label, time); the
    position of an instance among its label's instances is its loop_index.
    """
    groups: dict = {}
    order: list = []
    last_label = None
    prev_end: dict = {}
    for (s, _t), lab in zip(withT, labels):
        if not np.isfinite(lab):
            continue
        lab = float(lab)
        lo, hi = int(s.idx.min()), int(s.idx.max())
        if lab not in prev_end:
            new = True
        elif last_label != lab:
            new = True
        else:
            pe = prev_end[lab]
            between = T[pe + 1:lo] if lo > pe + 1 else np.empty(0)
            between = between[np.isfinite(between)]
            new = (chunk[min(lo, len(chunk) - 1)] != chunk[min(pe, len(chunk) - 1)]
                   or bool(between.size and np.max(np.abs(between - lab)) > tol_k))
        if new:
            key = (lab, sum(1 for k in order if k[0] == lab))
            order.append(key)
            groups[key] = []
        else:
            key = next(k for k in reversed(order) if k[0] == lab)
        groups[key].append(s)
        prev_end[lab] = max(hi, prev_end.get(lab, hi))
        last_label = lab

    def two_sided(segs):
        h = np.concatenate([H[s.idx] for s in segs])
        h = h[np.isfinite(h)]
        return bool(h.size) and h.max() > _ZERO_FIELD_OE and h.min() < -_ZERO_FIELD_OE

    out = []
    for k in sorted(order):
        segs = groups[k]
        prev = out[-1] if out and out[-1][0] == k[0] else None
        if prev is not None:
            p_end = max(int(s.idx.max()) for s in prev[1])
            c_start = min(int(s.idx.min()) for s in segs)
            same_chunk = chunk[min(p_end, len(chunk) - 1)] == chunk[min(c_start, len(chunk) - 1)]
            if same_chunk and not (two_sided(prev[1]) and two_sided(segs)):
                out[-1] = (k[0], prev[1] + segs, True)
                continue
        out.append((k[0], segs, False))
    return out


def _even_part(H, R, idx):
    """Even-in-B part E(|B|) = [R(+B) + R(-B)]/2 of one instance on its own positive |B|
    grid (same interpolation as _antisymmetrize), or None without both field signs."""
    Hh, Rr = np.asarray(H[idx], float), np.asarray(R[idx], float)
    m = np.isfinite(Hh) & np.isfinite(Rr)
    Hs, Rs = Hh[m], Rr[m]
    if Hs.size < 4:
        return None
    o = np.argsort(Hs)
    Hs, Rs = Hs[o], Rs[o]
    hi = min(Hs.max(), -Hs.min())
    if hi <= 0:
        return None
    Hp = np.unique(Hs[(Hs > 0) & (Hs <= hi)])
    if Hp.size < 2:
        return None
    return Hp, (np.interp(Hp, Hs, Rs) + np.interp(-Hp, Hs, Rs)) / 2.0


def _even_parts_agree(a, b) -> bool:
    """Do two instances' even parts differ only by noise? D(|B|) = E_a - E_b on the common
    |B| range (E_b interpolated onto a's grid). The even magnetoresistance of one sample at
    one temperature cancels in D, so D is the offset change plus noise: agree iff
    |mean D| <= _COMBINE_K x its standard error (a relative 1e-9 floor keeps float noise
    of exactly-even synthetic data from refusing)."""
    if a is None or b is None:
        return False
    (ha, ea), (hb, eb) = a, b
    m = (ha >= hb.min()) & (ha <= hb.max())
    if m.sum() < 3:
        return False
    d = ea[m] - np.interp(ha[m], hb, eb)
    se = float(np.std(d, ddof=1) / math.sqrt(d.size))
    floor = 1e-9 * max(float(np.max(np.abs(ea))), float(np.max(np.abs(eb))))
    return abs(float(np.mean(d))) <= max(_COMBINE_K * se, floor)


def _combine_repeat_loops(instances, H, R, excitation=None):
    """HallCfg.combine_repeat_loops: join the instances at one temperature into one point
    only when (1) the instrument-reported excitation, where the file has it, is the same
    within _COMBINE_EXC_RATIO (medians), and (2) every pair's even parts agree within noise
    (_even_parts_agree) -- the same sample, contacts and excitation give the same even
    offset; a changed excitation or a re-mount does not. Loops at different excitation
    currents can have even parts that agree within noise, so (2) alone would combine them. Instances without both field signs have
    no even part and are never combined. It can only refuse, never alter a loop.
    Returns [(label, segs, n_loops, flag | None)]."""
    by_lab: dict = {}
    for lab, segs in instances:
        by_lab.setdefault(lab, []).append(segs)
    out = []
    for lab in sorted(by_lab):
        insts = by_lab[lab]
        if len(insts) == 1:
            out.append((lab, insts[0], 1, None))
            continue
        idxs = [np.concatenate([s.idx for s in segs]) for segs in insts]
        flag = None
        if excitation is not None:
            meds = [np.nanmedian(excitation[i]) if np.isfinite(excitation[i]).any() else np.nan
                    for i in idxs]
            meds = [abs(m) for m in meds if np.isfinite(m)]
            if len(meds) == len(idxs) and min(meds) > 0 and max(meds) / min(meds) > _COMBINE_EXC_RATIO:
                flag = REPEAT_EXCITATION_MISMATCH
        if flag is None:
            evens = [_even_part(H, R, i) for i in idxs]
            if not all(_even_parts_agree(a, b)
                       for k, a in enumerate(evens) for b in evens[k + 1:]):
                flag = REPEAT_OFFSET_MISMATCH
        if flag is None:
            merged = sorted((s for segs in insts for s in segs), key=lambda s: int(s.idx.min()))
            out.append((lab, merged, len(insts), REPEAT_COMBINED))
        else:
            out.extend((lab, segs, len(insts), flag) for segs in insts)
    return out


def repeat_loops_warning(points) -> str | None:
    """One warning naming the temperatures with more than one loop instance."""
    rep: dict = {}
    for p in points:
        if p.n_loops_at_temperature > 1 and REPEAT_COMBINED not in p.derived_flags:
            rep[p.temperature] = rep.get(p.temperature, 0) + 1
    comb = sorted({p.temperature for p in points if REPEAT_COMBINED in p.derived_flags})
    parts = []
    if rep:
        lst = ", ".join(f"{T:g} K x{n}" for T, n in sorted(rep.items()))
        parts.append(f"{len(rep)} temperature(s) carry more than one loop instance ({lst}): "
                     f"each instance is analysed and reported separately -- loop_index and "
                     f"t_start_h tell them apart; combine only with --combine-repeat-loops, "
                     f"which requires the excitation and the even parts to agree")
    if comb:
        parts.append(f"repeated loops COMBINED into one point at {', '.join(f'{T:g} K' for T in comb)} "
                     f"(--combine-repeat-loops; excitation and even parts agree within noise)")
    return "; ".join(parts) or None


def field_sweep_points(df, cmap, cfg, hc, thickness_m, rho_fn, rho_reason,
                       t_origin_s=None) -> list[HallTempPoint]:
    """Per-loop-instance field-sweep Hall points (Stage A raw + Stage B antisym +
    carrier/mobility), sorted by (temperature, loop_index). Pure: no I/O, no cfg mutation.
    Reused by HallAnalyzer and the temp-dep dual-method block. t_origin_s: time origin of
    t_start_h/t_end_h (default: the first timed row of df)."""
    T = pd.to_numeric(df[cmap.logical["temperature"]], errors="coerce").to_numpy(float)
    H = pd.to_numeric(df[cmap.logical["field"]], errors="coerce").to_numpy(float)
    Rxy = pd.to_numeric(df[cmap.logical[f"resistance_ch{hc.hall_channel}"]], errors="coerce").to_numpy(float)
    # SP-#2: same-file longitudinal resistance column (for per-T R_xx(B) field sweep)
    long_ch = hc.longitudinal_channel
    lkey = f"resistance_ch{long_ch}" if long_ch is not None else None
    Rxx_all = (pd.to_numeric(df[cmap.logical[lkey]], errors="coerce").to_numpy(float)
               if lkey is not None and lkey in cmap.logical else None)
    # 2026-09-07 (spec §4.2): per-row instrument sigma of the Hall channel's resistance,
    # same estimator hall_tempdep uses. None (never a shaky number) when the std column,
    # resistance or resistivity column is absent, or the R/rho ratio isn't constant.
    sigma_row = row_sigma_R(df, cmap, hc.hall_channel)
    tstamp = _time_seconds(df) if hc.ahe_branch else None
    fsegs = [s for s in segment_sweeps(df, cmap, cfg) if s.swept.name == "field"]
    # KNOWN-ISSUES #19 (2026-09-02): a held temperature is decided ACROSS segments, not
    # per segment. round(T, 1) bins to a grid, and every grid has edges: on the real Hall
    # file the 200 K loop arrived as segments at 199.8521 / 199.9904 / 199.9945 K, which
    # straddled the 199.9/200.0 edge and split into a 46-point fragment (R_H None) beside
    # the real 136-point group. cluster_field_setpoints single-link-clusters the setpoints
    # actually present (no edges to straddle), then labels each cluster with
    # setpoint_key(cluster median) — cluster to GROUP, round to LABEL, same as the VSM
    # field-setpoint fix (3d722ff). abs_floor=0.25 K matches StabilityCfg.drift_max
    # temperature: setpoints closer than the allowed hold drift are indistinguishable
    # from drift, while the 0.5 K-spaced low-T holds (4.5 vs 5.0 K) stay distinct.
    withT = [(s, float(t)) for s in fsegs
             if (t := s.setpoint.get("temperature")) is not None]
    labels = cluster_field_setpoints([t for _s, t in withT],
                                     rel_tol=1e-3, abs_floor=0.25)
    # B5: one point per LOOP INSTANCE (temperature cluster x contiguous run), not per
    # temperature -- see _loop_instances.
    instances = _loop_instances(withT, labels, T, H, chunk_ids(df, cmap, cfg),
                                hc.temp_interval)
    joined = {id(segs) for _lab, segs, j in instances if j}
    instances = [(lab, segs) for lab, segs, _j in instances]
    if getattr(hc, "combine_repeat_loops", False):
        ekey = f"excitation_ch{hc.hall_channel}"
        exc = (pd.to_numeric(df[cmap.logical[ekey]], errors="coerce").to_numpy(float)
               if ekey in cmap.logical else None)
        plan = _combine_repeat_loops(instances, H, Rxy, exc)
    else:
        n_at: dict = {}
        for lab, _segs in instances:
            n_at[lab] = n_at.get(lab, 0) + 1
        plan = [(lab, segs, n_at[lab], REPEAT_LOOP if n_at[lab] > 1 else None)
                for lab, segs in instances]
    tsec = time_seconds(df, cmap)
    t0 = (t_origin_s if t_origin_s is not None
          else (float(np.nanmin(tsec)) if tsec is not None else None))
    points: list[HallTempPoint] = []
    fit_bmax_oe = hc.fit_bmax_T * _OE_PER_T if hc.fit_bmax_T is not None else None
    seen: dict = {}
    for Tset, segs, n_loops, inst_flag in plan:
        loop_index = seen.get(Tset, 0)
        seen[Tset] = loop_index + 1
        idx = np.concatenate([s.idx for s in segs])
        Hh, Rr = H[idx], Rxy[idx]
        raw = _stage_fit(Hh, Rr, thickness_m, hc.geometry_sign)
        if raw is None:
            continue
        pt = HallTempPoint(temperature=float(Tset), n_points=raw["n_points"],
                           slope_raw_ohm_per_T=raw["slope_ohm_per_T"], r2_raw=raw["r2"],
                           R_H_raw=raw["R_H"],
                           slope_sigma_raw_ohm_per_T=raw["slope_sigma_ohm_per_T"],
                           r_h_sigma_raw=raw["r_h_sigma"],
                           loop_index=loop_index, n_loops_at_temperature=int(n_loops))
        if id(segs) in joined:
            pt.derived_flags = [*pt.derived_flags, ONE_SIDED_JOINED]
        if inst_flag:
            pt.derived_flags = [*pt.derived_flags, inst_flag]
        if tsec is not None and t0 is not None:
            ti = tsec[idx]
            ti = ti[np.isfinite(ti)]
            if ti.size:
                pt.t_start_h = float((ti.min() - t0) / 3600.0)
                pt.t_end_h = float((ti.max() - t0) / 3600.0)
        # SP-2: persist the finite-masked raw sweep (same mask _stage_fit fits over,
        # so len(field_raw_T) == n_points).
        mfin = np.isfinite(Hh) & np.isfinite(Rr)
        pt.field_raw_T = (Hh[mfin] / _OE_PER_T).tolist()
        pt.R_xy_raw = Rr[mfin].tolist()
        # SP-#2: persist the per-T longitudinal R_xx(B) sweep over the SAME segment index;
        # empty when no same-file longitudinal channel is supplied (no regression).
        if Rxx_all is not None:
            Rxx_seg = Rxx_all[idx]
            mlong = np.isfinite(Hh) & np.isfinite(Rxx_seg)
            pt.field_rxx_T = (Hh[mlong] / _OE_PER_T).tolist()
            pt.R_xx_raw = Rxx_seg[mlong].tolist()
        Hp_all, R_asym_all, S_asym_all = _antisymmetrize(
            Hh, Rr, sigma_row[idx] if sigma_row is not None else None)
        # The headline window (HallCfg.fit_bmax_T): the fit, its instrument sigma and its
        # ladder see |B| <= fit_bmax only; the persisted antisym arrays stay whole (data).
        Hp, R_asym, S_asym = Hp_all, R_asym_all, S_asym_all
        if fit_bmax_oe is not None and Hp_all.size:
            # relative tolerance: stored setpoints scatter ~1e-5 (5.0 T reads 5.00004 T), and
            # a grid point AT the window edge belongs inside it (1e-3 = 5 mT at 5 T)
            wm = Hp_all <= fit_bmax_oe * (1 + _WINDOW_EDGE_TOL)
            Hp, R_asym = Hp_all[wm], R_asym_all[wm]
            S_asym = S_asym_all[wm] if S_asym_all is not None else None
        free = _stage_fit(Hp, R_asym, thickness_m, hc.geometry_sign) if Hp.size >= 2 else None
        origin = (_stage_fit(Hp, R_asym, thickness_m, hc.geometry_sign, through_origin=True)
                  if Hp.size >= 2 else None)
        anti = origin if hc.fit_through_origin else free
        if anti is not None:
            pt.antisymmetrized = True
            pt.r_h_fit_model = "through_origin" if hc.fit_through_origin else "free_intercept"
            pt.fit_bmax_T = float(np.max(Hp)) / _OE_PER_T
            # short = the LOOP's own antisymmetrised range ends below the window, not the
            # largest grid point inside it (a coarse grid stepping 4.3 -> 5.1 T is not short)
            if (fit_bmax_oe is not None
                    and float(np.max(Hp_all)) < fit_bmax_oe * (1 - _BMAX_REL_TOL)):
                pt.derived_flags = [*pt.derived_flags, FIT_BMAX_SHORT]
            pt.R_H_free_intercept = free["R_H"] if free is not None else None
            pt.R_H_through_origin = origin["R_H"] if origin is not None else None
            pt.asym_intercept_free_ohm = free["intercept"] if free is not None else None
            pt.slope_ohm_per_T = anti["slope_ohm_per_T"]; pt.r2 = anti["r2"]; pt.R_H = anti["R_H"]
            pt.slope_sigma_ohm_per_T = anti["slope_sigma_ohm_per_T"]
            pt.r_h_sigma = anti["r_h_sigma"]
            # SP-2: persist the antisym grid + Stage-B intercept for the fit line.
            pt.field_asym_T = (Hp_all / _OE_PER_T).tolist()
            pt.R_asym = R_asym_all.tolist()
            pt.asym_intercept_ohm = anti["intercept"]
            # 2026-09-07 (spec §4.2): instrument sigma, same OLS-with-intercept estimator
            # as the residual sigma above, but driven by the file's own repeat-noise
            # columns rather than fit scatter. None (never a shaky number) when the
            # per-row sigma is unavailable (see row_sigma_R).
            if S_asym is not None:
                ssig_i = slope_sigma_ols(Hp / _OE_PER_T, S_asym,
                                         through_origin=hc.fit_through_origin)
                pt.slope_sigma_instrument_ohm_per_T = ssig_i
                if ssig_i is not None and thickness_m:
                    pt.r_h_sigma_instrument = float(ssig_i * thickness_m)
            # 2026-09-07 (spec §4.6): field-window ladder, RESOLVED-sigma judged rung by
            # rung the same way the point itself is (ruling above _r_h_ladder). RULING
            # (audit item 5): skip the ladder entirely without thickness_m -- every rung's
            # R_H would then be None (thickness gates R_H, not the slope), every rung would
            # be dropped, and every point would wrongly carry ladder_incomplete for a
            # missing USER INPUT rather than for data that could not support rungs. The
            # thickness gate downstream already names that cause with its own remedy; this
            # flag must mean only "the data itself was too thin".
            if thickness_m is not None:
                rungs, spread, lflags = _r_h_ladder(Hp, R_asym, S_asym, thickness_m,
                                                    hc.geometry_sign,
                                                    through_origin=hc.fit_through_origin)
                pt.r_h_ladder = rungs or None    # [] -> None (fix round 1, Minor)
                pt.r_h_spread = spread
                if lflags:
                    pt.derived_flags = [*pt.derived_flags, *lflags]
        # 2026-10: branch-resolved AHE, BESIDE Stage B (which it never modifies).
        if hc.ahe_branch:
            pt.ahe = _ahe_branch_analysis(segs, H, Rxy, tstamp, hc, thickness_m,
                                            float(Tset))
        # #20 (2026-09-02): Stage C derives ONLY from the trusted Stage B R_H. The old
        # fallback to R_H_raw published a carrier density and mobility beside an empty
        # R_H cell (Stage A still carries the even-in-B admixture that antisymmetrization
        # exists to remove — on real data ~100x the Hall signal). Decline discipline
        # (cf. the resistivity power-law decline): withhold the derived quantities and
        # carry a machine-readable reason; R_H_raw stays visible for transparency.
        if pt.R_H is None and pt.R_H_raw is not None:
            pt.derived_flags = [*pt.derived_flags, "antisym_r_h_missing"]
        pt.carrier_n, pt.carrier_type = _carrier_n(pt.R_H)
        # 2026-08-10 spec §2.1: sigma propagated by relative sigma (n = 1/(e|R_H|) and
        # mu = |R_H|/rho_xx are pure reciprocal/scale). Stage B only, like the values.
        trusted = anti if anti is not None else raw
        pt.sigma_zero_dof = bool(trusted.get("sigma_zero_dof", False))
        pt.sigma_degenerate = bool(trusted.get("sigma_degenerate", False))
        if pt.R_H and pt.r_h_sigma is not None:
            rel = pt.r_h_sigma / abs(pt.R_H)
            if pt.carrier_n is not None:
                pt.carrier_n_sigma = float(pt.carrier_n * rel)
        if pt.R_H and pt.r_h_sigma_instrument is not None:
            rel_i = pt.r_h_sigma_instrument / abs(pt.R_H)
            if pt.carrier_n is not None:
                pt.carrier_n_sigma_instrument = float(pt.carrier_n * rel_i)
        if rho_fn is not None:
            # rho_fn(Tset) -> (rho_xx, field_oe) for a covered setpoint, else (None, None)
            # for THIS point only (review round 1 Important #1) -- a covered file can
            # still leave an individual setpoint outside the zero-field grid's range.
            rho_val, field_val = rho_fn(Tset)     # longitudinal measurement, independent of R_H
            if rho_val is not None:
                pt.rho_xx = rho_val
                pt.rho_xx_field_oe = field_val
                pt.mobility = _mobility(pt.R_H, pt.rho_xx)
                if (pt.mobility is not None and pt.R_H and pt.r_h_sigma is not None):
                    pt.mobility_sigma = float(pt.mobility * pt.r_h_sigma / abs(pt.R_H))
                if (pt.mobility is not None and pt.R_H
                        and pt.r_h_sigma_instrument is not None):
                    pt.mobility_sigma_instrument = float(
                        pt.mobility * pt.r_h_sigma_instrument / abs(pt.R_H))
            elif hc.longitudinal_channel is not None:
                # This setpoint isn't covered by any zero-field row: falling back to a
                # different setpoint's value would reintroduce the defect silently, so
                # decline and say why (spec §4.3).
                pt.derived_flags = [*pt.derived_flags, _RHO_XX_NO_ZERO_FIELD]
        elif hc.longitudinal_channel is not None:
            # File-wide decline before any per-point call was even possible. rho_reason
            # (from _long_rho_xx) says whether the channel/columns are simply missing vs.
            # present with no zero-field row anywhere at all -- review round 1 Important
            # #3: never collapse the two into one message.
            pt.derived_flags = [*pt.derived_flags, rho_reason or _RHO_XX_NO_ZERO_FIELD]
        # Spec Sec 4.1: sigma >= |R_H| means the +-1 sigma interval contains zero, so n is
        # unbounded above and the carrier sign is undetermined. Withhold the derived
        # quantities, keep R_H and its sigma visible, and say why. Applied last, once every
        # derived quantity above has been computed, so the withheld copy is complete.
        decline_unresolved(pt)
        annotate_carrier_uncertainty(pt)
        points.append(pt)
    return points


#: Loops whose fitted B_max differ by more than this (relative) fit different windows. 5 %:
#: the segmenter can trim one endpoint row of a loop (8.0 -> 7.9 T on a 0.1 T grid), which
#: is not a different measurement range; +-5 T against +-8 T is.
_BMAX_REL_TOL = 0.05
#: A grid point within this (relative) of the window edge is inside the window.
_WINDOW_EDGE_TOL = 1e-3
FIT_BMAX_VARIES = "fit_bmax_varies"
FIT_BMAX_SHORT = "fit_bmax_short"


def _bmax_varies(points, hc) -> bool:
    if hc.fit_bmax_T is not None:
        return False
    b = [p.fit_bmax_T for p in points if p.fit_bmax_T is not None]
    return len(b) >= 2 and max(b) > min(b) * (1 + _BMAX_REL_TOL)


def fit_window_warnings(points, hc) -> list[str]:
    """The headline-window checks (2026-11-19). No common window and loops that reach
    different fields -> one warning naming the B_max of each group and the remedy (the
    result also carries `fit_bmax_varies`). A common window that a loop cannot reach ->
    that point carries `fit_bmax_short` (its R_H is kept: a measurement over a narrower
    window, not comparable with the others) and one warning lists them."""
    out = []
    if _bmax_varies(points, hc):
        # group B_max values within the same 5 % tolerance (8.0 and 7.9 T are one range)
        pts = sorted((p for p in points if p.fit_bmax_T is not None), key=lambda p: p.fit_bmax_T)
        groups: list[list] = []
        for p in pts:
            if groups and p.fit_bmax_T <= groups[-1][0].fit_bmax_T * (1 + _BMAX_REL_TOL):
                groups[-1].append(p)
            else:
                groups.append([p])
        desc = "; ".join(f"|B| <= {g[-1].fit_bmax_T:g} T at {_t_list([q.temperature for q in g])}"
                         for g in groups)
        lo = groups[0][0].fit_bmax_T
        out.append(f"R_H is fitted over each loop's own field range and the loops differ "
                   f"({desc}) (flag {FIT_BMAX_VARIES}): with any curvature in R_xy(B), R_H(T) "
                   f"steps where the range changes. Set a common window with --hall-fit-bmax "
                   f"{lo:g} (HallCfg.fit_bmax_T) to compare temperatures.")
    if hc.fit_bmax_T is not None:
        none = [p for p in points if not p.antisymmetrized and p.R_H_raw is not None]
        if none:
            out.append(f"{len(none)} loop(s) have too few antisymmetrised points with |B| <= "
                       f"{hc.fit_bmax_T:g} T for a Stage-B fit (HallCfg.fit_bmax_T / "
                       "--hall-fit-bmax): no R_H there. Raise the window.")
        short = [p for p in points if FIT_BMAX_SHORT in p.derived_flags]
        if short:
            out.append(f"{len(short)} loop(s) do not reach the common R_H window |B| <= "
                       f"{hc.fit_bmax_T:g} T (flag {FIT_BMAX_SHORT}): "
                       + ", ".join(f"{p.temperature:g} K to {p.fit_bmax_T:g} T" for p in short)
                       + ". Their R_H is fitted over a narrower window; lower --hall-fit-bmax "
                         "to compare all temperatures.")
    return out


def _t_list(ts):
    ts = sorted(ts)
    return (f"{ts[0]:g} K" if len(ts) == 1 else f"{ts[0]:g}-{ts[-1]:g} K ({len(ts)} loops)")


_REL_SIGMA_WARN = 0.5   # closed O4: flag (never drop) antisym points with rel sigma > 50 %


def sigma_noise_warnings(points) -> list[str]:
    """Always-on warnings for points whose R_H carries > 50 % relative sigma
    (closed O4 threshold — flag, never drop). Measured trigger: QD example ch2 300 K
    (a slope smaller than its own sigma, r2 near zero, previously reported clean).

    F6 (final-review): this gated on `r_h_sigma` alone, so a temperature point that has no
    antisymmetrised stage — R_H and its sigma both come from raw Stage A — was EXEMPT from a
    warning §2.1 calls "always-on". Stage A is the noisier stage (it still carries the
    even-in-H R_xx admixture, which §2.2 notes can be ~100x the Hall signal), i.e. exactly
    the branch that most needs the warning. It now tests the TRUSTED stage's sigma, the same
    one `carrier_n_sigma`/`mobility_sigma` were already computed from, and names the stage.

    2026-09-07 (spec §4.2): the field-sweep analyzer now also carries an instrument
    (repeat-noise) sigma alongside the residual (fit-scatter) one, only on the antisym
    (Stage B) stage — Stage A has no instrument family here. Where present, the instrument
    sigma is the one tested (it is a weaker, different claim than fit scatter and the one
    hall_tempdep already prefers for this same warning); the message always names which
    family it tested so the two are never confused.

    2026-09-14: the verdict is GRADUATED, because a single sentence was being told to two
    different populations. This warning fires above 50 % relative sigma; the Sec 4.1 decline
    withholds the carrier density at 100 % (sigma >= |R_H|). Points in between were
    therefore handed a carrier density AND an instruction to treat their R_H as "not a
    carrier density" — the output contradicting itself about the same value (measured: 5 of
    9 points on the real file's channel 2). The wording now keys on whether a carrier
    density was actually PUBLISHED for the point rather than on a second threshold, so the
    two can never disagree: a published point is told its uncertainty is elevated, and only
    a point the decline already emptied is told the number is not a carrier density."""
    out = []
    for p in points:
        inst = p.r_h_sigma_instrument
        trusted_sig = inst if inst is not None else (
            p.r_h_sigma if p.antisymmetrized else p.r_h_sigma_raw)
        R_H_trusted = p.R_H if p.R_H is not None else p.R_H_raw
        stage = "Stage B antisym" if p.antisymmetrized else "Stage A raw"
        if R_H_trusted and trusted_sig is not None and R_H_trusted != 0:
            rel = trusted_sig / abs(R_H_trusted)
            r2 = p.r2 if p.antisymmetrized else p.r2_raw
            if rel > _REL_SIGMA_WARN:
                # F16 (final-review) + 2026-09-07 (spec §4.2): name the sigma FAMILY. In a
                # slice whose thesis is that residual and instrument sigma must never share
                # a name, a bare "relative sigma" was the loose one; the hall_tdep sibling
                # already says "relative instrument sigma". The message must always name
                # which one it tested — "residual sigma" (fit scatter, r² shown) or
                # "instrument sigma" (repeat noise; r² speaks to fit quality, a different
                # claim, so it is not quoted alongside a noise-family verdict).
                if inst is not None:
                    label, explain = "instrument sigma", "instrument noise, not fit quality"
                    detail = f"({stage}, {explain})"
                else:
                    r2txt = "n/a" if r2 is None else f"{r2:.3f}"
                    label = "residual sigma"
                    detail = f"({stage} fit scatter, r² = {r2txt})"
                # Graduated verdict (2026-09-14): `carrier_n is not None` is exactly
                # "Stage C published a number for this point" — it survives both the
                # Sec 4.1 decline and the no-R_H branch, so the sentence can never deny a
                # value the same result is reporting.
                verdict = ("treat as noise, not a carrier density"
                           if p.carrier_n is None else
                           "elevated uncertainty; interpret the carrier density with care")
                out.append(f"R_H at T = {p.temperature:.1f} K carries {rel * 100:.0f}% "
                           f"relative {label} {detail} — {verdict}")
    return out


class HallAnalyzer:
    probe = "hall"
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
        if hc.hall_channel is None:
            # A missing hall channel is a missing USER INPUT, not a broken file: gate with
            # a remedy (like molar_mass on VSM), never a hard error with an empty gate[].
            return Result(status="gated", confidence=0.5, data={"probe": "hall"},
                          gate=[Gate(need="hall_channel",
                                     reason="which bridge carries the transverse (Hall) signal is not stated in the file",
                                     remedy=remedy_for("hall_channel"))],
                          provenance=prov)
        rkey = f"resistance_ch{hc.hall_channel}"
        if rkey not in cmap.logical or "temperature" not in cmap.logical or "field" not in cmap.logical:
            return Result(status="error",
                          errors=[f"hall channel {hc.hall_channel} resistance column / T / H not found"],
                          data={"probe": "hall"}, provenance=prov)
        # A leading-row skip over the WHOLE file (every column, not just this channel),
        # applied before anything else runs. Some PPMS runs write a first data row taken
        # before the bridge has settled -- not a noisy reading, not a reading at all
        # (measured: R off by 10-11 orders of magnitude from the file median).
        #
        # `skip_rows="auto"` drops only rows that carry that signature; an explicit count
        # is obeyed verbatim and turns detection off. Each mode gets the warning that fits
        # it: auto explains what it dropped and why, an explicit count is told when a row
        # it dropped looked physical. The count and the warning both go out no matter what
        # the rest of the file yields, so both are computed before df is sliced.
        n_skip, from_auto = resolve_skip_rows(hc.skip_rows, df, cmap)
        skip_warn = (auto_skip_warning(df, cmap, n_skip) if from_auto
                     else (skip_row_warning(df, cmap, hc.hall_channel, n_skip) if n_skip
                           else None))
        # Loop times are reported from the FILE's first timed row, so they do not move when
        # leading rows are skipped.
        t_origin = time_origin(df, cmap)
        if n_skip:
            df = df.iloc[n_skip:].reset_index(drop=True)
        T = pd.to_numeric(df[cmap.logical["temperature"]], errors="coerce").to_numpy(float)
        H = pd.to_numeric(df[cmap.logical["field"]], errors="coerce").to_numpy(float)
        Rxy = pd.to_numeric(df[cmap.logical[rkey]], errors="coerce").to_numpy(float)
        if np.isfinite(Rxy).sum() == 0:
            return Result(status="error", errors=[f"hall channel {hc.hall_channel} is empty"],
                          warnings=[skip_warn] if skip_warn else [],
                          data={"probe": "hall"}, provenance=prov)
        thickness_m = (hc.thickness_mm * 1e-3) if hc.thickness_mm else None

        # longitudinal source for mobility
        long_df = long_cmap = None
        long_source = None
        if hc.longitudinal_file:
            lrt = load_dat(hc.longitudinal_file)
            long_df, long_cmap = canonicalize_columns(lrt.df, lrt.header)
            long_source = f"file:{pathlib.Path(hc.longitudinal_file).name}:ch{hc.longitudinal_channel}"
        elif hc.longitudinal_channel is not None:
            long_source = f"same_file:ch{hc.longitudinal_channel}"
        rho_fn, rho_reason = _long_rho_xx(df, cmap, hc.longitudinal_channel, long_df, long_cmap, cfg)
        # Both leading warnings ride on every branch below: neither depends on the result.
        lead_warns = [w for w in (skip_warn, same_bridge_warning(hc)) if w]

        points = field_sweep_points(df, cmap, cfg, hc, thickness_m, rho_fn, rho_reason,
                                    t_origin_s=t_origin)
        rep_warn = repeat_loops_warning(points)
        if rep_warn:
            lead_warns = [*lead_warns, rep_warn]
        gaps = describe_gaps(df, cmap, cfg, row_offset=n_skip, origin_s=t_origin)
        ahe_warn = ahe_stage_b_warning(points)
        if ahe_warn:
            lead_warns.append(ahe_warn)
        lead_warns += ahe_config_warnings(hc, [p.temperature for p in points])
        ahe_degen = ahe_degenerate_sigma_warning(points)
        if ahe_degen:
            lead_warns.append(ahe_degen)

        lead_warns += fit_window_warnings(points, hc)
        if not points:
            return Result(status="low_confidence", confidence=0.2,
                          warnings=lead_warns + ["no field loops found to fit"],
                          data={"probe": "hall", "reason": "no field loops"}, provenance=prov)
        caps = _capabilities(points, thickness_m is not None, long_source, rho_reason,
                             ahe_requested=hc.ahe_branch)
        rx_src, rx_geom, rx_flags = rho_xx_provenance(rho_fn, cfg)
        hd = HallData(probe="hall", hall_channel=hc.hall_channel, thickness_m=thickness_m,
                      geometry_sign=hc.geometry_sign, longitudinal_source=long_source,
                      points=points, capabilities=caps, skipped_rows=n_skip,
                      flags=([FIT_BMAX_VARIES] if _bmax_varies(points, hc) else [])
                      + list(rx_flags),
                      rho_xx_source=rx_src, rho_xx_geometry=rx_geom,
                      max_gap_s=max_gap_s(cfg), time_gaps=gaps)
        # Gated branch (below): every FINITE r2 -- nothing can publish without a thickness,
        # and this `fit` is a diagnostic there, not a confidence input. Main branch: the
        # published basis (published_r2s), which is what the `fit` ceiling is a claim about.
        r2s = [float(p.r2) for p in points if p.r2 is not None and np.isfinite(p.r2)]
        if thickness_m is None:
            # A missing thickness is a missing USER INPUT, not a broken file (same rule as
            # hall_channel above and molar_mass on VSM): gate with a remedy, and KEEP the
            # slope-only points in data so the work is not discarded. `_stage_fit` computes
            # r2 without needing a thickness (only R_H does), so r2s is genuinely populated
            # here -- report the real mean, not a hardcoded None (Task 2 review, carried).
            return Result(status="gated", confidence=0.4,
                          confidence_parts={"detector": 1.0, "segmentation": 1.0,
                                            "fit": (float(np.mean(r2s)) if r2s else None)},
                          gate=[Gate(need="thickness_mm",
                                     reason="R_H = slope x thickness; without a thickness "
                                            "only the slope is measured",
                                     remedy=remedy_for("hall_thickness"))],
                          warnings=lead_warns,
                          data=hd.model_dump(mode="json"), provenance=prov)
        # Spec §4.5: two ceilings, and confidence is the lower. `fit` says how well the
        # lines fit; `resolved` says how many R_H are distinguishable from zero. A result
        # cannot be more trustworthy than either. min, not a product: multiplying two
        # ceilings understates a result that is merely noisy OR merely scattered.
        # 2026-09-14: the fit ceiling averages r2 over the points that PUBLISHED a carrier
        # density (published_r2s), and `fit_n` says how many went into the mean. When none
        # did, hall_confidence drops the term, caps the status and hands back the flag --
        # no 1.0 default (see its docstring).
        pub_r2s = published_r2s(points)
        fit_quality = float(np.mean(pub_r2s)) if pub_r2s else None
        resolved_fraction = (sum(1 for p in points if is_resolved(p)) / len(points)
                             if points else 0.0)
        status, conf, rflags = hall_confidence(fit_quality, resolved_fraction,
                                               cfg.confidence_min)
        # D11a: a low_confidence the fit_quality_unavailable warning does not explain gets
        # its own one-line reason (the confidence, the threshold, the binding ceiling).
        lowc_warn = ([low_confidence_warning(conf, cfg.confidence_min,
                                             {"fit": fit_quality,
                                              "resolved": float(resolved_fraction)})]
                     if status == "low_confidence" and FIT_QUALITY_UNAVAILABLE not in rflags
                     else [])
        warns = lead_warns + sigma_noise_warnings(points) + lowc_warn
        sign_warn = sign_confidence_warning(points)
        degen_warn = degenerate_sigma_warning(points)        # Q6, 2026-11-14
        if degen_warn:
            warns.append(degen_warn)
        if sign_warn:
            warns.append(sign_warn)
        if FIT_QUALITY_UNAVAILABLE in rflags:
            n_pub = sum(1 for p in points if p.carrier_n is not None)
            warns.append(fit_quality_unavailable_warning(points, n_pub))
        hd.flags = [*hd.flags, *rflags]
        return Result(status=status, confidence=conf,
                      confidence_parts={"detector": 1.0, "segmentation": 1.0,
                                        "fit": fit_quality,
                                        "resolved": float(resolved_fraction),
                                        "fit_n": float(len(pub_r2s))},
                      warnings=warns,
                      data=hd.model_dump(mode="json"), provenance=prov)
