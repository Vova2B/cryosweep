"""Branch-resolved anomalous Hall (opt-in: HallCfg.ahe_branch), split out of hall.py.

Moved unchanged (2026-11-15, review m8); hall.py re-exports every name, so
`from cryosweep_core.analyzers.hall import ...` keeps working. This module imports nothing
from hall.py at load time (hall.py imports it): the two names it needs from there,
degenerate_residual_sigma and Capability, are looked up when called, so a test that moves
hall.SIGMA_REL_FLOOR still moves the AHE floor too."""
from __future__ import annotations
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from cryosweep_core.units import OE_PER_T as _OE_PER_T   # single-sourced
from cryosweep_core.units import ZERO_FIELD_OE as _ZERO_FIELD_OE   # single-sourced


def degenerate_residual_sigma(ssig, slope) -> bool:
    """hall.degenerate_residual_sigma, looked up at call time (one rule, one floor)."""
    from cryosweep_core.analyzers.hall import degenerate_residual_sigma as rule
    return rule(ssig, slope)


class HallAHEBranch(BaseModel):
    """The branch-paired DOWN curve rho_down(B) = [R_down(B) - R_up(-B)]/2 and its fit (see
    _ahe_branch_analysis). In Ohm / Tesla: R_xy, not rho_xy, so it needs no thickness. The
    up curve is not stored: rho_up(B) = -rho_down(-B) identically, so it is the mirror
    image and carries no independent information."""
    model_config = ConfigDict(extra="ignore")
    branch: str = "down"
    field_T: list[float] = []                      # signed B, ascending
    R_xy_asym_ohm: list[float] = []                # [R_down(B) - R_up(-B)]/2
    virgin_derived: list[bool] = []                # a virgin-curve reading entered this value
    n_fit: int = 0                                 # points with |B| >= fit_window_min_T
    R0_slope_ohm_per_T: float | None = None
    R0_slope_sigma_ohm_per_T: float | None = None  # residual sigma
    R_ahe_ohm: float | None = None                 # high-field intercept R_s mu0 M_s / d
    R_ahe_sigma_ohm: float | None = None           # residual sigma
    coercive_field_T: float | None = None          # zero crossing nearest B = 0 (< 0)
    coercive_field_sigma_T: float | None = None    # reading noise + bracket width
    remanence_ohm: float | None = None             # R_xy_asym at B = 0
    remanence_sigma_ohm: float | None = None       # reading noise at the interpolation
    flags: list[str] = []


class HallAHE(BaseModel):
    """Branch-resolved anomalous-Hall result for one held temperature (HallCfg.ahe_branch).

    Two estimators of the anomalous step, reported side by side, never merged:
    * fit:  R_xy = R0 B + R_ahe sign(B) on |B| >= fit_window_min_T (assumes M saturated);
    * step: half the jump of rho_down across the reversal field -H_c, from a common-slope
      fit to the two windows either side of it (no saturation assumption, no high-field
      model, the ordinary slope removed), plus a scan: the largest significant step over
      trial reversal fields, which needs no H_c. The scan is a diagnostic, not a bound.
    A value whose sigma >= |value| (or whose sigma is missing/degenerate) is withheld (None)
    with a flag, like every other decline in this module."""
    model_config = ConfigDict(extra="ignore")
    b_min_T: float
    hc_T: float | None = None                      # |H_c| used for the window and the step
    hc_source: str | None = None                   # "config" | "down_sweep_switch" | None
    hc_detected_T: float | None = None             # the raw down sweep's switch, always tried
    fit_window_min_T: float | None = None          # max(b_min, H_c + margin)
    drift_corrected: bool = False
    drift_ohm_per_s: float | None = None
    drift_sigma_ohm_per_s: float | None = None
    dropped_first_reading: bool = False
    down: HallAHEBranch | None = None
    # fit estimator (Ohm-level; no thickness needed)
    R0_slope_ohm_per_T: float | None = None
    R0_slope_sigma_ohm_per_T: float | None = None
    R_ahe_ohm: float | None = None
    R_ahe_sigma_ohm: float | None = None
    # step estimator (Ohm-level): R_ahe = step/2 at B = step_bc_T
    R_ahe_step_ohm: float | None = None
    R_ahe_step_sigma_ohm: float | None = None      # from the window fit's covariance
    step_bc_T: float | None = None                 # the down-branch reversal field used (< 0)
    # scan over trial reversal fields: the largest step significant at >= 5 sigma. NOT a
    # bound: a switch broader than the windows is under-read, as by the step itself.
    R_ahe_step_scan_ohm: float | None = None
    R_ahe_step_scan_sigma_ohm: float | None = None
    step_scan_bc_T: float | None = None            # the trial reversal field it came from
    # thickness-scaled (None without a thickness, like R_H), geometry sign applied
    R0: float | None = None                        # m^3/C
    R0_sigma: float | None = None
    rho_ahe_ohm_m: float | None = None             # Ohm*m, fit estimator
    rho_ahe_sigma_ohm_m: float | None = None
    rho_ahe_step_ohm_m: float | None = None        # Ohm*m, step estimator
    rho_ahe_step_sigma_ohm_m: float | None = None
    rho_ahe_step_scan_ohm_m: float | None = None   # Ohm*m, scan (diagnostic)
    rho_ahe_step_scan_sigma_ohm_m: float | None = None
    # fit-window ladder: the fit re-run with the window's lower edge raised by
    # _AHE_LADDER_STEPS_T. Rung 0 IS the published fit. spread = max-min over rungs where
    # that quantity resolved; None (never 0.0) with fewer than two. A spread is NOT an error
    # bar: it is reported beside sigma, never merged with it.
    fit_ladder: list[dict] | None = None
    R_ahe_spread_ohm: float | None = None
    R0_slope_spread_ohm_per_T: float | None = None
    rho_ahe_spread_ohm_m: float | None = None
    R0_spread: float | None = None                 # m^3/C
    flags: list[str] = []
    # 2026-11-15 (owner decision O5, append-only): what the no-switch decline withheld, kept
    # for inspection, never published -- the Hall `withheld` pattern. None when nothing was.
    withheld: dict | None = None


# ---- branch-resolved anomalous Hall (opt-in: HallCfg.ahe_branch) ----------------
# Formulas: docs/physics-reference.md, "Branch-resolved anomalous Hall". Validated against a
# standalone analysis of a real ferromagnetic loop set; the synthetic ground truth is
# tests/core/fixtures/make_hall_ahe.py.

#: A sweep is a VIRGIN sweep when it is the first in its temperature group and starts
#: within this fraction of the group's max |B| of zero (0 -> +Bmax from a demagnetised state).
_AHE_VIRGIN_START_FRAC = 0.1
_AHE_MIN_FIT_POINTS = 4
#: Step-estimator windows, |B - Bc| in (inner, outer) T on either side of the reversal.
_AHE_STEP_INNER_T, _AHE_STEP_OUTER_T = 0.2, 1.0
#: The steepest step of the raw down sweep is accepted as the reversal only when it is this
#: many times the median |dR/dB| of that sweep -- otherwise noise or magnetoresistance would
#: be "detected" as a switching field on a sample that has none.
_AHE_SWITCH_CONTRAST = 5.0
#: A virgin-sweep reading stands in for the up branch only this far beyond H_c (the step
#: method's own "switched" margin): below it the virgin curve and the branch differ, and
#: with H_c unknown no virgin reading qualifies.
_AHE_VIRGIN_SAFE_PAST_HC_T = _AHE_STEP_INNER_T
#: A zero crossing is a measurement only between readings no further apart than this many
#: times the branch's median field step; across a wider gap it is an interpolation.
_AHE_CROSSING_MAX_GAP = 2.5
#: The scan takes the largest of ~40 trial steps, so the 1-sigma decline rule would let
#: noise through almost every time: a scanned step is reported only at >= this many sigma.
_AHE_SCAN_MIN_SIGNIFICANCE = 5.0
#: The step is withheld when its local background slope and the high-field R0 disagree
#: enough to move it by more than this fraction (see _ahe_step_background_ok).
_AHE_STEP_BACKGROUND_TOL = 0.05
#: A supplied H_c and the measured switch agree within this (T) plus one field step: the
#: detected value is an interval midpoint, good to half a step.
_AHE_HC_AGREE_T = 0.3
#: Fit-window ladder: the window's lower edge raised by these amounts (T). Raising it is
#: the test of the fit's assumption -- M saturated, high-field part linear -- because an
#: unsaturated tail biases the intercept less the further out the window starts.
_AHE_LADDER_STEPS_T = (0.0, 0.5, 1.0, 1.5, 2.0)
#: window_sensitive needs the spread above BOTH 3 x the largest rung sigma and this
#: fraction of the primary value, so float noise on exact data cannot trip it (the same
#: relative floor as the Stage B ladder, _LADDER_REL_FLOOR).
_AHE_LADDER_REL_FLOOR = 0.05
#: Two sweeps of one direction overlapping by more than this many field steps (and at least
#: _AHE_REPEAT_MIN_OVERLAP_T) measured the same interval twice: a repeat, not one loop.
_AHE_REPEAT_OVERLAP_STEPS = 2.0
_AHE_REPEAT_MIN_OVERLAP_T = 0.1


def _time_seconds(df):
    """The PPMS 'Time Stamp (sec)' column, or None (absent, empty or constant -- a
    constant clock carries no time). Only the AHE drift removal reads it."""
    for c in df.columns:
        if str(c).strip().lower().startswith("time stamp"):
            t = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
            ok = t[np.isfinite(t)]
            return t if ok.size and np.ptp(ok) > 0 else None
    return None


def _ahe_sweeps(segs, H, R, drop_first):
    """Time-ordered sweeps of one held-T group: [(rows, direction, is_virgin)], rows = finite
    readings only. A turning point read once belongs to the sweep that ARRIVED at it; it is
    shared with the next sweep too, so each branch reaches the extreme field. Returns
    (sweeps, dropped_first_reading)."""
    segs = sorted(segs, key=lambda s: int(s.idx[0]))
    rows_l = []
    for k, s in enumerate(segs):
        idx = np.asarray(s.idx, int)
        if k and int(segs[k - 1].idx[-1]) + 1 == int(idx[0]) and s.direction != segs[k - 1].direction:
            prev = np.asarray(segs[k - 1].idx, int)
            prev = prev[np.isfinite(H[prev]) & np.isfinite(R[prev])]
            if prev.size:
                idx = np.concatenate([[prev[-1]], idx])
        rows_l.append(idx[np.isfinite(H[idx]) & np.isfinite(R[idx])])
    allrows = np.concatenate(rows_l) if rows_l else np.empty(0, int)
    hmax = float(np.max(np.abs(H[allrows]))) if allrows.size else 0.0
    out, dropped = [], False
    for s, rows in zip(segs, rows_l):
        if rows.size == 0 or s.direction == 0:
            continue
        first = not out
        virgin = first and hmax > 0 and abs(H[rows[0]]) < _AHE_VIRGIN_START_FRAC * hmax
        if first and drop_first:
            # The first reading after a temperature change is taken while settling (an
            # outlier on the real data). Dropped by default (HallCfg.ahe_drop_first), and
            # said so.
            rows = rows[1:]
            dropped = True
        out.append((rows, int(s.direction), virgin))
    return out, dropped


def _ahe_repeated_interval(sweeps, H):
    """True when two sweeps of the same direction cover a common field interval wider than
    max(_AHE_REPEAT_OVERLAP_STEPS x their field step, _AHE_REPEAT_MIN_OVERLAP_T). One loop
    visits each field once per direction (virgin 0 -> +B and return -B -> 0 only touch at
    0 T); covering an interval twice means the temperature was measured again -- a separate
    run, or an aborted sweep and a restart -- and the sweeps belong to different loops."""
    for d in (-1, 1):
        iv = []
        for rows, dd, _v in sweeps:
            if dd != d or rows.size < 2:
                continue
            B = H[rows] / _OE_PER_T
            iv.append((float(B.min()), float(B.max()), float(np.median(np.abs(np.diff(B))))))
        for i in range(len(iv)):
            for j in range(i + 1, len(iv)):
                ov = min(iv[i][1], iv[j][1]) - max(iv[i][0], iv[j][0])
                tol = max(_AHE_REPEAT_OVERLAP_STEPS * max(iv[i][2], iv[j][2]),
                          _AHE_REPEAT_MIN_OVERLAP_T)
                if ov > tol:
                    return True
    return False


def _ahe_switch_field(sweeps, H, R):
    """|H_c| from the raw DOWN sweep alone, or None. Uses no antisymmetrised data on
    purpose: with the usual virgin/down/return sequence the zero crossing of rho_down
    needs the up branch at +B, which only the virgin sweep measured, and lands at about
    HALF the true H_c.

    A candidate is an interval on B < 0 whose gradient departs from the sweep's median
    gradient (the ordinary-Hall background, whatever its sign) by >= _AHE_SWITCH_CONTRAST
    x the median departure. It is accepted only if R also CHANGES LEVEL across it: the
    common-slope window fit of _ahe_step on the raw sweep, centred there, must give a
    step at >= _AHE_SCAN_MIN_SIGNIFICANCE sigma. One outlier reading makes two steep
    gradients but no level change, so it is not a switch. The candidates are tried in
    order of departure, and the first that persists wins.

    A virgin sweep is never searched: it starts from the demagnetised state, has no
    coercive field, and a broad rise of its magnetisation can pass for a switch (a virgin
    sweep to -Bmax is the only down sweep through B < 0 when the loop is measured mirrored)."""
    best = None
    for rows, d, _v in sweeps:
        if d >= 0 or _v or rows.size < 8:
            continue
        B = H[rows] / _OE_PER_T
        o = np.argsort(B)
        B, RR = B[o], R[rows][o]
        dB = np.diff(B)
        ok = dB > 0
        if ok.sum() < 3:
            continue
        gs = np.diff(RR)[ok] / dB[ok]
        mid = ((B[:-1] + B[1:]) / 2)[ok]
        dev = np.abs(gs - np.median(gs))
        scale = float(np.median(dev))
        floor = _ahe_branch_noise(B, RR)
        rel = 1e-6 * float(np.ptp(RR))
        for j in np.argsort(-np.where(mid < 0, dev, -np.inf)):
            if mid[j] >= 0 or dev[j] < _AHE_SWITCH_CONTRAST * scale or dev[j] <= 0:
                break
            s, e = _ahe_step(B, RR, float(mid[j]), None, floor)[:2]
            if (s is not None and e is not None and abs(s) > rel
                    and abs(s) >= _AHE_SCAN_MIN_SIGNIFICANCE * e):
                if best is None or dev[j] / max(scale, 1e-300) > best[0]:
                    best = (float(dev[j] / max(scale, 1e-300)), float(-mid[j]))
                break
    return None if best is None else max(best[1], 0.0)


def _ahe_drift(sweeps, H, R, t, bmin):
    """k (Ohm/s) and sigma from saturated points (|B| >= bmin) measured in >= 2 sweeps on
    the same field side: R = f_side(B) + k*t, f_side a quadratic in B shared by every visit
    of that side. Returns (k, sigma, flag)."""
    blocks = []                                    # (side, B, t, R)
    for side in (+1, -1):
        parts = []
        for rows, _d, _v in sweeps:
            B = H[rows] / _OE_PER_T
            m = (np.sign(B) == side) & (np.abs(B) >= bmin) & np.isfinite(t[rows])
            if m.any():
                parts.append((B[m], t[rows][m], R[rows][m]))
        if len(parts) >= 2:
            blocks.append((side, *(np.concatenate(x) for x in zip(*parts))))
    if not blocks:
        return None, None, "drift_not_estimable"
    ncol = 3 * len(blocks) + 1
    Xs, ys = [], []
    for j, (_side, B, tt, RR) in enumerate(blocks):
        X = np.zeros((B.size, ncol))
        X[:, 3 * j:3 * j + 3] = np.column_stack([np.ones_like(B), B, B * B])
        X[:, -1] = tt
        Xs.append(X); ys.append(RR)
    X = np.vstack(Xs); y = np.concatenate(ys)
    if y.size <= ncol:
        return None, None, "drift_not_estimable"
    X[:, -1] -= X[:, -1].mean()
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ coef
    try:
        cov = np.linalg.inv(X.T @ X) * (res @ res) / (y.size - ncol)
    except np.linalg.LinAlgError:
        return None, None, "drift_not_estimable"
    return float(coef[-1]), float(np.sqrt(cov[-1, -1])), None


def _ahe_drift_degenerate(ks, t, R) -> bool:
    """Is the drift sigma float noise rather than an uncertainty (owner decision O8,
    2026-11-15)? Judged on what the drift does -- sigma_k x the time span, against the
    span of the resistance it corrects -- with the shared relative floor
    (degenerate_residual_sigma, SIGMA_REL_FLOOR). Not against k itself: with no drift k
    is float noise too (exact input gives k ~ 1e-19 +- 1e-20 Ohm/s, which sigma < |k|
    calls resolved). Published with drift_sigma_degenerate, as on every probe (Q6)."""
    ok = np.isfinite(t) & np.isfinite(R)
    if not ok.any():
        return True
    return degenerate_residual_sigma(float(ks) * float(np.ptp(t[ok])), float(np.ptp(R[ok])))


def _interp_flagged(xq, xs, ys, vs, ws=None):
    """np.interp of ys and of the virgin flag vs at xq (xs ascending). A query within
    ZERO_FIELD_OE of a node takes that node; otherwise it is virgin-derived if EITHER
    bracketing node is. With ws (the sweep each node came from), also returns `bridged`:
    the two bracketing nodes belong to DIFFERENT sweeps (e.g. the return sweep ending at
    0 T and the virgin sweep resuming at +0.5 T), so the interpolated value is a reading of
    neither."""
    y = np.interp(xq, xs, ys)
    tol = _ZERO_FIELD_OE / _OE_PER_T
    j = np.clip(np.searchsorted(xs, xq), 1, xs.size - 1)
    near = np.where(np.abs(xs[j] - xq) <= np.abs(xs[j - 1] - xq), j, j - 1)
    exact = np.abs(xs[near] - xq) <= tol
    v = np.where(exact, vs[near], vs[j - 1] | vs[j])
    if ws is None:
        return y, v
    return y, v, ~exact & (ws[j - 1] != ws[j])


def _ahe_pair(A, Bo):
    """[R_A(B) - R_Bo(-B)]/2 on A's fields, Bo interpolated at -B inside its own range.
    A point whose -B interpolation would bridge two different sweeps of Bo is dropped."""
    BA, RA, vA, _wA = A
    Bb, Rb, vb, wb = Bo
    ok = (-BA >= Bb.min()) & (-BA <= Bb.max())
    BA, RA, vA = BA[ok], RA[ok], vA[ok]
    r_other, v_other, bridged = _interp_flagged(-BA, Bb, Rb, vb, wb)
    keep = ~bridged
    return BA[keep], ((RA - r_other) / 2.0)[keep], (vA | v_other)[keep]


def _ahe_resolved(val, sig):
    """Decline rule for one AHE number: (value, sigma, flag-or-None). A missing or
    non-finite sigma declines. A finite sigma at the float-noise floor (exact input, no
    scatter) is PUBLISHED with the flag sigma_degenerate -- owner decision Q6, 2026-11-14,
    the rule on every probe; ahe_degenerate_sigma_warning says it is not an uncertainty."""
    val = float(val)
    if sig is None or not np.isfinite(sig):
        return None, None, "sigma_degenerate"
    if degenerate_residual_sigma(sig, val):
        return val, float(sig), "sigma_degenerate"
    if abs(sig) >= abs(val):
        return None, float(sig), "unresolved"
    return float(val), float(sig), None


def _ahe_line_fit(B, r, bmin):
    """rho = R0 B + R_ahe sign(B) on |B| >= bmin: ((coef, sigma, residual sd) or None, n).
    None when fewer than _AHE_MIN_FIT_POINTS readings or only one field sign."""
    k = np.abs(B) >= bmin
    n = int(k.sum())
    if n < _AHE_MIN_FIT_POINTS or not ((B[k] > 0).any() and (B[k] < 0).any()):
        return None, n
    X = np.column_stack([B[k], np.sign(B[k])])
    coef, *_ = np.linalg.lstsq(X, r[k], rcond=None)
    res = r[k] - X @ coef
    cov = np.linalg.inv(X.T @ X) * (res @ res) / (n - 2)
    return (coef, np.sqrt(np.diag(cov)), float(np.sqrt(res @ res / (n - 2)))), n


def _ahe_fit_down(B, r, v, bfit):
    """(branch, residual sd of one paired value or None). Coercive field and remanence are
    added later (_ahe_crossing, _ahe_remanence), once it is known whether a step resolved."""
    o = np.argsort(B, kind="stable")
    B, r, v = B[o], r[o], v[o]
    br = HallAHEBranch(field_T=B.tolist(), R_xy_asym_ohm=r.tolist(),
                       virgin_derived=[bool(x) for x in v])
    fit, br.n_fit = _ahe_line_fit(B, r, bfit)
    noise = None
    if fit is None:
        br.flags.append("fit_too_few_points")
    else:
        coef, sig, noise = fit
        br.R0_slope_ohm_per_T, br.R0_slope_sigma_ohm_per_T, why0 = _ahe_resolved(coef[0], sig[0])
        br.R_ahe_ohm, br.R_ahe_sigma_ohm, why1 = _ahe_resolved(coef[1], sig[1])
        br.flags += [f"{tag}_{why}" for tag, why in (("r0", why0), ("rho_ahe", why1)) if why]
    return br, noise


def _ahe_fit_flags(down):
    """The top-level flags for the fit's R0 and R_ahe, read off the down branch so the two
    lists cannot disagree on why (owner decision O1, 2026-11-15: one source of truth). The
    branch's own r0_/rho_ahe_ flag is repeated as it stands; a value the branch has no flag
    for is missing only because the fit did not run (fit_too_few_points): <tag>_unresolved."""
    out = []
    for tag, val in (("r0", down.R0_slope_ohm_per_T), ("rho_ahe", down.R_ahe_ohm)):
        own = [f for f in down.flags if f in (f"{tag}_unresolved", f"{tag}_sigma_degenerate")]
        out += own if own else ([f"{tag}_unresolved"] if val is None else [])
    return out


def _ahe_fit_ladder(B, r, bfit):
    """The fit re-run on |B| >= bfit + d for d in _AHE_LADDER_STEPS_T (rung 0 is the
    published fit). Returns (rungs, R_ahe spread, R0 spread, flags). Each spread is max-min
    over the rungs where that quantity resolved (decline rule as for the fit itself), None
    with fewer than two -- unresolved rungs agree with each other for the wrong reason, so
    they stay listed but do not enter the spread. Flags: rho_ahe_/r0_window_sensitive when
    a spread exceeds max(3 x the largest rung sigma, _AHE_LADDER_REL_FLOOR x the first
    resolved rung); fit_ladder_incomplete (< 2 resolved rho_AHE rungs); fit_ladder_thin
    (exactly 2: a spread over a narrow part of the range)."""
    rungs = []
    for d in _AHE_LADDER_STEPS_T:
        b = float(bfit + d)
        fit, n = _ahe_line_fit(B, r, b)
        if fit is None:
            continue
        coef, sig, _sd = fit
        r0, sr0, _ = _ahe_resolved(coef[0], sig[0])
        ra, sra, _ = _ahe_resolved(coef[1], sig[1])
        rungs.append({"b_min_T": b, "R0_slope_ohm_per_T": r0, "R0_slope_sigma_ohm_per_T": sr0,
                      "R_ahe_ohm": ra, "R_ahe_sigma_ohm": sra, "n_points": n,
                      "unresolved": ra is None})
    flags, spreads = [], {}
    for key, tag in (("R_ahe_ohm", "rho_ahe"), ("R0_slope_ohm_per_T", "r0")):
        sk = key.replace("_ohm", "_sigma_ohm") if key == "R_ahe_ohm" else "R0_slope_sigma_ohm_per_T"
        good = [x for x in rungs if x[key] is not None]
        if len(good) < 2:
            spreads[key] = None
            if key == "R_ahe_ohm":
                flags.append("fit_ladder_incomplete")
            continue
        vals = [x[key] for x in good]
        spread = float(max(vals) - min(vals))
        spreads[key] = spread
        if spread > max(3.0 * max(abs(x[sk]) for x in good),
                        _AHE_LADDER_REL_FLOOR * abs(good[0][key])):
            flags.append(f"{tag}_window_sensitive")
        if key == "R_ahe_ohm" and len(good) == 2:
            flags.append("fit_ladder_thin")
    return rungs, spreads["R_ahe_ohm"], spreads["R0_slope_ohm_per_T"], flags


def _ahe_crossing(B, r, v, noise):
    """Coercive field of the DOWN branch: (value, sigma, flag-or-None). The zero crossing
    nearest B = 0, linear between two adjacent true-branch readings. Withheld when either
    reading is virgin-derived, when they sit more than _AHE_CROSSING_MAX_GAP field steps
    apart (an interpolation, not a measured crossing), when it lies at B >= 0 (the down
    branch reverses at negative field; a sign change at B >= 0 is an offset or an ordinary
    slope, not a reversal), or when sigma >= |value|. sigma = the reading noise propagated
    through the interpolation, in quadrature with bracket/sqrt(12): a switch sharper than
    the grid can sit anywhere between the two readings."""
    s = np.where(np.diff(np.sign(r)) != 0)[0]
    if s.size == 0:
        return None, None, "no_zero_crossing"
    i = int(s[np.argmin(np.abs(B[s]))])
    if v[i] or v[i + 1]:
        return None, None, "coercive_field_virgin_derived"
    step = float(np.median(np.diff(B))) if B.size >= 2 else 0.0
    dB, dr = float(B[i + 1] - B[i]), float(r[i + 1] - r[i])
    if dB > _AHE_CROSSING_MAX_GAP * step:
        return None, None, "coercive_field_unbracketed"
    hc = float(B[i] - r[i] * dB / dr)
    if hc >= 0.0:
        return None, None, "coercive_field_positive"
    if noise is None or not np.isfinite(noise):
        return None, None, "coercive_field_sigma_degenerate"
    sig = float(np.hypot(dB * noise * np.hypot(r[i], r[i + 1]) / dr ** 2, dB / np.sqrt(12.0)))
    val, sig, why = _ahe_resolved(hc, sig)
    return val, sig, (None if why is None else f"coercive_field_{why}")


def _ahe_remanence(B, r, v, noise):
    """rho_down at B = 0: (value, sigma, flag-or-None); sigma is the reading noise carried
    through the interpolation weights."""
    if not (B.size >= 2 and B[0] <= 0.0 <= B[-1]):
        return None, None, "remanence_out_of_range"
    rem, rv = _interp_flagged(np.array([0.0]), B, r, v)
    if rv[0]:
        return None, None, "remanence_virgin_derived"
    if noise is None or not np.isfinite(noise):
        return None, None, "remanence_sigma_degenerate"
    j = int(np.clip(np.searchsorted(B, 0.0), 1, B.size - 1))
    w = 0.0 if B[j] == B[j - 1] else float((0.0 - B[j - 1]) / (B[j] - B[j - 1]))
    val, sig, why = _ahe_resolved(rem[0], noise * float(np.hypot(w, 1.0 - w)))
    return val, sig, (None if why is None else f"remanence_{why}")


def _ahe_branch_noise(B, r):
    """Reading noise of one paired branch from its second differences (B ascending):
    1.4826 MAD / sqrt(6). A linear slope cancels and a single step touches only two of the
    differences, so this sees the noise, not the signal. None with < 5 readings."""
    if B.size < 5:
        return None
    d2 = np.diff(r, 2)
    return float(1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6.0))


def _ahe_step(B, r, bc, usable=None, noise_floor=None):
    """R_ahe at the down-branch reversal field bc (< 0) from the `usable` readings in the
    windows (bc+0.2, bc+1.0) and (bc-1.0, bc-0.2), fitted together as

        rho_down = c + m (B - bc) + R_ahe * w,   w = +1 above bc, -1 below

    so the ordinary slope m is removed locally instead of leaking in as m x 0.6 T (the
    windows' centres sit 1.2 T apart). The windows hold a handful of readings, so their own
    residual sd rests on 1-5 dof; sigma uses the larger of it and `noise_floor` (the whole
    branch's noise, _ahe_branch_noise). Returns (R_ahe, sigma, residual sd, m, sigma_m);
    all None when either window holds < 2 readings or the fit has no residual dof."""
    lo, hi = _AHE_STEP_INNER_T, _AHE_STEP_OUTER_T
    u = np.ones(B.size, bool) if usable is None else usable
    a = u & (B > bc + lo) & (B < bc + hi)
    b = u & (B < bc - lo) & (B > bc - hi)
    if a.sum() < 2 or b.sum() < 2 or a.sum() + b.sum() < 4:
        return None, None, None, None, None
    k = a | b
    X = np.column_stack([np.ones(k.sum()), B[k] - bc, np.where(a[k], 1.0, -1.0)])
    coef, *_ = np.linalg.lstsq(X, r[k], rcond=None)
    res = r[k] - X @ coef
    dof = k.sum() - 3
    try:
        unscaled = np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        return None, None, None, None, None
    sd = float(np.sqrt(res @ res / dof))
    sd_eff = sd if noise_floor is None else max(sd, float(noise_floor))
    return (float(coef[2]), float(sd_eff * np.sqrt(unscaled[2, 2])), sd,
            float(coef[1]), float(sd_eff * np.sqrt(unscaled[1, 1])))


def _ahe_step_background_ok(step, m, sm, r0, sr0):
    """Is the slope under the step the ordinary Hall slope? The windows' local slope m is
    compared with the high-field R0: if they differ by > 3 sigma AND swapping one for the
    other would move the step by > _AHE_STEP_BACKGROUND_TOL of itself (the window centres
    sit 2 x 0.6 T apart), the windows are sitting on something else -- a switch broader than
    the windows, or curvature -- and the step does not measure R_ahe. True when R0 is
    unresolved (nothing to check against; the caller flags that)."""
    if r0 is None or sr0 is None:
        return True
    dm = abs(m - r0)
    return not (dm > 3.0 * float(np.hypot(sm, sr0))
                and 0.6 * dm > _AHE_STEP_BACKGROUND_TOL * abs(step))


def _ahe_hc_from_config(hc, temperature):
    """|H_c| supplied for this temperature (HallCfg.ahe_coercive_field_T, e.g. from M(H) of
    the same sample), matched within temp_interval; None when none is."""
    best = None
    for T, val in (hc.ahe_coercive_field_T or {}).items():
        d = abs(float(T) - temperature)
        if d <= hc.temp_interval and (best is None or d < best[0]):
            best = (d, abs(float(val)))
    return None if best is None else best[1]


def _ahe_branch_analysis(segs, H, R, t, hc, thickness_m, temperature) -> HallAHE:
    """Branch-paired antisymmetrisation of one held-T group (HallCfg.ahe_branch).

    1. Split by sweep direction: down = every decreasing sweep, up = every increasing one
       (virgin 0 -> +Bmax, down +Bmax -> -Bmax, return -Bmax -> 0 gives up = return + virgin).
       The first reading after the temperature change is dropped (hc.ahe_drop_first).
    2. |H_c|: from hc.ahe_coercive_field_T at this temperature, else from the steepest switch
       of the raw down sweep (_ahe_switch_field). The fit and drift window is
       |B| >= max(b_min, H_c + margin): unswitched points would bias both.
    3. Drift (hc.ahe_drift, needs a time column): k from saturated points measured twice in
       the same state (_ahe_drift); R -> R - k (t - <t>) everywhere.
    4. rho_down(B) = [R_down(B) - R_up(-B)]/2. rho_up(B) = -rho_down(-B) identically, so it
       is not reported. Fit rho_down = R0*B + R_ahe*sign(B) on the window; coercive field
       and remanence (only where a step resolved); step estimator at -H_c and a scan
       over trial reversal fields.
    A virgin curve is not a branch of the loop: where a coercive field or remanence would
    rest on a virgin reading it is withheld and flagged, not reported."""
    bmin = float(hc.ahe_b_min_T)
    out = HallAHE(b_min_T=bmin)
    sweeps, out.dropped_first_reading = _ahe_sweeps(segs, H, R, hc.ahe_drop_first)
    if {d for _r, d, _v in sweeps} != {1, -1}:
        out.flags.append("no_paired_branches")
        return out
    # One loop visits each field once per direction. Covering an interval twice means the
    # same temperature was measured again (a separate run, or an aborted sweep and a restart)
    # and grouped together: pairing readings across runs, and one drift fitted across the
    # gap between them, measure nothing (on a real file: finite, absurd values). Declined,
    # not pooled.
    if _ahe_repeated_interval(sweeps, H):
        out.flags.append("multiple_loops_pooled")
        return out
    for _r, d, v in sweeps:
        if v:
            out.flags.append("up_branch_includes_virgin" if d > 0 else "down_branch_includes_virgin")
    hc_val = _ahe_hc_from_config(hc, temperature)
    out.hc_detected_T = _ahe_switch_field(sweeps, H, R)
    hc_disagrees = False
    if hc_val is not None:
        out.hc_source = "config"
        # a supplied H_c is checked against the switch the data show, where they show one
        if out.hc_detected_T is not None:
            dn = [r for r, d, _v in sweeps if d < 0 and r.size >= 2]
            step = max((float(np.median(np.abs(np.diff(H[r])))) / _OE_PER_T for r in dn),
                       default=0.0)
            if abs(hc_val - out.hc_detected_T) > _AHE_HC_AGREE_T + step:
                hc_disagrees = True
                out.flags.append("hc_config_disagrees_with_switch")
    else:
        hc_val = out.hc_detected_T
        if hc_val is not None:
            out.hc_source = "down_sweep_switch"
        else:
            out.flags.append("hc_not_detected")
    out.hc_T = hc_val
    bfit = bmin if hc_val is None else max(bmin, hc_val + hc.ahe_hc_margin_T)
    out.fit_window_min_T = float(bfit)
    Rc = R.astype(float, copy=True)
    if hc.ahe_drift:
        if t is None:
            out.flags.append("drift_no_time_column")
        else:
            k, ks, why = _ahe_drift(sweeps, H, R, t, bfit)
            if why:
                out.flags.append(why)
            else:
                rows = np.concatenate([r for r, _d, _v in sweeps])
                Rc = R - k * (t - float(np.nanmean(t[rows])))
                out.drift_corrected = True
                out.drift_ohm_per_s, out.drift_sigma_ohm_per_s = k, ks
                if _ahe_drift_degenerate(ks, t[rows], R[rows]):
                    out.flags.append("drift_sigma_degenerate")
                elif abs(ks) >= abs(k):
                    # still subtracted: k is a nuisance parameter and its estimate is
                    # unbiased (docs/physics-reference.md, Branch-resolved anomalous Hall, 3)
                    out.flags.append("drift_unresolved")
    safe = np.inf if hc_val is None else hc_val + _AHE_VIRGIN_SAFE_PAST_HC_T
    branch = {}
    for d in (-1, 1):
        rr = np.concatenate([r for r, dd, _v in sweeps if dd == d])
        virg = np.concatenate([np.full(r.size, v) for r, dd, v in sweeps if dd == d])
        sid = np.concatenate([np.full(r.size, i) for i, (r, dd, _v) in enumerate(sweeps)
                              if dd == d])
        B = H[rr] / _OE_PER_T
        virg = virg & (np.abs(B) < safe)          # past H_c + margin a virgin reading IS the branch
        o = np.argsort(B, kind="stable")
        branch[d] = (B[o], Rc[rr][o], virg[o], sid[o])
    down, noise = _ahe_fit_down(*_ahe_pair(branch[-1], branch[1]), bfit)
    out.down = down
    out.flags += _ahe_fit_flags(down)
    out.fit_ladder, out.R_ahe_spread_ohm, out.R0_slope_spread_ohm_per_T, lflags = _ahe_fit_ladder(
        np.asarray(down.field_T), np.asarray(down.R_xy_asym_ohm), bfit)
    out.flags += lflags
    out.R0_slope_ohm_per_T = down.R0_slope_ohm_per_T
    out.R0_slope_sigma_ohm_per_T = down.R0_slope_sigma_ohm_per_T
    out.R_ahe_ohm, out.R_ahe_sigma_ohm = down.R_ahe_ohm, down.R_ahe_sigma_ohm
    if hc_val is None and down.R_ahe_ohm is not None:
        # No switch: none supplied, none on the raw down sweep (hc_not_detected). The
        # high-field intercept is then the curvature of a magnetisation still growing with
        # B (a paramagnet), not an anomalous step: declined (owner decision O5, 2026-11-15),
        # here and in every ladder rung, the numbers kept under `withheld`. A supplied H_c
        # (ahe_coercive_field_T, e.g. from M(H)) asserts a switch and is not declined.
        out.withheld = {"R_ahe_ohm": down.R_ahe_ohm, "R_ahe_sigma_ohm": down.R_ahe_sigma_ohm,
                        "R_ahe_spread_ohm": out.R_ahe_spread_ohm,
                        "fit_ladder_R_ahe_ohm": [x["R_ahe_ohm"] for x in out.fit_ladder or []]}
        down.R_ahe_ohm = down.R_ahe_sigma_ohm = None
        out.R_ahe_ohm = out.R_ahe_sigma_ohm = out.R_ahe_spread_ohm = None
        for x in out.fit_ladder or []:
            x["R_ahe_ohm"] = x["R_ahe_sigma_ohm"] = None
        down.flags.append("rho_ahe_no_switch")
        out.flags.append("rho_ahe_no_switch")
    # step estimator at the supplied/detected reversal field of the down branch
    Bs, rs = np.asarray(down.field_T), np.asarray(down.R_xy_asym_ohm)
    usable = ~np.asarray(down.virgin_derived, bool)
    floor = _ahe_branch_noise(Bs[usable], rs[usable])
    r0, sr0 = out.R0_slope_ohm_per_T, out.R0_slope_sigma_ohm_per_T
    if r0 is None:
        out.flags.append("step_background_unchecked")
    if hc_val is None:
        out.flags.append("step_no_hc")
    elif hc_disagrees:
        # the step at a field where the data show no reversal measures nothing
        out.flags.append("step_hc_disagrees")
    else:
        out.step_bc_T = -hc_val
        s, e, sd, m, sm = _ahe_step(Bs, rs, -hc_val, usable, floor)
        if s is None:
            out.flags.append("step_window_virgin_derived"
                             if _ahe_step(Bs, rs, -hc_val)[0] is not None else "step_window_empty")
        elif not _ahe_step_background_ok(s, m, sm, r0, sr0):
            out.flags.append("step_background_not_ordinary_hall")
        else:
            out.R_ahe_step_ohm, out.R_ahe_step_sigma_ohm, why = _ahe_resolved(s, e)
            if why:
                out.flags.append(f"step_{why}")
            if noise is None:
                noise = sd
    # scan every trial reversal field; report the largest step significant at >= 5 sigma
    if Bs.size:
        trials = np.arange(float(Bs.min()) + _AHE_STEP_INNER_T + 0.3, -0.05, 0.1)
        scan = [(bc, *_ahe_step(Bs, rs, bc, usable, floor)) for bc in trials]
        scan = [x[:3] for x in scan if x[1] is not None and np.isfinite(x[2])
                and not degenerate_residual_sigma(x[2], x[1])
                and abs(x[1]) >= _AHE_SCAN_MIN_SIGNIFICANCE * x[2]
                and _ahe_step_background_ok(x[1], x[4], x[5], r0, sr0)]
        if scan:
            bc, s, e = max(scan, key=lambda x: abs(x[1]))
            out.R_ahe_step_scan_ohm, out.R_ahe_step_scan_sigma_ohm = float(s), float(e)
            out.step_scan_bc_T = float(round(bc, 3))
        else:
            out.flags.append("step_scan_not_significant")
    # coercive field and remanence describe a reversal: reported only where one estimator
    # sees a step at >= 5 sigma. The 1-sigma rule lets a noise-level step through now and
    # then, and the "crossing" of pure noise is not a coercive field.
    vd = ~usable
    if not any(v is not None and e is not None and abs(v) >= _AHE_SCAN_MIN_SIGNIFICANCE * e
               for v, e in ((out.R_ahe_ohm, out.R_ahe_sigma_ohm),
                            (out.R_ahe_step_ohm, out.R_ahe_step_sigma_ohm))):
        down.flags += ["coercive_field_no_significant_step", "remanence_no_significant_step"]
    else:
        # M reverses where the ANOMALOUS part crosses zero; with a steep ordinary slope the
        # zero of R0*B + R_ahe*m sits elsewhere. Remove the fitted R0*B where it resolved.
        r_anom = rs - (out.R0_slope_ohm_per_T or 0.0) * Bs
        down.coercive_field_T, down.coercive_field_sigma_T, why = _ahe_crossing(Bs, r_anom, vd, noise)
        if why:
            down.flags.append(why)
        down.remanence_ohm, down.remanence_sigma_ohm, why = _ahe_remanence(Bs, rs, vd, noise)
        if why:
            down.flags.append(why)
    if thickness_m:
        g = hc.geometry_sign

        def sc(x, signed=True):
            return None if x is None else float(x * thickness_m * (g if signed else 1))
        out.R0, out.R0_sigma = sc(out.R0_slope_ohm_per_T), sc(out.R0_slope_sigma_ohm_per_T, False)
        out.rho_ahe_ohm_m, out.rho_ahe_sigma_ohm_m = sc(out.R_ahe_ohm), sc(out.R_ahe_sigma_ohm, False)
        out.rho_ahe_step_ohm_m = sc(out.R_ahe_step_ohm)
        out.rho_ahe_step_sigma_ohm_m = sc(out.R_ahe_step_sigma_ohm, False)
        out.rho_ahe_step_scan_ohm_m = sc(out.R_ahe_step_scan_ohm)
        out.rho_ahe_step_scan_sigma_ohm_m = sc(out.R_ahe_step_scan_sigma_ohm, False)
        out.rho_ahe_spread_ohm_m = sc(out.R_ahe_spread_ohm, False)
        out.R0_spread = sc(out.R0_slope_spread_ohm_per_T, False)
        if out.withheld is not None:
            w = out.withheld
            w["rho_ahe_ohm_m"], w["rho_ahe_sigma_ohm_m"] = sc(w["R_ahe_ohm"]), sc(w["R_ahe_sigma_ohm"], False)
            w["rho_ahe_spread_ohm_m"] = sc(w["R_ahe_spread_ohm"], False)
    return out


def _ahe_capability(points, has_thickness, requested) -> Capability:
    """anomalous_hall: applicable only when the opt-in branch path published rho_AHE."""
    from cryosweep_core.analyzers.hall import Capability
    name = "anomalous_hall"
    if not requested:
        # Recognized-but-deferred (2026-09-05): decomposing rho_xy = R0*B + R_s*mu0*M
        # requires M(H) of the SAME sample, which no file in this corpus provides. See
        # docs/physics-reference.md, "Anomalous Hall effect".
        return Capability(name=name, applicable=False,
                          reason="requires M(H) of the same sample measured in a magnetometer "
                                 "(VSM/MPMS) to demonstrate saturation; or opt in to the "
                                 "branch-resolved analysis, which ASSERTS M saturated above "
                                 "the saturation field B_min"
                                 " [CLI: --ahe-branch, --ahe-bmin]")
    ahes = [p.ahe for p in points if p.ahe is not None]
    if any(a.rho_ahe_ohm_m is not None or a.rho_ahe_step_ohm_m is not None for a in ahes):
        return Capability(name=name, applicable=True,
                          reason="branch-paired antisymmetrisation (down branch): rho_AHE from "
                                 "the high-field intercept over |B| >= max(b_min, H_c + margin), "
                                 "assuming M saturated there (not verified without M(H)), and "
                                 "from the reversal step at -H_c (no saturation assumption)")
    usable = [a for a in ahes
              if not {"no_paired_branches", "multiple_loops_pooled"} & set(a.flags)]
    if not usable and any("multiple_loops_pooled" in a.flags for a in ahes):
        why = ("every loop with both sweep directions shares its temperature with another "
               "run (multiple_loops_pooled); analyse the runs as separate files")
    elif not usable:
        why = "no field loop contains both sweep directions"
    elif all("rho_ahe_no_switch" in a.flags for a in usable):
        why = ("no switch detected at any temperature (hc_not_detected): the high-field "
               "intercept is curvature, not an anomalous step (rho_ahe_no_switch) -- see "
               "ahe.withheld; supply --ahe-hc where M(H) shows a switch")
    elif not has_thickness:
        why = "thickness required for rho_AHE (only the step in Ohm is measured)"
    else:
        why = "rho_AHE unresolved at every temperature (sigma >= |rho_AHE|)"
    return Capability(name=name, applicable=False, reason=why)


def ahe_stage_b_warning(points) -> str | None:
    """Once a resolved anomalous step exists, Stage B's straight line through the averaged
    loop is not R0 -- say so where the reader is looking."""
    hit = [p.temperature for p in points if p.ahe is not None
           and (p.ahe.R_ahe_ohm is not None or p.ahe.R_ahe_step_ohm is not None)]
    if not hit:
        return None
    return (f"anomalous Hall step resolved at {len(hit)} temperature(s): Stage B R_H (and the "
            f"carrier density derived from it) fits one line through the anomalous step, so "
            f"it is not the ordinary Hall coefficient there — use ahe.R0")


def ahe_degenerate_sigma_warning(points) -> str | None:
    """One warning for AHE values published with a float-noise sigma (Q6, as for R_H)."""
    hit = [p.temperature for p in points if p.ahe is not None
           and any(f.endswith("_sigma_degenerate")
                   for f in [*p.ahe.flags, *((p.ahe.down.flags if p.ahe.down else []))])]
    if not hit:
        return None
    return (f"ahe: {len(hit)} temperature(s) carry a sigma at the float-noise floor "
            f"(flag *_sigma_degenerate): the input has no scatter there, so those sigmas "
            f"are not uncertainty estimates")


#: Each AHE setting and the CLI flag that sets it, for the no-effect warnings below.
_AHE_CFG_FLAGS = {"ahe_b_min_T": "--ahe-bmin", "ahe_hc_margin_T": "--ahe-hc-margin",
                  "ahe_coercive_field_T": "--ahe-hc", "ahe_drift": "--no-ahe-drift",
                  "ahe_drop_first": "--ahe-keep-first"}


def ahe_config_warnings(hc, temperatures=None, probe="hall") -> list[str]:
    """Say when an AHE setting does nothing, instead of ignoring it silently: settings
    without ahe_branch; an ahe_coercive_field_T temperature no analysed loop matches
    within temp_interval; any AHE setting on hall_tdep, which has no field loops."""
    from cryosweep_core.config import HallCfg
    fields = HallCfg.model_fields
    changed = [k for k in _AHE_CFG_FLAGS
               if getattr(hc, k) != fields[k].get_default(call_default_factory=True)]
    named = ", ".join(f"{k} ({_AHE_CFG_FLAGS[k]})" for k in changed)
    if probe == "hall_tdep":
        if hc.ahe_branch or changed:
            what = ", ".join(["ahe_branch (--ahe-branch)"] * bool(hc.ahe_branch) + [named] * bool(named))
            return [f"{what} ignored by hall_tdep: the branch-resolved anomalous-Hall analysis "
                    f"runs on held-temperature field loops (probe hall)"]
        return []
    if not hc.ahe_branch:
        return [f"{named} set without ahe_branch (--ahe-branch): no effect"] if changed else []
    out = []
    if temperatures is not None:
        for T in sorted(hc.ahe_coercive_field_T or {}):
            if not any(abs(float(T) - float(t)) <= hc.temp_interval for t in temperatures):
                out.append(f"ahe_coercive_field_T (--ahe-hc) given for {float(T):g} K, but no loop "
                           f"was analysed within temp_interval ({hc.temp_interval:g} K) of it: "
                           f"ignored")
    return out
