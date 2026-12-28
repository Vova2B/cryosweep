"""Branch-paired odd/even separation of a longitudinal field loop (Qt-free).

Why: voltage contacts that are not exactly opposite each other pick up part of the Hall
voltage. In a ferromagnet that pickup is odd under (B, M) -> (-B, -M) and hysteretic, so a
one-branch MR = [rho(H_max) - rho(0)]/rho(0) carries it and can even have the wrong sign.
Plain field-sorted symmetrisation does not help: at a given B the two branches are in
opposite magnetic states. The pairing that does remove it maps each reading onto its
time-reversal mirror - the other sweep direction at -B:

    E(B) = [R_main(B) + R_comp(-B)] / 2     (even part)
    O(B) = [R_main(B) - R_comp(-B)] / 2     (odd part: Hall pickup + anything odd in B, M)

`main` is the sweep that runs from one field extreme to the other (+B_max -> -B_max for the
usual protocol); `comp` is the opposite-direction branch: the return sweep after it, and - only
for fields the return does not reach - the virgin curve before it (flag `virgin_branch_paired`;
below the coercive field the virgin state is not the mirror of the main branch).

rho(0) is the MEASURED zero-field even value [R_down(0) + R_return(0)]/2: the two readings are
in opposite remanent states, so the odd part cancels. Two baselines (`rho0_baseline`):

* "remanent_pair" (default, 0.8.0): the time-reversal pair of remanent states - the full
  branch at B = 0 (the descending branch in the usual protocol) and the return branch's
  ARRIVAL at B = 0 (its first reading at |B| <= zero_tol). Readings after the arrival (a dwell
  at 0 T, relaxing remanence) are not the mirror of a mid-sweep reading and are never used.
  down(0) (`rho0_down`): "interpolate" (default) = linear interpolation to B = 0 between the two
  CONSECUTIVE down-branch readings that bracket 0, accepted when they are at most
  _BRACKET_STEPS x the local main-branch field step near 0 apart (a reading at exactly 0 T is
  used as is); a gap around 0 (`rho0_down_gap_at_zero`) or no crossing
  (`rho0_down_no_bracket`) -> declined, never extrapolated or bridged. With the nearer reading
  within zero_tol the rho(0) counts as measured; otherwise it is a flagged interpolation
  (`rho0_interpolated`). "nearest" = the reading nearest 0 Oe
  (below the ordering temperature that reading may already sit past zero, where rho(B) is
  steep).
* "main_post_mean" (the pre-R9 rule): on each branch the reading nearest 0 Oe.

Both values are reported (`rho0_remanent_pair`, `rho0_main_post_mean`); the one chosen is
`rho_zero_field`, with the readings behind it in `rho0_readings`. The virgin branch is never
used. Interpolating E(B) across the coarse low-field points would cut through the low-field
cusp; each branch is interpolated to B = 0 on its own only when it has no reading at |B| <=
zero_tol (flag `rho0_interpolated`); zero_tol defaults to half the main-branch field step near
0 T, capped at 500 Oe. A missing remanent reading declines the MR (`rho0_remanent_pair_missing`,
`rho0_unavailable`): the other baseline needs the same two branches, so it is no fallback.
Owner-decided fallback (remanent_pair only, per loop): where the pair is missing, rho(0) = the
mean of the zero-field reading(s) taken BEFORE the loop - the readings that lead the loop at
|B| <= zero_tol before the field first leaves zero - flagged `rho0_preloop_fallback` (and still
`rho0_remanent_pair_missing`). Guard: each must be at the loop's held temperature (median of
the full branch) within `temp_tol_k`, else the MR declines (`rho0_preloop_off_temperature`).
No temperatures given, or no such reading -> declined as above. Its band is the one value.
Drift extrapolation (owner: "Corrected, band + flag"): a rho(0) reading taken outside the
drift-fit window (the time span of the saturated readings the drift fit keeps) by MORE than
its own branch's sweep time from b_sat to 0 (b_sat / median |dB/dt| of that branch) carries an
extrapolated drift correction. rho_zero_field keeps the corrected value; `rho0_uncorrected` is
the same rho(0) with those readings uncorrected, the band (rho0_band_min/max) spans both, flag
`rho0_drift_extrapolated`, `rho0_drift_rel_shift` = rho0_uncorrected / rho_zero_field - 1. A
return(0) reached by the continuing sweep (just after the last saturated reading) is not one.

Linear time drift is fitted first from repeated saturated readings (|B| >= b_sat on a side
visited by two branches): R = f_side(B) + k*(t - t_mean), f a per-side quadratic shared by the
visits. No time column, or no doubly-visited saturated side -> `drift_not_estimable` and no
correction (never a guessed rate).

Formulas and caveats: docs/physics-reference.md, "Field symmetrisation of longitudinal
channels".
"""
from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict

from cryosweep_core.config import QualityCfg
from cryosweep_core.robust import OUTLIER_MIN_N, _center_scale

DEFAULT_B_SAT_OE = 10000.0      # repeated-point drift fit uses |B| >= 1 T
DEFAULT_ZERO_TOL_OE = None      # auto: half the main-branch field step near 0 T, capped ...
ZERO_TOL_CAP_OE = 500.0         # ... at 0.05 T (a "measured" zero-field reading)
_MIRROR_TOL_FRAC = 1e-3         # mirror field may miss the comp range by 0.1 % of max|B|
_RUN_FRAC = 0.05               # zig-zag threshold for counting sweep runs (fraction of span)
_BIPOLAR_FRAC = 0.5             # each polarity must reach >= 50 % of max|B|
_ODD_SIGMA = 3.0                # odd point resolved when |O| > 3 sigma_O + interpolation bound
_ODD_MIN_POINTS = 2             # ... at >= 2 readings (one 3-sigma excursion is not evidence)
RHO0_BASELINES = ("remanent_pair", "main_post_mean")
DEFAULT_RHO0_BASELINE = "remanent_pair"
RHO0_DOWN_METHODS = ("interpolate", "nearest")
_BRACKET_STEPS = 1.5            # down(0) bracket: consecutive readings <= 1.5 local steps apart
_SWEEP_STEP_REL = 0.25          # a return arrival whose step differs from the return's own step
                                # by more than 25 % is a separate end reading, not a swept one
END0_REL_TOL = 0.005            # rho0_end_reading_differs: |rho0_end0 / rho0 - 1| > 0.5 %
DEFAULT_RHO0_DOWN = "interpolate"
DEFAULT_OUTLIER_K = QualityCfg().outlier_k   # the outlier rule's k (quality.outlier_k), not a new one
_CLIP_MAX_FITS = 30             # drift-fit clipping: refits until the marked set is stable, at most 30
#: readings whose relative drift-fit residual the outlier rule marks were left out of the drift
#: fit only (count in `drift_fit_outliers_excluded`); E(B), O(B) and rho(0) keep them
DRIFT_FIT_OUTLIERS = "drift_fit_outliers_excluded"
#: backstop: a drift-corrected reading behind rho(0), the 0 T end reading or the even part is not
#: positive, so the MR would imply a resistance at or below zero: declined, never reported
MR_NONPOSITIVE = "mr_nonpositive_declined"


class FieldSymmetrization(BaseModel):
    model_config = ConfigDict(extra="ignore")
    applicable: bool = False
    reason: str = ""
    flags: list[str] = []
    rho_zero_field: float | None = None          # even rho(0), Ohm*cm
    rho_zero_field_source: str = ""              # "measured" | "interpolated" | ""
    rho_zero_field_max_abs_oe: float | None = None  # larger |B| of the two "zero" readings
    mr_percent_at_max_field: float | None = None # even MR at max_abs_field_oe
    max_abs_field_oe: float | None = None        # largest |B| with an even value on BOTH signs
    odd_max_abs: float | None = None             # max |O(B)|, Ohm*cm
    odd_fraction: float | None = None            # odd_max_abs / rho(0)
    noise_fraction: float | None = None          # single-reading scatter / rho(0)
    odd_significant: bool | None = None          # odd part resolved above noise + interp bound
    drift_per_hour: float | None = None          # Ohm*cm per hour (removed before pairing)
    drift_sigma_per_hour: float | None = None
    b_sat_oe: float | None = None
    zero_field_tol_oe: float | None = None       # |B| tolerance a "measured" rho(0) used
    zero_field_tol_source: str = ""              # "auto" (half the step near 0 T) | "config"
    rho0_baseline: str = ""                      # "remanent_pair" | "main_post_mean" (chosen)
    rho0_down_method: str = ""                   # "interpolate" | "nearest" (down(0) reading)
    rho0_readings: list[dict] = []               # the readings behind the chosen rho(0)
    rho0_remanent_pair: float | None = None      # both baselines, side by side (never merged)
    rho0_main_post_mean: float | None = None
    # owner decision "both, swept is main": rho_zero_field uses the return's last SWEPT reading
    # (held); rho0_end0 the separate 0 T end reading taken after the magnet stopped. Equal
    # (band zero) when the return reaches 0 T on its own sweep step (rho0_end_reading None).
    rho0_end0: float | None = None
    rho0_band_min: float | None = None
    rho0_band_max: float | None = None
    rho0_end_reading_rel_diff: float | None = None   # rho0_end0 / rho_zero_field - 1
    rho0_end_reading: dict | None = None         # the 0 T end reading, or None
    mr_percent_at_max_field_end0: float | None = None
    mr_percent_end0: list[float] = []
    # drift extrapolation (flag rho0_drift_extrapolated): rho(0) with the readings that lie
    # outside the drift-fit window by more than their branch's sweep time from b_sat to 0
    # uncorrected; None when no reading does
    rho0_uncorrected: float | None = None
    rho0_drift_rel_shift: float | None = None    # rho0_uncorrected / rho_zero_field - 1
    mr_percent_at_max_field_uncorrected: float | None = None
    field: list[float] = []                     # Oe, main-branch fields with a mirror reading
    rho_even: list[float] = []
    rho_odd: list[float] = []
    mr_percent: list[float] = []
    # per `field` point: where its mirror reading at -B came from - "return" (a genuine
    # time-reversal pair) | "virgin" (completed from the virgin curve, flag virgin_branch_paired)
    # | "return_gap" (on the return, but interpolated across a hole wider than 1.5 of the
    # return's local steps: not a measured pair, never used)
    pair_source: list[str] = []
    # main-branch fields (Oe) whose mirror value is interpolated on the opposite branch ACROSS
    # that branch's switching (its steepest step): a genuine pair on a coarse return, kept and
    # flagged (both_pairs_interp_across_switch), never dropped
    interp_across_switch_oe: list[float] = []
    main_branch: str = ""                        # "down" | "up": the full branch's direction
    # readings the outlier rule marked on the drift fit's relative residuals and left out of the
    # drift fit and its window only (flag drift_fit_outliers_excluded); with drift_not_estimable,
    # the readings left were too few (or rank-deficient) for the drift fit
    drift_fit_outliers_excluded: int = 0


def _declined(reason, flags, **kw) -> FieldSymmetrization:
    return FieldSymmetrization(applicable=False, reason=reason,
                               flags=sorted(set(flags) | {"odd_not_removed"}), **kw)


def _runs(H, thr):
    """Zig-zag split of H (time order) into monotonic runs; a reversal counts only once the
    field has moved back by more than thr. Returns [(i_start, i_end)] sharing turning points."""
    n = H.size
    lo = hi = 0
    d, i0 = 0, n
    for i in range(1, n):
        if H[i] > H[hi]:
            hi = i
        if H[i] < H[lo]:
            lo = i
        if H[hi] - H[lo] > thr:
            d, i0 = (1 if hi > lo else -1), i
            break
    if d == 0:
        return [(0, n - 1)]
    runs, start = [], 0
    ext = hi if d > 0 else lo
    for i in range(i0 + 1, n):
        if (H[i] - H[ext]) * d >= 0:
            ext = i
        elif (H[ext] - H[i]) * d > thr:
            runs.append((start, ext))
            start, d, ext = ext, -d, i
    runs.append((start, n - 1))
    return runs


def _underdetermined(X, keep, ncol):
    """The drift fit's rank and n check on the readings in keep."""
    return bool(keep.sum() <= ncol + 1 or np.linalg.matrix_rank(X[keep]) < ncol)


def _clip_keep(X, y, ncol, outlier_k):
    """Readings the drift fit keeps. cryosweep's outlier rule (robust.outlier_mask: median +-
    k*1.4826*MAD, k = quality.outlier_k) applied to the fit's RELATIVE residuals (residual /
    fitted value): marked readings are left out and the fit repeated until the marked set is
    stable (at most _CLIP_MAX_FITS fits). Fewer than OUTLIER_MIN_N readings: no clipping (MAD
    too unstable, as for quality.exclude_outliers). Stops at a marked set that leaves the fit
    under-determined (_underdetermined); the caller checks the returned set, the capped one
    included."""
    keep = np.ones(y.size, dtype=bool)
    if y.size < OUTLIER_MIN_N:
        return keep
    for _ in range(_CLIP_MAX_FITS):
        if _underdetermined(X, keep, ncol):
            return keep
        coef, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
        fit = X @ coef
        with np.errstate(divide="ignore", invalid="ignore"):
            r = (y - fit) / np.abs(fit)
        fin = np.isfinite(r)
        if not np.any(fin & keep):
            break
        med, s = _center_scale(r[fin & keep])
        if not s > 0:
            break
        new = fin & (np.abs(r - med) <= outlier_k * s)
        if np.array_equal(new, keep):
            break
        keep = new
    return keep


def _drift(groups, b_sat, outlier_k=DEFAULT_OUTLIER_K):
    """groups: list of (H, R, t) per branch (turning points counted once). A side (sign of B)
    informs the drift only when >= 2 branches visit it at |B| >= b_sat. The fit leaves out the
    readings _clip_keep marks (gross readings would otherwise steer the unweighted fit); they
    leave the drift fit only, and its window. Returns (k, sigma, n_marked, t_kept, dropped): k
    and sigma in R-unit per second, t_kept the times of the readings the fit kept
    (_drift_window), dropped the (degree, n_marked) pairs whose clipped fit was under-determined
    (too few kept readings or rank-deficient), each followed by the next lower degree, as an
    under-determined unclipped fit is. No degree left: k and sigma None, n_marked from the last
    dropped degree (zero when nothing was clipped), t_kept None."""
    sides = []
    for side in (+1, -1):
        visits = []
        for H, R, tt in groups:
            m = side * H >= b_sat
            if m.any():
                visits.append((H[m], R[m], tt[m]))
        if len(visits) >= 2:
            sides.append((side, visits))
    if not sides:
        return None, None, 0, None, []
    dropped = []
    for deg in (2, 1, 0):
        rows, ys, ts = [], [], []
        ncol = len(sides) * (deg + 1) + 1
        for j, (side, visits) in enumerate(sides):
            for H, R, tt in visits:
                for h, r, ti in zip(H, R, tt):
                    x = np.zeros(ncol)
                    b = h / 1e4
                    for p in range(deg + 1):
                        x[j * (deg + 1) + p] = b ** p
                    x[-1] = ti
                    rows.append(x); ys.append(r); ts.append(float(ti))
        X = np.array(rows); y = np.array(ys); tk = np.array(ts)
        X[:, -1] -= X[:, -1].mean()
        if X.shape[0] <= ncol + 1 or np.linalg.matrix_rank(X) < ncol:
            continue
        keep = _clip_keep(X, y, ncol, outlier_k)
        n_marked = int((~keep).sum())
        if _underdetermined(X, keep, ncol):
            dropped.append((deg, n_marked))
            continue
        Xk, yk = X[keep], y[keep]
        coef, *_ = np.linalg.lstsq(Xk, yk, rcond=None)
        res = yk - Xk @ coef
        dof = Xk.shape[0] - ncol
        try:
            cov = np.linalg.inv(Xk.T @ Xk) * float(res @ res) / dof
        except np.linalg.LinAlgError:
            continue
        k, sk = float(coef[-1]), float(np.sqrt(cov[-1, -1])) if cov[-1, -1] >= 0 else float("nan")
        if np.isfinite(k) and np.isfinite(sk):
            return k, sk, n_marked, tk[keep], dropped
    return None, None, (dropped[-1][1] if dropped else 0), None, dropped


def _drift_window(t_kept):
    """(t_first, t_last) of the saturated readings the drift fit keeps (t_kept from _drift), or
    None: readings the clip marks leave the window as well as the fit."""
    if t_kept is None or not np.size(t_kept):
        return None
    return float(np.min(t_kept)), float(np.max(t_kept))


def _noise(R):
    """Single-reading scatter from robust second differences along the sweep (sigma*sqrt(6))."""
    if R.size < 5:
        return None
    d2 = np.diff(R, 2)
    mad = float(np.median(np.abs(d2 - np.median(d2))))
    return 1.4826 * mad / np.sqrt(6.0)


def _interp_bound(cB, cR, x):
    """Linear-interpolation error bound at x on the comp curve: |f''|/2 * (x-a)(b-x), with f''
    from the neighbouring second divided differences (conservative; includes noise)."""
    out = np.zeros(x.size)
    if cB.size < 3:
        return out
    h = np.diff(cB)
    f2 = np.zeros(cB.size)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.diff(cR) / h
        f2[1:-1] = 2.0 * np.diff(s) / (h[1:] + h[:-1])
    f2 = np.nan_to_num(np.abs(f2))
    j = np.clip(np.searchsorted(cB, x) - 1, 0, cB.size - 2)
    a, b = cB[j], cB[j + 1]
    on_node = np.isclose(x, a) | np.isclose(x, b)
    curv = np.maximum(f2[j], f2[j + 1])
    out = np.where(on_node, 0.0, 0.5 * curv * (x - a) * (b - x))
    return np.abs(out)


_SWITCH_STEP_RATIO = 4.0         # a switching: the branch's largest |dR| >= 4x its median |dR|


def _across_switch(Bp, cB, cR, jitter):
    """True where the mirror field -Bp is interpolated (not itself a reading, within the
    setpoint jitter) inside the bracket of the opposite branch's switching: its steepest step
    |dR| between consecutive readings, counted as a switching only when it is at least
    _SWITCH_STEP_RATIO times the branch's median |dR| (a smooth, non-hysteretic branch has no
    such step). Linear interpolation across it cuts through the reversal."""
    out = np.zeros(Bp.size, bool)
    if cB.size < 4:
        return out
    dR = np.abs(np.diff(cR))
    js = int(np.argmax(dR))
    med = float(np.median(dR))
    if not (dR[js] > 0 and dR[js] >= _SWITCH_STEP_RATIO * med):
        return out
    lo, hi = cB[js], cB[js + 1]
    m = -Bp
    inside = (m > lo + jitter) & (m < hi - jitter)
    return inside


def _mirror_gaps(Bp, cB, jitter):
    """The down(0) bracket rule applied to every mirror: True where the mirror field -Bp is
    not an opposite-branch reading itself (within the setpoint jitter) and its two bracketing
    readings (cB, sorted) are more than _BRACKET_STEPS local steps of THAT branch apart -- a
    hole in the return, never bridged. The local step: median spacing of the neighbouring
    readings, the bracket itself excluded. A uniformly coarse return is not a hole."""
    d = np.diff(cB)
    out = np.zeros(Bp.size, bool)
    if d.size < 2:
        return out
    for i, b in enumerate(Bp):
        m = -b
        j = int(np.searchsorted(cB, m))
        if j <= 0 or j >= cB.size:
            continue                                  # at or beyond the end: no bracket
        lo, hi = cB[j - 1], cB[j]
        if min(m - lo, hi - m) <= jitter:
            continue                                  # the mirror IS a reading
        nb = np.concatenate([d[max(0, j - 4): j - 1], d[j: j + 3]])
        nb = nb[nb > jitter]
        if not nb.size:
            continue
        out[i] = (hi - lo) > _BRACKET_STEPS * float(np.median(nb)) + jitter
    return out


def symmetrize_field_loop(H, R, t=None, *, b_sat_oe: float = DEFAULT_B_SAT_OE,
                          zero_tol_oe: float | None = DEFAULT_ZERO_TOL_OE,
                          rho0_baseline: str = DEFAULT_RHO0_BASELINE,
                          rho0_down: str = DEFAULT_RHO0_DOWN, temp=None,
                          temp_tol_k: float | None = None,
                          outlier_k: float = DEFAULT_OUTLIER_K) -> FieldSymmetrization:
    """Odd/even separation of one field loop. H (Oe), R (any resistance/resistivity unit;
    results carry the same unit), t (s) - all in acquisition order. Non-finite rows dropped.
    rho0_baseline: "remanent_pair" | "main_post_mean"; rho0_down: "interpolate" | "nearest"
    (down(0) of the remanent pair; module docstring). temp (K, acquisition order) and
    temp_tol_k: only for the pre-loop rho(0) fallback (module docstring); None -> no fallback.
    outlier_k: the outlier rule's k (quality.outlier_k) for clipping the drift fit (_clip_keep)."""
    if rho0_baseline not in RHO0_BASELINES:
        raise ValueError(f"rho0_baseline must be one of {RHO0_BASELINES}, got {rho0_baseline!r}")
    if rho0_down not in RHO0_DOWN_METHODS:
        raise ValueError(f"rho0_down must be one of {RHO0_DOWN_METHODS}, got {rho0_down!r}")
    H = np.asarray(H, float); R = np.asarray(R, float)
    tt = None if t is None else np.asarray(t, float)
    TT = None if temp is None or temp_tol_k is None else np.asarray(temp, float)
    ok = np.isfinite(H) & np.isfinite(R)
    if tt is not None:
        ok &= np.isfinite(tt)
    H, R = H[ok], R[ok]
    if TT is not None:
        TT = TT[ok]
    if tt is not None:
        tt = tt[ok]
        order = np.argsort(tt, kind="stable")
        H, R, tt = H[order], R[order], tt[order]
        if TT is not None:
            TT = TT[order]
    flags: list[str] = []
    if H.size < 6:
        return _declined("fewer than 6 readings in the loop", flags)
    hmax = float(np.max(np.abs(H)))
    if hmax <= 0 or H.max() < _BIPOLAR_FRAC * hmax or H.min() > -_BIPOLAR_FRAC * hmax:
        return _declined("unipolar sweep: odd/even separation needs both field polarities "
                         "(|B| >= 50 % of the maximum on each side)", flags + ["unipolar"])
    span = float(H.max() - H.min())
    runs = _runs(H, _RUN_FRAC * span)
    # main = first run that traverses (almost) the whole field span
    full = [i for i, (a, b) in enumerate(runs)
            if abs(H[b] - H[a]) >= (1 - 2 * _RUN_FRAC) * span]
    if not full:
        return _declined("no sweep runs from one field extreme to the other", flags)
    im = full[0]
    pre_runs, post_runs = runs[:im], runs[im + 1:]
    if len(pre_runs) > 1 or len(post_runs) > 1:
        return _declined(f"{len(runs)} sweep runs in one setpoint group (repeated loops); "
                         "the branches cannot be paired unambiguously",
                         flags + ["multiple_loops_in_group"])
    if not post_runs:
        return _declined("no return sweep after the full branch: the virgin curve alone is "
                         "not the mirror of the main branch", flags + ["no_return_branch"])
    a, b = runs[im]
    s0 = int(np.sign(H[a]))                      # +1: main is the down branch (+B_max -> -B_max)
    main = np.arange(a, b + 1)
    post = np.arange(b, runs[im + 1][1] + 1)     # shares the turning point with main
    pre = np.arange(0, a + 1) if pre_runs else np.arange(0)
    # comp: return branch, plus virgin readings beyond the return's reach on the start side
    cidx = list(post)
    if pre.size:
        reach = H[post].max() if s0 > 0 else H[post].min()
        extra = pre[(H[pre] - reach) * s0 > 0]
        if extra.size:
            cidx += list(extra)
            flags.append("virgin_branch_paired")
    cidx = np.array(sorted(set(cidx)))

    # ---- drift (repeated saturated readings), removed before any pairing ----
    k = sk = None
    dwin = None
    n_clip, dropped = 0, []
    if tt is None:
        flags.append("drift_not_estimable")
    else:
        groups = [(H[ix], R[ix], tt[ix]) for ix in
                  (pre[:-1] if pre.size else pre, main, post[1:]) if ix.size]
        k, sk, n_clip, t_kept, dropped = _drift(groups, b_sat_oe, outlier_k)
        if k is None:
            flags.append("drift_not_estimable")
        else:
            dwin = _drift_window(t_kept)
        if n_clip:
            flags.append(DRIFT_FIT_OUTLIERS)
    clip_note = "" if not n_clip else (
        f"; {n_clip} reading(s) outside median ± {outlier_k:g}·MAD of the drift fit's relative "
        + ("residuals left out of the drift fit and its window (kept in the even part and "
           "rho(0))" if k is not None else
           "residuals marked, and the readings left are too few (or rank-deficient) for the "
           "drift fit at every degree: drift not estimable, no correction"))
    if dropped and k is not None:
        clip_note += ("; the outlier rule left the drift fit under-determined at degree "
                      + ", ".join(f"{d} ({n} reading(s) marked)" for d, n in dropped)
                      + ", so a lower degree was fitted")
    Rc = R.copy()
    if k is not None:
        Rc = R - k * (tt - tt.mean())

    # ---- rho(0): measured zero-field readings of opposite remanent state ----
    # Each branch keeps its own remanent state, so the two zero-field values are taken (or, as
    # a flagged fallback, interpolated) PER BRANCH and only then averaged. E(B) itself is never
    # interpolated across B = 0: between the coarse low-field mirror readings it cuts through
    # the reversal and the low-field cusp.
    # Tolerance: half the main-branch field step near 0 T (a reading within half a step IS the
    # sweep's zero-field point), capped at ZERO_TOL_CAP_OE; an explicit zero_tol_oe overrides.
    # local main-branch field step near 0 T (the auto tolerance and the down(0) bracket use it)
    hm = H[main]
    j0 = int(np.argmin(np.abs(hm)))
    steps = np.abs(np.diff(hm[max(0, j0 - 2): j0 + 3]))
    steps = steps[steps > 0]
    step = float(np.median(steps)) if steps.size else float("nan")
    if zero_tol_oe is None:
        zero_tol_oe = min(0.5 * step, ZERO_TOL_CAP_OE) if np.isfinite(step) else ZERO_TOL_CAP_OE
        tol_src = "auto"
    else:
        zero_tol_oe, tol_src = float(zero_tol_oe), "config"

    def _reading(j, branch):
        return {"branch": branch, "how": "measured",
                "time_s": (None if tt is None else float(tt[j])),
                "field_oe": float(H[j]), "value": float(Rc[j]),
                "value_uncorrected": float(R[j])}

    def _interp(jn, jp, branch):
        """Per-branch linear interpolation to B = 0 between readings jn (B < 0), jp (B > 0)."""
        w = -H[jn] / (H[jp] - H[jn])
        return {"branch": branch, "how": "interpolated",
                "time_s": (None if tt is None else float(tt[jn] + w * (tt[jp] - tt[jn]))),
                "field_oe": 0.0, "value": float(Rc[jn] + w * (Rc[jp] - Rc[jn])),
                "value_uncorrected": float(R[jn] + w * (R[jp] - R[jn])),
                "between_fields_oe": [float(H[jn]), float(H[jp])]}

    def _nearest(ix, branch):
        """main_post_mean: the reading nearest 0 Oe on the branch (|B| <= zero_tol), else the
        branch interpolated to 0 between its nearest negative and positive readings."""
        if ix.size == 0:
            return None
        j = ix[np.argmin(np.abs(H[ix]))]
        if abs(H[j]) <= zero_tol_oe:
            return _reading(j, branch)
        hb = H[ix]
        neg, pos = hb < 0, hb > 0
        if neg.any() and pos.any():
            jn = ix[np.flatnonzero(neg)[np.argmax(hb[neg])]]
            jp = ix[np.flatnonzero(pos)[np.argmin(hb[pos])]]
            return _interp(jn, jp, branch)
        return None

    def _arrival(ix, branch):
        """remanent_pair: the branch's FIRST reading (time order) at |B| <= zero_tol - its
        arrival at / crossing of B = 0 - else interpolation across its first sign change."""
        if ix.size == 0:
            return None
        hit = np.flatnonzero(np.abs(H[ix]) <= zero_tol_oe)
        if hit.size:
            return _reading(ix[hit[0]], branch)
        sg = np.sign(H[ix])
        ch = np.flatnonzero(sg[:-1] * sg[1:] < 0)
        if ch.size:
            a_, b_ = ix[ch[0]], ix[ch[0] + 1]
            jn, jp = (a_, b_) if H[a_] < 0 else (b_, a_)
            return _interp(jn, jp, branch)
        return None

    down_fail = []                                # why the bracket was declined

    def _bracket(ix, branch):
        """remanent_pair down(0), "interpolate": linear interpolation to B = 0 between the two
        consecutive readings (time order) that bracket 0, at most _BRACKET_STEPS local steps
        apart; a reading at exactly 0 T is used as is. None (reason in down_fail) otherwise -
        no extrapolation, no bridging of a gap."""
        if ix.size == 0:
            down_fail.append("rho0_down_no_bracket")
            return None
        z = np.flatnonzero(H[ix] == 0.0)
        if z.size:
            return _reading(ix[z[0]], branch)
        sg = np.sign(H[ix])
        ch = np.flatnonzero(sg[:-1] * sg[1:] < 0)
        if not ch.size:
            down_fail.append("rho0_down_no_bracket")
            return None
        a_, b_ = ix[ch[0]], ix[ch[0] + 1]
        if not (np.isfinite(step) and abs(H[b_] - H[a_]) <= _BRACKET_STEPS * step):
            down_fail.append("rho0_down_gap_at_zero")
            return None
        w = (0.0 - H[a_]) / (H[b_] - H[a_])
        return {"branch": branch, "how": "bracket",
                "time_s": (None if tt is None else float(tt[a_] + w * (tt[b_] - tt[a_]))),
                "field_oe": 0.0, "value": float(Rc[a_] + w * (Rc[b_] - Rc[a_])),
                "value_uncorrected": float(R[a_] + w * (R[b_] - R[a_])),
                "between_fields_oe": [float(H[a_]), float(H[b_])],
                "between_values": [float(Rc[a_]), float(Rc[b_])],
                "between_times_s": (None if tt is None else [float(tt[a_]), float(tt[b_])]),
                "nearer_abs_oe": float(min(abs(H[a_]), abs(H[b_])))}

    ret_fail = []                                 # why the swept return(0) was declined
    end_idx = []                                  # index of a separate 0 T end reading

    def _return0(ix):
        """remanent_pair return(0) -> (main, end). main = the return SWEEP's reading at B = 0:
        its arrival when that reading follows the return's own field step (within
        _SWEEP_STEP_REL), else - the arrival came after the magnet stopped (a shorter or longer
        last step): a separate end reading - the last swept reading before it, HELD (not
        extrapolated), accepted at most _BRACKET_STEPS local steps from 0 (the down(0) rule).
        end = that separate end reading, or None."""
        if ix.size == 0:
            return None, None
        hit = np.flatnonzero(np.abs(H[ix]) <= zero_tol_oe)
        if not hit.size:
            return _arrival(ix, "return"), None
        p = int(hit[0])
        if p >= 3:
            st = np.abs(np.diff(H[ix[max(0, p - 4):p]]))
            st = st[st > 0]
            sr = float(np.median(st)) if st.size else float("nan")
            last = abs(H[ix[p]] - H[ix[p - 1]])
            if np.isfinite(sr) and abs(last - sr) > _SWEEP_STEP_REL * sr:
                end = dict(_reading(ix[p], "return"), role="end_reading")
                end_idx.append(int(ix[p]))
                q = ix[p - 1]
                if not (np.isfinite(step) and abs(H[q]) <= _BRACKET_STEPS * step):
                    ret_fail.append("rho0_return_swept_beyond_bracket")
                    return None, end
                return dict(_reading(q, "return"), how="held"), end
        return _reading(ix[p], "return"), None

    ret_main, ret_end = _return0(post[1:])
    # a separate end reading (taken after the magnet stopped) is not a swept reading: like a
    # dwell reading it is not the time-reversal mirror of a mid-sweep down reading, so it is
    # left out of the pairing (it enters only rho0_end0)
    cidx = np.array([j for j in cidx if j not in end_idx], dtype=int)

    # ---- pairing ----
    cB, cR = H[cidx], Rc[cidx]
    o = np.argsort(cB, kind="stable")
    cB, cR = cB[o], cR[o]
    uB, inv = np.unique(cB, return_inverse=True)
    cR = np.bincount(inv, weights=cR) / np.bincount(inv)
    cB = uB
    mB, mR = H[main], Rc[main]
    # setpoint jitter: +-B_max readings land a fraction of an Oe off the setpoint; a mirror that
    # misses the comp range by < 0.1 % of max|B| is the same field, not an extrapolation
    mtol = _MIRROR_TOL_FRAC * hmax
    inside = (-mB >= cB.min() - mtol) & (-mB <= cB.max() + mtol)
    if inside.sum() < 3:
        return _declined("fewer than 3 main-branch readings have a mirror reading at -B"
                         + clip_note, flags + ["no_mirror_overlap"],
                         drift_fit_outliers_excluded=int(n_clip))
    Bp = mB[inside]
    Rm = mR[inside]
    Rmirror = np.interp(-Bp, cB, cR)
    E = 0.5 * (Rm + Rmirror)
    O = 0.5 * (Rm - Rmirror)
    srt = np.argsort(Bp, kind="stable")
    Bp, E, O, Rmirror_b = Bp[srt], E[srt], O[srt], -Bp[srt]
    hp = H[[j for j in post if j not in end_idx]]
    rlo, rhi = float(hp.min()) - mtol, float(hp.max()) + mtol
    pair_src = np.where((-Bp >= rlo) & (-Bp <= rhi), "return", "virgin")
    # A mirror value interpolated across a HOLE in the opposite branch (bracketing readings
    # more than _BRACKET_STEPS of that branch's local steps apart) is not a measured pair:
    # the down(0) bracket rule, applied to every mirror -> "return_gap", never used.
    gap = _mirror_gaps(Bp, cB, mtol)
    if np.any(gap & (pair_src == "return")):
        pair_src = np.where(gap & (pair_src == "return"), "return_gap", pair_src)
        flags.append("return_gap_pairs_declined")
    # a genuine pair whose mirror is interpolated across the return's switching: kept (it is
    # measured pairing on a coarse return, not a hole) and named per field
    sw = _across_switch(Bp, cB, cR, mtol) & (pair_src == "return")
    if np.any(sw):
        flags.append("both_pairs_interp_across_switch")

    main_branch = "down" if s0 > 0 else "up"
    down0 = (_bracket(main, main_branch) if rho0_down == "interpolate"
             else _nearest(main, main_branch))
    pair = {"remanent_pair": (down0, ret_main),
            "main_post_mean": (_nearest(main, main_branch), _nearest(post[1:], "return"))}

    def _mean(rd):
        a_, b_ = rd
        if a_ is None or b_ is None:
            return None
        v = 0.5 * (a_["value"] + b_["value"])
        return float(v) if np.isfinite(v) and v > 0 else None

    rho0_alt = {k: _mean(v) for k, v in pair.items()}
    used = [r for r in pair[rho0_baseline] if r is not None]
    rho0, src, b0 = rho0_alt[rho0_baseline], "", None
    missing = [nm for nm, r in zip((main_branch, "return"), pair[rho0_baseline]) if r is None]
    # owner-decided fallback: remanent pair missing -> the zero-field reading(s) taken before
    # the loop, at the loop's held temperature (module docstring)
    pre_fail, preloop = [], []
    if rho0 is None and missing and rho0_baseline == "remanent_pair" and TT is not None:
        lead = []
        for j in range(a):                        # readings before the full branch starts ...
            if abs(H[j]) > zero_tol_oe:           # ... until the field first leaves zero
                break
            lead.append(j)
        if lead:
            t_held = float(np.nanmedian(TT[main]))
            good = [j for j in lead if np.isfinite(TT[j]) and abs(TT[j] - t_held) <= temp_tol_k]
            if good:
                v = float(np.mean(Rc[good]))
                if np.isfinite(v) and v > 0:
                    preloop = [dict(_reading(j, "pre_loop"), temperature_k=float(TT[j]))
                               for j in good]
                    rho0, used = v, preloop
            else:
                pre_fail.append("rho0_preloop_off_temperature")
    if preloop:
        flags.append("rho0_remanent_pair_missing")
        if main_branch in missing:
            flags.extend(down_fail)
        if "return" in missing:
            flags.extend(ret_fail)
        flags.append("rho0_preloop_fallback")
    # backstop: raw readings are > 0 (physical mask), so a drift-corrected value <= 0 means the
    # drift correction failed. A non-positive reading behind rho(0), 0 T end reading or even part
    # declines rho(0) and the MR (the separation and its odd diagnostic stand); no other value
    # takes their place, and an alternative baseline built on such a reading is null too.
    end_rd = ret_end if rho0_baseline == "remanent_pair" and not preloop else None
    nonpos = [what for what, bad in (
        ("a drift-corrected reading behind rho(0)", any(r["value"] <= 0 for r in used)),
        ("the 0 T end reading", end_rd is not None and end_rd["value"] <= 0),
        ("the even part E(B)", bool(E.size) and float(np.min(E)) <= 0)) if bad]
    if nonpos:
        flags.append(MR_NONPOSITIVE)
        rho0 = None
        for nm, rd in pair.items():
            if any(r is not None and r["value"] <= 0 for r in rd):
                rho0_alt[nm] = None
    if rho0 is not None:
        # "bracket" is the chosen down(0) method within the tolerance, not a fallback
        src = ("measured" if all(r["how"] in ("measured", "held") or (
                   r["how"] == "bracket" and r["nearer_abs_oe"] <= zero_tol_oe) for r in used)
               else "interpolated")
        if src == "interpolated":
            flags.append("rho0_interpolated")
        else:
            b0 = max(r.get("nearer_abs_oe", abs(r["field_oe"])) for r in used)
    else:
        if missing and rho0_baseline == "remanent_pair":
            flags.append("rho0_remanent_pair_missing")
            if main_branch in missing:
                flags.extend(down_fail)
            if "return" in missing:
                flags.extend(ret_fail)
            flags.extend(pre_fail)
        flags.append("rho0_unavailable")
    down_method = rho0_down if rho0_baseline == "remanent_pair" else "nearest"
    # the band: second value from the 0 T end reading (remanent pair only); none -> coincide
    # (a pre-loop fallback has no band: one value)
    rho0_end0 = (None if nonpos else
                 _mean((down0, end_rd)) if end_rd is not None else rho0)
    band = {}
    if rho0 is not None and rho0_end0 is not None:
        rel = float(rho0_end0 / rho0 - 1.0)
        band = dict(rho0_band_min=min(rho0, rho0_end0), rho0_band_max=max(rho0, rho0_end0),
                    rho0_end_reading_rel_diff=rel)
        if abs(rel) > END0_REL_TOL:
            flags.append("rho0_end_reading_differs")
    # drift extrapolation (module docstring): readings outside the drift-fit window by more
    # than their branch's own sweep time from b_sat to 0
    rho0_unc = None
    if rho0 is not None and dwin is not None:
        br_ix = {main_branch: main, "return": post[1:], "pre_loop": pre}

        def _sweep_s(ix):
            if ix.size < 2:
                return 0.0
            dh, dt_ = np.abs(np.diff(H[ix])), np.diff(tt[ix])
            ok_ = (dt_ > 0) & (dh > 0)
            return float(b_sat_oe / np.median(dh[ok_] / dt_[ok_])) if ok_.any() else 0.0

        def _beyond(r):
            ts_ = r.get("time_s")
            if ts_ is None:
                return False
            d = max(dwin[0] - ts_, ts_ - dwin[1], 0.0)
            return d > _sweep_s(br_ix.get(r["branch"], np.arange(0)))

        ext = [_beyond(r) for r in used]
        if any(ext):
            v = float(np.mean([r["value_uncorrected"] if e else r["value"]
                               for r, e in zip(used, ext)]))
            if np.isfinite(v) and v > 0:
                rho0_unc = v
                flags.append("rho0_drift_extrapolated")
                lo_, hi_ = band.get("rho0_band_min", rho0), band.get("rho0_band_max", rho0)
                band.update(rho0_band_min=min(lo_, v), rho0_band_max=max(hi_, v))
    rho0_info = dict(rho0_baseline=rho0_baseline, rho0_down_method=down_method,
                     rho0_uncorrected=rho0_unc,
                     rho0_drift_rel_shift=(None if rho0_unc is None
                                           else float(rho0_unc / rho0 - 1.0)),
                     rho0_readings=used,
                     rho0_remanent_pair=rho0_alt["remanent_pair"],
                     rho0_main_post_mean=rho0_alt["main_post_mean"],
                     rho0_end0=rho0_end0, rho0_end_reading=end_rd, **band)

    # ---- odd part as a diagnostic; resolved only above noise and the interpolation bound ----
    sigma = _noise(Rc[main])
    odd_abs = float(np.max(np.abs(O)))
    scale = rho0 if rho0 is not None else float(np.median(np.abs(E)))
    bound = _interp_bound(cB, cR, Rmirror_b)
    thr = bound / 2 + 1e-12 * scale
    if sigma is not None:
        thr = thr + _ODD_SIGMA * sigma / np.sqrt(2.0)
    odd_sig = int(np.sum(np.abs(O) > thr)) >= _ODD_MIN_POINTS
    common = dict(odd_max_abs=odd_abs,
                  odd_fraction=(odd_abs / scale if scale > 0 else None),
                  noise_fraction=(None if sigma is None or scale <= 0 else float(sigma / scale)),
                  odd_significant=bool(odd_sig),
                  drift_per_hour=(None if k is None else k * 3600.0),
                  drift_sigma_per_hour=(None if sk is None else sk * 3600.0),
                  b_sat_oe=float(b_sat_oe),
                  zero_field_tol_oe=float(zero_tol_oe), zero_field_tol_source=tol_src,
                  field=Bp.tolist(), rho_even=E.tolist(), rho_odd=O.tolist(),
                  pair_source=pair_src.tolist(),
                  interp_across_switch_oe=Bp[sw].tolist(),
                  main_branch=main_branch, drift_fit_outliers_excluded=int(n_clip),
                  **rho0_info)
    if rho0 is None:
        # the separation itself stands (odd diagnostic, contamination verdict); the MR does not
        backstop = (f"{' and '.join(nonpos)} is not positive, and a resistance cannot be zero or "
                    "negative, so rho(0) and the MR are declined"
                    + ("; " if missing else "")) if nonpos else ""
        return FieldSymmetrization(
            applicable=True, flags=sorted(set(flags)),
            reason=("branch-paired even part; MR not reported: " + backstop
                    + (f"no zero-field reading on the {' or '.join(missing)} branch "
                       f"(rho(0) baseline {rho0_baseline}: the {main_branch} branch and the "
                       "return branch must each reach or cross B = 0"
                       + ("; down(0) by interpolation needs two consecutive readings "
                          f"bracketing 0 at most {_BRACKET_STEPS:g} field steps "
                          f"({_BRACKET_STEPS * step:g} Oe) apart"
                          if main_branch in missing and down_fail else "")
                       + ")" if missing else
                       "" if nonpos else "the zero-field value is not positive")
                    + ("; the zero-field reading(s) before the loop are not at the loop's "
                       f"held temperature (more than {temp_tol_k:g} K off), so the pre-loop "
                       "fallback is declined" if pre_fail else "")
                    + ("" if nonpos and not missing else
                       "; interpolating the even part across the low-field reversal would "
                       "cut through the cusp, and the virgin branch is not a remanent state")
                    + clip_note),
            **common)

    mr = (E / rho0 - 1.0) * 100.0
    mr_end0 = (E / rho0_end0 - 1.0) * 100.0
    # MR at the largest field reached on BOTH signs (no extrapolation); average of +b and -b
    bpos, bneg = float(Bp.max()), float(-Bp.min())
    if bpos > 0 and bneg > 0:
        brep = min(bpos, bneg)
        e_rep = 0.5 * (np.interp(brep, Bp, E) + np.interp(-brep, Bp, E))
    else:
        brep = max(bpos, bneg)
        e_rep = float(E[np.argmax(np.abs(Bp))])
        flags.append("one_sided_even_part")
    mr_max = (e_rep / rho0 - 1.0) * 100.0
    mr_max_end0 = (e_rep / rho0_end0 - 1.0) * 100.0
    if preloop:
        reason = ("branch-paired even part; rho(0) FALLBACK: no remanent pair (no zero-field "
                  f"reading on the {' or '.join(missing)} branch), so rho(0) = the mean of the "
                  f"{len(preloop)} zero-field reading(s) taken before the loop (pre-loop, |B| <= "
                  f"{b0:g} Oe, within {temp_tol_k:g} K of the loop's held temperature)")
    else:
        reason = f"branch-paired even part; rho(0) ({rho0_baseline.replace('_', ' ')}) " + (
        "measured at B = 0 on both branches" if src == "measured" else
        "interpolated to B = 0 separately on each branch (no reading at |B| <= "
        f"{zero_tol_oe:g} Oe on both)") + (
        f"; return(0) held at its last swept reading ({used[-1]['field_oe']:.0f} Oe), the 0 T end "
        "reading gives rho0_end0" if end_rd is not None else "")
    return FieldSymmetrization(
        applicable=True, reason=reason + clip_note, flags=sorted(set(flags)),
        rho_zero_field=float(rho0), rho_zero_field_source=src, rho_zero_field_max_abs_oe=b0,
        mr_percent_at_max_field=float(mr_max), max_abs_field_oe=float(brep),
        mr_percent=mr.tolist(), mr_percent_at_max_field_end0=float(mr_max_end0),
        mr_percent_end0=mr_end0.tolist(),
        mr_percent_at_max_field_uncorrected=(None if rho0_unc is None
                                             else float((e_rep / rho0_unc - 1.0) * 100.0)),
        **common)
