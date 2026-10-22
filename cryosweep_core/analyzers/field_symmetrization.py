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

rho(0) is the MEASURED zero-field even value [R_main(0) + R_return(0)]/2: the two readings are
in opposite remanent states, so the odd part cancels. Interpolating E(B) across the coarse
low-field points would cut through the low-field cusp; it is used only when a branch has no
reading at |B| <= zero_tol (flag `rho0_interpolated`); zero_tol defaults to half the
main-branch field step near 0 T, capped at 500 Oe.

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

DEFAULT_B_SAT_OE = 10000.0      # repeated-point drift fit uses |B| >= 1 T
DEFAULT_ZERO_TOL_OE = None      # auto: half the main-branch field step near 0 T, capped ...
ZERO_TOL_CAP_OE = 500.0         # ... at 0.05 T (a "measured" zero-field reading)
_MIRROR_TOL_FRAC = 1e-3         # mirror field may miss the comp range by 0.1 % of max|B|
_RUN_FRAC = 0.05               # zig-zag threshold for counting sweep runs (fraction of span)
_BIPOLAR_FRAC = 0.5             # each polarity must reach >= 50 % of max|B|
_ODD_SIGMA = 3.0                # odd point resolved when |O| > 3 sigma_O + interpolation bound
_ODD_MIN_POINTS = 2             # ... at >= 2 readings (one 3-sigma excursion is not evidence)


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
    field: list[float] = []                     # Oe, main-branch fields with a mirror reading
    rho_even: list[float] = []
    rho_odd: list[float] = []
    mr_percent: list[float] = []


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


def _drift(groups, b_sat):
    """groups: list of (H, R, t) per branch (turning points counted once). A side (sign of B)
    informs the drift only when >= 2 branches visit it at |B| >= b_sat. Returns (k, sigma) in
    R-unit per second, or (None, None) when not estimable."""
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
        return None, None
    for deg in (2, 1, 0):
        rows, ys = [], []
        ncol = len(sides) * (deg + 1) + 1
        for j, (side, visits) in enumerate(sides):
            for H, R, tt in visits:
                for h, r, ti in zip(H, R, tt):
                    x = np.zeros(ncol)
                    b = h / 1e4
                    for p in range(deg + 1):
                        x[j * (deg + 1) + p] = b ** p
                    x[-1] = ti
                    rows.append(x); ys.append(r)
        X = np.array(rows); y = np.array(ys)
        X[:, -1] -= X[:, -1].mean()
        if X.shape[0] <= ncol + 1 or np.linalg.matrix_rank(X) < ncol:
            continue
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ coef
        dof = X.shape[0] - ncol
        try:
            cov = np.linalg.inv(X.T @ X) * float(res @ res) / dof
        except np.linalg.LinAlgError:
            continue
        k, sk = float(coef[-1]), float(np.sqrt(cov[-1, -1])) if cov[-1, -1] >= 0 else float("nan")
        if np.isfinite(k) and np.isfinite(sk):
            return k, sk
    return None, None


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


def symmetrize_field_loop(H, R, t=None, *, b_sat_oe: float = DEFAULT_B_SAT_OE,
                          zero_tol_oe: float | None = DEFAULT_ZERO_TOL_OE) -> FieldSymmetrization:
    """Odd/even separation of one field loop. H (Oe), R (any resistance/resistivity unit;
    results carry the same unit), t (s) - all in acquisition order. Non-finite rows dropped."""
    H = np.asarray(H, float); R = np.asarray(R, float)
    tt = None if t is None else np.asarray(t, float)
    ok = np.isfinite(H) & np.isfinite(R)
    if tt is not None:
        ok &= np.isfinite(tt)
    H, R = H[ok], R[ok]
    if tt is not None:
        tt = tt[ok]
        order = np.argsort(tt, kind="stable")
        H, R, tt = H[order], R[order], tt[order]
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
    if tt is None:
        flags.append("drift_not_estimable")
    else:
        groups = [(H[ix], R[ix], tt[ix]) for ix in
                  (pre[:-1] if pre.size else pre, main, post[1:]) if ix.size]
        k, sk = _drift(groups, b_sat_oe)
        if k is None:
            flags.append("drift_not_estimable")
    Rc = R.copy()
    if k is not None:
        Rc = R - k * (tt - tt.mean())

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
        return _declined("fewer than 3 main-branch readings have a mirror reading at -B",
                         flags + ["no_mirror_overlap"])
    Bp = mB[inside]
    Rm = mR[inside]
    Rmirror = np.interp(-Bp, cB, cR)
    E = 0.5 * (Rm + Rmirror)
    O = 0.5 * (Rm - Rmirror)
    srt = np.argsort(Bp, kind="stable")
    Bp, E, O, Rmirror_b = Bp[srt], E[srt], O[srt], -Bp[srt]

    # ---- rho(0): measured zero-field readings of opposite remanent state ----
    # Each branch keeps its own remanent state, so the two zero-field values are taken (or, as
    # a flagged fallback, interpolated) PER BRANCH and only then averaged. E(B) itself is never
    # interpolated across B = 0: between the coarse low-field mirror readings it cuts through
    # the reversal and the low-field cusp.
    # Tolerance: half the main-branch field step near 0 T (a reading within half a step IS the
    # sweep's zero-field point), capped at ZERO_TOL_CAP_OE; an explicit zero_tol_oe overrides.
    if zero_tol_oe is None:
        hm = H[main]
        j0 = int(np.argmin(np.abs(hm)))
        steps = np.abs(np.diff(hm[max(0, j0 - 2): j0 + 3]))
        steps = steps[steps > 0]
        step = float(np.median(steps)) if steps.size else float("nan")
        zero_tol_oe = min(0.5 * step, ZERO_TOL_CAP_OE) if np.isfinite(step) else ZERO_TOL_CAP_OE
        tol_src = "auto"
    else:
        zero_tol_oe, tol_src = float(zero_tol_oe), "config"

    def _zero(ix):
        """(value, how) at B = 0 on one branch: 'measured' (|B| <= zero_tol) | 'interpolated'
        (readings bracket 0) | (None, '')."""
        if ix.size == 0:
            return None, "", None
        j = ix[np.argmin(np.abs(H[ix]))]
        if abs(H[j]) <= zero_tol_oe:
            return float(Rc[j]), "measured", float(abs(H[j]))
        hb, rb = H[ix], Rc[ix]
        neg, pos = hb < 0, hb > 0
        if neg.any() and pos.any():
            jn = np.flatnonzero(neg)[np.argmax(hb[neg])]
            jp = np.flatnonzero(pos)[np.argmin(hb[pos])]
            w = -hb[jn] / (hb[jp] - hb[jn])
            return float(rb[jn] + w * (rb[jp] - rb[jn])), "interpolated", None
        return None, "", None
    z_main, h_main, b_main = _zero(main)
    z_post, h_post, b_post = _zero(post[1:])
    rho0, src, b0 = None, "", None
    if z_main is not None and z_post is not None:
        rho0 = 0.5 * (z_main + z_post)
        src = "measured" if h_main == h_post == "measured" else "interpolated"
        if src == "interpolated":
            flags.append("rho0_interpolated")
        else:
            b0 = max(b_main, b_post)
    if rho0 is None or not np.isfinite(rho0) or rho0 <= 0:
        rho0, src = None, ""
        flags.append("rho0_unavailable")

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
                  field=Bp.tolist(), rho_even=E.tolist(), rho_odd=O.tolist())
    if rho0 is None:
        # the separation itself stands (odd diagnostic, contamination verdict); the MR does not
        return FieldSymmetrization(
            applicable=True, flags=sorted(set(flags)),
            reason=("branch-paired even part; MR not reported: the main and the return branch "
                    "do not both reach or bracket B = 0, and interpolating the even part "
                    "across the low-field reversal would cut through the cusp"),
            **common)

    mr = (E / rho0 - 1.0) * 100.0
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
    reason = "branch-paired even part; rho(0) " + (
        "measured at B = 0 on both branches" if src == "measured" else
        "interpolated to B = 0 separately on each branch (no reading at |B| <= "
        f"{zero_tol_oe:g} Oe on both)")
    return FieldSymmetrization(
        applicable=True, reason=reason, flags=sorted(set(flags)),
        rho_zero_field=float(rho0), rho_zero_field_source=src, rho_zero_field_max_abs_oe=b0,
        mr_percent_at_max_field=float(mr_max), max_abs_field_oe=float(brep),
        mr_percent=mr.tolist(), **common)
