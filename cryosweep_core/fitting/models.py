from __future__ import annotations
import numpy as np
from scipy.optimize import curve_fit
from cryosweep_core.result import FitResult

# mu_eff (in mu_B) from the Curie constant: chi_mol = N_A mu_eff^2 mu_B^2 / (3 k_B T) in
# CGS-emu, so mu_eff = sqrt(3 k_B C / (N_A mu_B^2)) = _K["CGS"] * sqrt(C) with C in
# emu*K/(mol*Oe). In SI chi_mol = mu0 N_A mu_eff^2 mu_B^2 / (3 k_B T) (m^3/mol), so
# mu_eff = sqrt(3 k_B C / (mu0 N_A mu_B^2)) with C in m^3*K/mol.
# Constants: CODATA 2022 (NIST CUU, physics.nist.gov/cuu, checked 2026-11-15):
#   k_B = 1.380649e-23 J/K (exact), N_A = 6.02214076e23 1/mol (exact),
#   mu_B = 9.2740100657e-24 J/T (rel. unc. 3.1e-10).
# mu0 is taken as 4*pi*1e-7 N/A^2, the factor the analyzer's own CGS->SI conversion uses
# (chi_SI = 4*pi*1e-6 * chi_CGS, analyzers/mag.py), so one sample reports one mu_eff in
# both unit systems; the measured (post-2019) mu0 differs from it by < 1e-9 relative.
_K_B, _N_A, _MU_B = 1.380649e-23, 6.02214076e23, 9.2740100657e-24      # SI units
_MU0 = 4e-7 * np.pi
_K = {"CGS": float(np.sqrt(3 * (_K_B * 1e7) / (_N_A * (_MU_B * 1e3) ** 2))),  # erg/K, erg/G
      "SI": float(np.sqrt(3 * _K_B / (_MU0 * _N_A * _MU_B ** 2)))}       # 2.82787, 797.73
# C = chi*(T-theta). chi_molar (CGS) is emu/(mol*Oe), so C is emu*K/(mol*Oe) — the
# physically-correct string (reconciled with v1 main.py:4455; the old "emu*K/mol" dropped the
# per-Oe). SI chi is m^3/mol -> C is m^3*K/mol. Consumers of the old CGS string were updated.
_C_UNIT = {"CGS": "emu*K/(mol*Oe)", "SI": "m^3*K/mol"}
_CHI0_UNIT = {"CGS": "emu/(mol*Oe)", "SI": "m^3/mol"}

class CurieWeissModel:
    key = "curie_weiss"
    params = ["C", "theta", "mu_eff"]

    def fit(self, T, inv_chi, unit_system="CGS", modified=False) -> FitResult:
        T = np.asarray(T, float); inv_chi = np.asarray(inv_chi, float)
        m = np.isfinite(T) & np.isfinite(inv_chi)
        T, inv_chi = T[m], inv_chi[m]
        if T.size < 3:                       # Bug 6: need >=3 points for a meaningful fit + covariance
            raise ValueError(f"Curie-Weiss fit needs >=3 finite points, got {T.size}")
        k = _K[unit_system]
        if not modified:
            p, cov = np.polyfit(T, inv_chi, 1, cov=True)
            slope, intercept = float(p[0]), float(p[1])
            if slope == 0.0:                 # Bug 2: flat inv_chi -> C = 1/slope would crash
                raise ValueError("Curie-Weiss fit failed: zero slope (1/chi is constant; "
                                 "check for zero-field or non-physical susceptibility)")
            C = 1.0 / slope
            theta = -intercept / slope
            s_sl = float(np.sqrt(cov[0, 0])); s_int = float(np.sqrt(cov[1, 1])); c_si = float(cov[0, 1])
            sC = s_sl / slope ** 2
            sTheta = np.sqrt(s_int ** 2 / slope ** 2 + (intercept ** 2 / slope ** 4) * s_sl ** 2
                             - 2.0 * (intercept / slope ** 3) * c_si)
            # mu_eff = k sqrt(C) has no value for C <= 0 (flagged C_nonpositive by the caller):
            # null, never NaN in the JSON.
            mu_eff = float(k * np.sqrt(C)) if C > 0 else None
            sMu = abs(k / (2.0 * np.sqrt(C)) * sC) if C > 0 else None
            fit_line = (T - theta) / C
            r2 = _r2(inv_chi, fit_line)
            return FitResult(model="curie_weiss", params={"C": C, "theta": theta, "mu_eff": mu_eff},
                             sigma={"C": abs(sC), "theta": float(sTheta), "mu_eff": sMu},
                             covariance=cov.tolist(), r2=r2, n_points=int(T.size),
                             fit_range=[float(T.min()), float(T.max())],
                             units={"C": _C_UNIT[unit_system], "theta": "K", "mu_eff": "mu_B"}, quality_flags=[])
        # modified: chi = chi0 + C/(T - theta)
        # Fitted in normalised units (O9): y = chi/s with s = median|chi|, parameters
        # (C/s, theta, chi0/s). s scales with the unit system, so the problem curve_fit sees
        # is the same number-for-number in CGS and SI and only the exact factor s differs.
        # Fitting raw SI chi (~1e-8 m^3/mol) stopped the optimiser early: C came out ~58 %
        # high and theta ~35 K off while CGS was right. x_scale="jac" evens out C/s (~K)
        # against theta (~K) and chi0/s (~1). Back-conversion is exact: C = s*C', chi0 =
        # s*chi0', cov = D cov' D with D = diag(s, 1, s) (the model is linear in C and chi0).
        chi = 1.0 / inv_chi
        s = float(np.median(np.abs(chi)))
        if not (np.isfinite(s) and s > 0.0):
            raise ValueError("modified Curie-Weiss fit failed: susceptibility is zero or non-finite")
        y = chi / s
        lin = np.polyfit(T, 1.0 / y, 1)
        p0 = [abs(1.0 / lin[0]) if lin[0] else 1.0, min(-lin[1] / lin[0] if lin[0] else 0.0, T.min() - 1.0), 0.0]
        lower = [1e-12, -np.inf, -np.inf]; upper = [np.inf, T.min() - 1e-6, np.inf]   # C' in K
        popt_n, pcov_n = curve_fit(lambda t, C, th, c0: c0 + C / (t - th), T, y, p0=p0,
                                   bounds=(lower, upper), x_scale="jac", maxfev=10000)
        # C' pinned within three decades of its 1e-12 bound is the bound, not a Curie term
        # (cw-fit-window 3422513; stricter than the 1 % rail band alone).
        c_pinned = bool(popt_n[0] <= _MOD_C_PINNED_N)
        D = np.diag([s, 1.0, s])
        popt = np.array([popt_n[0] * s, popt_n[1], popt_n[2] * s])
        pcov = D @ pcov_n @ D
        C, theta, chi0 = map(float, popt)
        mu_eff = k * np.sqrt(C)
        with np.errstate(invalid="ignore"):
            sig = np.sqrt(np.diag(pcov))
        fit_line = 1.0 / (chi0 + C / (T - theta))
        params = {"C": C, "theta": theta, "chi0": chi0, "mu_eff": mu_eff}
        sigma = {"C": float(sig[0]), "theta": float(sig[1]), "chi0": float(sig[2]),
                 "mu_eff": float(k / (2 * np.sqrt(C)) * sig[0])}
        # Decline rule (2026-11-14 review D5), same terms as the power law / HC fits: a
        # parameter on its search bound is `<p>_at_bound`; one whose value or sigma is not
        # finite, or whose sigma >= |value|, is `<p>_unresolved`. The FitResult keeps the
        # numbers (frozen float dict); the analyzer nulls them at the JSON boundary.
        flags = []
        # theta's upper bound is T_min: a pole at the edge of the data is the bound holding
        # theta back, not a measured Weiss temperature. Rail band = the repo's
        # bound_rail_frac convention (config.py, 1 %), its scale floored at 1 K.
        if upper[1] - theta <= _MCW_RAIL_FRAC * max(1.0, abs(upper[1])):
            flags.append("theta_at_bound")
        if c_pinned or C <= lower[0] * s * (1.0 + _MCW_RAIL_FRAC):
            flags.append("C_at_bound")
        for name in ("C", "theta", "chi0", "mu_eff"):
            v, s = params[name], sigma[name]
            if not (np.isfinite(v) and np.isfinite(s)) or s == 0.0 or s >= abs(v):
                flags.append(f"{name}_unresolved")
        return FitResult(model="curie_weiss_modified", params=params, sigma=sigma,
                         covariance=pcov.tolist(), r2=_r2(inv_chi, fit_line), n_points=int(T.size),
                         fit_range=[float(T.min()), float(T.max())],
                         units={"C": _C_UNIT[unit_system], "theta": "K",
                                "chi0": _CHI0_UNIT[unit_system], "mu_eff": "mu_B"},
                         quality_flags=flags)


_MCW_PARAMS = ("C", "theta", "chi0", "mu_eff")
_MCW_RAIL_FRAC = 0.01   # within 1 % of a search bound counts as "on" it (bound_rail_frac)


def modified_cw_declined(quality_flags) -> list[str]:
    """Which modified-CW parameters the decline rule withholds, in publication order.
    Any `_at_bound` flag voids the whole fit: the other parameters were fitted conditional
    on a pinned constraint, not measured. Otherwise each `<p>_unresolved` withholds p, and
    mu_eff (= k*sqrt(C)) goes with C."""
    flags = set(quality_flags or [])
    if any(f.endswith("_at_bound") for f in flags):
        return list(_MCW_PARAMS)
    out = {f[:-len("_unresolved")] for f in flags if f.endswith("_unresolved")}
    if "C" in out:
        out.add("mu_eff")
    return [p for p in _MCW_PARAMS if p in out]


#: The modified fit's C lower bound is 1e-12 on chi / median|chi|. A real Curie term there
#: is O(10..1000) (chi ~ 1 over T - theta of tens to hundreds of K); one within three
#: decades of the bound is pinned to it, not measured (seen on a narrow low-T window of a
#: real file, against >= 0.5 on every unwindowed example).
_MOD_C_PINNED_N = 1e-9

def _r2(y, fit):
    ss_res = float(np.sum((y - fit) ** 2)); ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot else 0.0


_CW_RUNGS = (25.0, 50.0, 100.0, 150.0, 200.0)   # closed O3: uniform, for reproducibility
_CW_MIN_RUNG_PTS = 10
_CW_SPREAD_FLOOR_K = 2.0    # closed O2: NOT physics-derived; convergence-noise guard, tunable
_CW_RUNG_MARGIN_K = 20.0    # a rung needs a window, not a sliver (code constant, not physics)


def fit_cw_ladder(T, inv_chi, unit_system="CGS", rungs=_CW_RUNGS, windowed=False,
                  tmax_rungs=None):
    """(primary full-window FitResult with ladder flags attached, ladder, theta_spread_k,
    mu_eff_spread). Mirrors fit_kappa_ph_ladder (thermal.py:105).

    Measured motivation (spec §1.1): on the MPMS real file the full-window theta is
    -50.27 +- 0.99 while every T>=25 K rung sits at -42.2 .. -37.5 (spread 12.72 K, 13x the
    statistical sigma) and r2 >= 0.9965 everywhere — r2 cannot warn. The spread INCLUDES the
    full fit: its displacement from the rungs is the signal.
    `windowed=True` (the points ARE a user fit window): a rung at or below their lower edge
    would refit exactly the primary's points, so it is skipped, and one surviving rung
    already gives a spread (primary + rung = two fits). Without a user window the ladder is
    exactly the original one: no skip, a spread from >= 2 rungs.
    `tmax_rungs` (vsm.cw_ladder_tmax_k): walk the UPPER edge instead -- rung k fits the
    points with T <= cutoff_k, the lower edge staying at the data's (or window's) T_min. For a
    weak Curie tail on a temperature-independent background only low-T windows are
    meaningful, so the question is how theta moves between 3-30 K and 3-200 K, not between
    T >= 25 K and T >= 200 K. Same rules mirrored: a cutoff within _CW_RUNG_MARGIN_K of T_min
    is a sliver and a cutoff at or above T_max is the primary itself (both skipped), equal
    point sets are dropped, and one surviving rung already gives a spread (the primary is a
    different, wider window). Entries carry `tmax_k` (the cutoff) and `tmin_k` (the rung's
    lowest fitted T).
    Raises only what the primary CurieWeissModel().fit raises; rung failures are omitted."""
    T = np.asarray(T, float); inv_chi = np.asarray(inv_chi, float)
    primary = CurieWeissModel().fit(T, inv_chi, unit_system=unit_system)
    tmax = float(np.nanmax(T))
    tmin = float(np.nanmin(T))
    ladder: list[dict] = []
    # Rung masks are nested (cutoffs ascending), so equal size == identical point set. A rung
    # selecting the same points as the full fit or as the previous rung is not a new window:
    # counting it made data lying entirely above every cutoff (e.g. a 250-320 K file) report
    # five identical rungs and spread 0.0 — "window-stable" for a window that never moved.
    prev_n = int((np.isfinite(T) & np.isfinite(inv_chi)).sum())
    if tmax_rungs is not None:
        ladder = _cw_tmax_rungs(T, inv_chi, unit_system, tmax_rungs, tmin, tmax, prev_n)
        rungs = ()                           # the T_min loop below does not run
    for cutoff in sorted(rungs):
        if cutoff >= tmax - _CW_RUNG_MARGIN_K:
            continue
        if windowed and cutoff <= tmin:      # a copy of the primary, not a rung
            continue
        m = np.isfinite(T) & np.isfinite(inv_chi) & (T >= cutoff)
        n_rung = int(m.sum())
        if n_rung == prev_n:
            continue
        prev_n = n_rung
        if n_rung < _CW_MIN_RUNG_PTS:
            continue
        try:
            fr = CurieWeissModel().fit(T[m], inv_chi[m], unit_system=unit_system)
        except (ValueError, ZeroDivisionError, np.linalg.LinAlgError):
            continue
        ladder.append(_mark_c_nonpositive(fr, {"tmin_k": float(cutoff),
                       "theta_k": float(fr.params["theta"]),
                       "sigma_theta_k": float(fr.sigma["theta"]),
                       "mu_eff": fr.params["mu_eff"],          # None where C <= 0
                       "sigma_mu_eff": fr.sigma["mu_eff"],
                       "r2": float(fr.r2), "n_points": int(fr.n_points)}))
    # A rung (or primary) whose own line has C <= 0 is not a Curie-Weiss measurement: it
    # stays listed (flagged c_nonpositive) but takes no part in the spread -- the resistivity
    # precedent for bound-pinned rungs. Otherwise a turned-over 1/chi window put an
    # arbitrary theta into the "window sensitivity" number.
    good = [e for e in ladder if not e.get("c_nonpositive")]
    prim_ok = (primary.params.get("C") or 0.0) > 0
    if len(good) >= (1 if (windowed or tmax_rungs is not None) else 2) and (
            prim_ok or len(good) >= 2):
        thetas = [e["theta_k"] for e in good] + (
            [float(primary.params["theta"])] if prim_ok else [])
        mus = [m for m in [e["mu_eff"] for e in good] + [primary.params["mu_eff"]]
               if m is not None]
        theta_spread = float(max(thetas) - min(thetas))
        mu_spread = float(max(mus) - min(mus)) if len(mus) >= 2 else None
    else:
        theta_spread = mu_spread = None       # U2: None, never 0.0
    flags = list(primary.quality_flags)
    if theta_spread is None:
        flags.append("ladder_incomplete")     # fewer than two DISTINCT rungs -> no spread claim
    if (theta_spread is not None
            and theta_spread > max(3.0 * float(primary.sigma["theta"]), _CW_SPREAD_FLOOR_K)):
        flags.append("window_sensitive")
    if flags != list(primary.quality_flags):  # FitResult is frozen: copy, don't mutate
        primary = primary.model_copy(update={"quality_flags": flags})
    return primary, ladder, theta_spread, mu_spread


def _cw_tmax_rungs(T, inv_chi, unit_system, cutoffs, tmin, tmax, n_full):
    """The T_max ladder's rungs (see fit_cw_ladder): T <= cutoff, ascending, nested."""
    out: list[dict] = []
    prev_n = 0
    for cutoff in sorted(float(c) for c in cutoffs):
        if cutoff >= tmax or cutoff <= tmin + _CW_RUNG_MARGIN_K:
            continue
        m = np.isfinite(T) & np.isfinite(inv_chi) & (T <= cutoff)
        n_rung = int(m.sum())
        if n_rung in (prev_n, n_full):       # same points as a lower rung or the primary
            continue
        prev_n = n_rung
        if n_rung < _CW_MIN_RUNG_PTS:
            continue
        try:
            fr = CurieWeissModel().fit(T[m], inv_chi[m], unit_system=unit_system)
        except (ValueError, ZeroDivisionError, np.linalg.LinAlgError):
            continue
        out.append(_mark_c_nonpositive(fr, {"tmin_k": float(np.min(T[m])),
                    "theta_k": float(fr.params["theta"]),
                    "sigma_theta_k": float(fr.sigma["theta"]),
                    "mu_eff": fr.params["mu_eff"],
                    "sigma_mu_eff": fr.sigma["mu_eff"],
                    "r2": float(fr.r2), "n_points": int(fr.n_points),
                    "tmax_k": cutoff}))
    return out


def _mark_c_nonpositive(fr, entry):
    """Flag a ladder rung whose fit has C <= 0 (key present only then, so a normal ladder's
    JSON is unchanged)."""
    if not ((fr.params.get("C") or 0.0) > 0):
        entry["c_nonpositive"] = True
    return entry


#: Samples across a drawn Curie-Weiss curve (before the exact window edges are inserted).
_CW_CURVE_POINTS = 400


def _positive_run(g, y, inside):
    """The longest contiguous run of finite, positive 1/chi -- a window-only curve never
    draws negative 1/chi and never joins two sides of a pole."""
    ok = np.isfinite(y) & (y > 0)
    best, i, n = (0, 0), 0, ok.size
    while i < n:
        if not ok[i]:
            i += 1
            continue
        j = i
        while j < n and ok[j]:
            j += 1
        if j - i > best[1] - best[0]:
            best = (i, j)
        i = j
    a, b = best
    return g[a:b], y[a:b], inside[a:b]


def cw_curve(fit_params, model, fit_lo, fit_hi, top):
    """The drawn Curie-Weiss curve, 1/chi against T, built once in the core.

    `fit_lo`/`fit_hi` are the fit's `fit_range` (the fitted points), `top` the requested upper
    end (never below `fit_hi`). The curve starts where it reaches 1/chi = 0 -- at its own
    theta, which may be negative -- and runs to `top` as one line:

      * curie_weiss: 1/chi = (T - theta)/C. Extended only when C > 0 and theta < fit_lo;
        otherwise the line is <= 0 somewhere inside its own window, and drawing it out would
        draw negative 1/chi ("C_nonpositive", "theta_in_window"). Nor when theta < -fit_hi
        ("theta_out_of_range", as for the modified fit below).
      * curie_weiss_modified: 1/chi = (T - theta)/(chi0 (T - theta) + C), written so that
        T = theta gives exactly 0. With chi0 < 0 the denominator vanishes at
        T* = theta - C/chi0 > theta and 1/chi is negative beyond it, so the curve stops short
        of T*; a pole inside the window declines the extension ("pole_in_window"). A theta
        below -fit_hi means T >> |theta| is never reached, so the curve is not carried to its
        theta either ("theta_out_of_range").

    A declined extension leaves the window only, clipped to finite 1/chi > 0, with
    `zero_crossing: False` and the `reason`. Both window edges are exact grid points, so
    `in_fit_window` flips AT the bound. Non-finite values never reach the result."""
    fit_lo, fit_hi = float(fit_lo), float(fit_hi)
    top = max(float(top), fit_hi)
    C = float(fit_params["C"]); th = float(fit_params["theta"])
    if model == "curie_weiss":
        def f(t):
            return (t - th) / C
        reason = ("C_nonpositive" if not C > 0 else
                  "theta_in_window" if not th < fit_lo else
                  "theta_out_of_range" if th < -fit_hi else None)
    else:
        c0 = float(fit_params["chi0"])

        def f(t):
            d = t - th
            with np.errstate(divide="ignore", invalid="ignore"):
                return d / (c0 * d + C)
        tstar = th - C / c0 if c0 < 0 else np.inf
        reason = ("C_nonpositive" if not C > 0 else
                  "theta_in_window" if not th < fit_lo else
                  "theta_out_of_range" if th < -fit_hi else
                  "pole_in_window" if tstar <= fit_hi else None)
    if reason is None:
        g = np.unique(np.concatenate([np.linspace(th, top, _CW_CURVE_POINTS), [fit_lo, fit_hi]]))
        if model != "curie_weiss" and np.isfinite(tstar):
            g = g[g < tstar]                  # analytic cut: the pole is never sampled
        y = np.asarray(f(g), float)
        y[0] = 0.0 if g[0] == th else y[0]
        inside = (g >= fit_lo) & (g <= fit_hi)
        keep = np.isfinite(y) & ((y > 0) | (g == th))
        g, y, inside = g[keep], y[keep], inside[keep]
    else:
        g = np.unique(np.concatenate([np.linspace(fit_lo, fit_hi, _CW_CURVE_POINTS),
                                      [fit_lo, fit_hi]]))
        y = np.asarray(f(g), float)
        g, y, inside = _positive_run(g, y, np.ones_like(g, bool))
    return {"t_grid": g.tolist(), "inv_chi_fit": y.tolist(),
            "in_fit_window": [bool(v) for v in inside],
            "zero_crossing": reason is None, "reason": reason,
            "fit_range": [fit_lo, fit_hi]}
