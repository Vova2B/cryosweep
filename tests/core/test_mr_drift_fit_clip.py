"""Integrity of the branch-paired MR of longitudinal channels against gross readings.

1. Drift-fit clip. The drift fit is an unweighted least-squares fit, so a few gross readings
   (spikes, a burst of high readings) could steer the fitted drift and with it every corrected
   reading. cryosweep's outlier rule (median +- k*1.4826*MAD, k = `quality.outlier_k`) is applied
   to the fit's RELATIVE residuals, iterated until the marked set is stable. Marked readings
   leave the drift fit only: E(B), O(B) and rho(0) keep them. Flag
   `drift_fit_outliers_excluded`, count in `symmetrization.drift_fit_outliers_excluded`.
2. Backstop. Raw readings are > 0 after the physical mask, so a drift-corrected value <= 0 means
   the correction failed: a non-positive reading behind rho(0), 0 T end reading or even part
   declines rho(0) and the MR (`mr_nonpositive_declined`); nothing takes their place.

Synthetic loops only, built in memory: virgin 0 -> +Bmax, down +Bmax -> -Bmax, return -Bmax -> 0.
"""
import numpy as np

import cryosweep_core.analyzers.field_symmetrization as FS
from cryosweep_core.analyzers.field_symmetrization import symmetrize_field_loop
from cryosweep_core.analyzers.resistivity import _symmetrize_group
from cryosweep_core.config import RunConfig

CLIP = "drift_fit_outliers_excluded"
BACKSTOP = "mr_nonpositive_declined"


def _grid(bmax, fine_lim=None, fine=0.01, coarse=0.25):
    """Fields (T) of one loop; a finer step below fine_lim when given."""
    if fine_lim is None:
        pos = np.arange(0, bmax + 1e-9, coarse)
    else:
        pos = np.unique(np.concatenate([np.arange(0, fine_lim, fine),
                                        np.arange(fine_lim, bmax + 1e-9, coarse)]))
    down = np.concatenate([pos[::-1], -pos[1:]])
    return np.concatenate([pos, down[1:], (-pos[::-1])[1:]])


def _sym(B, R, dt=20.0, **kw):
    return symmetrize_field_loop(B * 1e4, R, np.arange(B.size) * dt, **kw)


def _n_clip(s):
    return int(getattr(s, "drift_fit_outliers_excluded", 0) or 0)


def _assert_untouched(s, rho0, mr, btop_t, mr_rtol=0.01):
    assert CLIP not in s.flags and BACKSTOP not in s.flags
    assert _n_clip(s) == 0
    assert abs(s.rho_zero_field / rho0 - 1) < 0.01
    assert abs(s.mr_percent_at_max_field / mr - 1) < mr_rtol
    assert abs(s.max_abs_field_oe - btop_t * 1e4) < 1.0


def _assert_matches(s, ref):
    """Same top field; rho(0) and the MR close to the clean loop's, within the tolerances below."""
    assert s.rho_zero_field is not None and s.mr_percent_at_max_field is not None
    assert abs(s.max_abs_field_oe - ref.max_abs_field_oe) < 1e-3 * ref.max_abs_field_oe
    assert abs(s.rho_zero_field / ref.rho_zero_field - 1) < 0.02
    assert (abs(s.mr_percent_at_max_field - ref.mr_percent_at_max_field)
            < max(0.1 * abs(ref.mr_percent_at_max_field), 0.05))


# ---- legitimate loops: unchanged, no new flag ----------------------------------------------

def test_large_mr_fine_low_field_grid_is_untouched():
    """Noise proportional to rho: residuals in absolute units grow with the MR, so an absolute
    residual rule marks the high-field readings of this clean loop. Relative ones do not."""
    rng = np.random.default_rng(11)
    B = _grid(9.0, 1.0)
    for x, mr in ((99, 9900.0), (9, 900.0)):
        R = 1e-4 * (1 + x * (B / 9) ** 2) * (1 + 1e-4 * rng.standard_normal(B.size))
        _assert_untouched(_sym(B, R), 1e-4, mr, 9.0)


def test_large_mr_uniform_grid_is_untouched():
    rng = np.random.default_rng(12)
    B = _grid(9.0)
    R = 1e-4 * (1 + 99 * (B / 9) ** 2) * (1 + 1e-4 * rng.standard_normal(B.size))
    _assert_untouched(_sym(B, R), 1e-4, 9900.0, 9.0)


def test_soft_ferromagnet_amr_peaks_untouched():
    rng = np.random.default_rng(13)
    B = _grid(3.0, 0.5, 0.01, 0.1)
    dB = np.gradient(B)
    R = 1e-4 * (1 + 2e-4 * B ** 2
                + 0.003 * np.exp(-((B + np.sign(dB) * 0.1) ** 2) / (2 * 0.015 ** 2))
                + 2e-5 * rng.standard_normal(B.size))
    s = _sym(B, R)
    assert CLIP not in s.flags and BACKSTOP not in s.flags and _n_clip(s) == 0
    assert abs(s.max_abs_field_oe - 3e4) < 1.0
    assert 0.1 < s.mr_percent_at_max_field < 0.25


def test_metamagnetic_step_near_top_field_untouched():
    rng = np.random.default_rng(14)
    B = _grid(9.0, None, coarse=0.1)
    h = 0.12                                                # step height, relative to rho(0)
    R = 1e-4 * (1 + 0.005 * (B / 9) ** 2 + h * (1 + np.tanh((np.abs(B) - 8.2) / 0.05))) \
        * (1 + 1e-4 * rng.standard_normal(B.size))
    _assert_untouched(_sym(B, R), 1e-4, 100 * (0.005 + 2 * h), 9.0, mr_rtol=0.02)


def test_clean_loop_with_drift_is_untouched():
    rng = np.random.default_rng(15)
    B = _grid(9.0, None, coarse=0.1)
    t = np.arange(B.size) * 20.0
    R = 1e-4 * (1 + 0.10 * (B / 9) ** 2) * (1 + 1e-4 * rng.standard_normal(B.size)) \
        + 2e-7 / 3600 * (t - t.mean())
    s = _sym(B, R)
    _assert_untouched(s, 1e-4, 10.0, 9.0)
    assert abs(s.drift_per_hour / 2e-7 - 1) < 0.05


# ---- gross readings in the drift fit: right result, flagged ---------------------------------

def _loop_gross(seed=21, n_burst=15):
    """Fine field steps, a slow reading cadence, a positive MR of a few percent and a linear
    drift; dirty copy with a burst of consecutive high readings on the negative-field side of the
    down branch and isolated spikes of up to a few hundredfold away from zero and the top field."""
    rng = np.random.default_rng(seed)
    B = _grid(8.0, None, coarse=0.1)
    t = np.arange(B.size) * 30.0
    clean = 2e-4 * (1 + 0.06 * (B / 8) ** 2) * (1 + 2e-4 * rng.standard_normal(B.size)) \
        - 2.5e-6 / 3600 * (t - t.mean())
    dirty = clean.copy()
    nv = int(np.argmax(B))
    idn = np.arange(nv, 3 * nv + 1)
    b0 = idn[B[idn] <= -3.0][0]
    burst = np.arange(b0, b0 + n_burst)
    dirty[burst] *= np.exp(rng.uniform(np.log(1.3), np.log(50), burst.size))
    cand = np.setdiff1d(np.where((np.abs(B) > 1.2) & (np.abs(B) < 7.8))[0],
                        np.arange(burst[0] - 2, burst[-1] + 3))
    sp = []
    for i in rng.permutation(cand):
        if all(abs(i - j) > 2 for j in sp):
            sp.append(i)
        if len(sp) == 20:
            break
    sp = np.array(sp)
    dirty[sp] *= np.exp(rng.uniform(np.log(2), np.log(400), sp.size))
    return B, clean, dirty, burst, sp


def test_loop_with_spikes_and_burst_are_clipped_from_the_drift_fit():
    B, clean, dirty, burst, sp = _loop_gross()
    ref = _sym(B, clean, 30.0)
    s = _sym(B, dirty, 30.0)
    assert BACKSTOP not in s.flags
    _assert_matches(s, ref)
    assert CLIP in s.flags
    assert _n_clip(s) >= burst.size + int(np.sum(np.abs(B[sp]) >= 1.0)) - 2
    assert abs(s.drift_per_hour / ref.drift_per_hour - 1) < 0.25


def test_clipped_readings_stay_in_the_even_part():
    """The clip acts on the drift fit only: E(B) keeps every reading, spikes included."""
    B, clean, dirty, _burst, _sp = _loop_gross()
    s = _sym(B, dirty, 30.0)
    ref = _sym(B, clean, 30.0)
    assert s.field == ref.field and s.pair_source == ref.pair_source
    E, Eref = np.asarray(s.rho_even), np.asarray(ref.rho_even)
    assert np.max(E / Eref) > 10.0            # the spikes are still in E(B) ...
    assert np.sum(E / Eref > 1.1) >= 10       # ... and so is the burst
    assert len(s.mr_percent) == len(ref.mr_percent)


def test_insidious_burst_without_nonpositive_reading_is_corrected():
    """A moderate excess on a run of consecutive virgin readings at mid field: no reading goes
    <= 0 and none leaves the raw 8-MAD band, yet the unclipped drift fit biases the MR by about
    a fifth."""
    rng = np.random.default_rng(31)
    B = _grid(9.0, None, coarse=0.1)
    clean = 1e-4 * (1 + 0.10 * (B / 9) ** 2) * (1 + 1e-4 * rng.standard_normal(B.size))
    ib = np.where((B >= 4.0) & (B < 5.5))[0]
    ib = ib[ib < int(np.argmax(B))]
    assert ib.size == 15
    dirty = clean.copy()
    dirty[ib] *= 1.2
    ref, s = _sym(B, clean), _sym(B, dirty)
    assert BACKSTOP not in s.flags and CLIP in s.flags and _n_clip(s) == ib.size
    assert abs(s.mr_percent_at_max_field / ref.mr_percent_at_max_field - 1) < 0.02
    assert abs(s.rho_zero_field / ref.rho_zero_field - 1) < 1e-3


def test_k_comes_from_quality_outlier_k():
    """The clip uses the configured k, threaded from quality.outlier_k; a huge k clips nothing,
    a smaller k marks no fewer readings than the default."""
    B, _clean, dirty, _b, _s = _loop_gross()
    H, t, keep = B * 1e4, np.arange(B.size) * 30.0, np.arange(B.size)
    n = {}
    for k in (1e9, 8.0, 4.0):
        s = _symmetrize_group(H, dirty, keep, RunConfig.load(quality={"outlier_k": k}), t)
        n[k] = _n_clip(s)
        assert (CLIP in s.flags) == (n[k] > 0)
    assert n[1e9] == 0 and n[8.0] > 0 and n[4.0] >= n[8.0]
    assert _n_clip(_sym(B, dirty, 30.0, outlier_k=1e9)) == 0


def test_too_few_readings_are_never_clipped():
    """The outlier rule's minimum-n gate: below 8 readings the MAD is too unstable."""
    X = np.column_stack([np.ones(7), np.arange(7.0) - 3.0])
    y = 1.0 + 0.01 * (np.arange(7.0) - 3.0) + 1e-4 * np.array([1, -1, 2, 0, -2, 1, 0])
    y[3] *= 50
    assert FS._clip_keep(X, y, 2, 8.0).all()
    X8 = np.column_stack([np.ones(9), np.arange(9.0) - 4.0])
    y8 = 1.0 + 0.01 * (np.arange(9.0) - 4.0) + 1e-4 * np.array([1, -1, 2, 0, -2, 1, 0, 1, -1])
    y8[4] *= 50
    assert not FS._clip_keep(X8, y8, 2, 8.0)[4]


# ---- backstop: a non-positive drift-corrected value declines, nothing takes its place -------

def _plain_loop(seed=41):
    rng = np.random.default_rng(seed)
    B = _grid(9.0, None, coarse=0.1)
    R = 1e-4 * (1 + 0.10 * (B / 9) ** 2) * (1 + 1e-4 * rng.standard_normal(B.size))
    return B, R


def _assert_declined(s):
    assert BACKSTOP in s.flags and "rho0_unavailable" in s.flags
    for f in ("rho_zero_field", "mr_percent_at_max_field", "rho0_end0", "rho0_uncorrected",
              "mr_percent_at_max_field_end0", "mr_percent_at_max_field_uncorrected",
              "rho0_band_min", "rho0_band_max"):
        assert getattr(s, f) is None, f
    assert s.mr_percent == [] and s.mr_percent_end0 == []
    assert s.field and s.rho_odd                 # the separation and its odd diagnostic stand


def test_nonpositive_reading_behind_rho0_declines():
    B, R = _plain_loop()
    nv = int(np.argmax(B))
    i0 = nv + int(np.argmin(np.abs(B[nv:3 * nv + 1])))     # the down branch's 0 T reading
    assert B[i0] == 0.0
    R[i0] = -0.2e-4                                         # mean with return(0) stays > 0
    s = _sym(B, R)
    _assert_declined(s)
    assert any(r["value"] <= 0 for r in s.rho0_readings)   # the evidence is kept
    assert s.rho0_remanent_pair is None and s.rho0_main_post_mean is None


def test_nonpositive_end_reading_declines():
    """Return sweep ends at -0.07 T on its own step, then one 0 T reading after the stop."""
    rng = np.random.default_rng(42)
    pos = np.round(np.arange(0, 901, 10) / 100, 2)
    ret = np.concatenate([[-9.0], np.round(np.arange(-897, -6, 10) / 100, 2), [0.0]])
    B = np.concatenate([pos, pos[::-1][1:], -pos[1:], ret[1:]])
    R = 1e-4 * (1 + 0.10 * (B / 9) ** 2) * (1 + 1e-4 * rng.standard_normal(B.size))
    assert _sym(B, R).rho0_end_reading is not None
    R[-1] = -0.3e-4                                         # mean with down(0) stays > 0
    s = _sym(B, R)
    assert s.rho0_end_reading is not None and s.rho0_end_reading["value"] <= 0
    _assert_declined(s)


def test_nonpositive_even_part_below_top_field_declines():
    """E(B_c) <= 0 at a field below the top field (a common field may land there) while
    E(top) > 0: the MR curve would imply a negative resistivity there."""
    B, R = _plain_loop(43)
    nv = int(np.argmax(B))
    j = nv + int(np.argmin(np.abs(B[nv:3 * nv + 1] - 0.5)))
    assert abs(B[j] - 0.5) < 1e-9
    R[j] = -3e-4
    s = _sym(B, R)
    assert min(s.rho_even) <= 0
    _assert_declined(s)


# ---- the clip's reach: the drift-fit window, a sparse loop, a decline, the MR(T) note ---------

def test_clipped_readings_at_the_window_end_narrow_the_drift_window():
    """Marked readings leave the drift-fit window as well as the fit. A burst on the last
    saturated readings of the return branch ends the window earlier, so return(0) lies beyond it
    by more than the return branch's sweep time from b_sat to zero: extrapolated. The return
    branch's last low-field steps are read faster, so the clean loop's return(0) is well inside."""
    B, clean = _plain_loop(51)
    dt = np.full(B.size - 1, 20.0)
    dt[-10:] = 10.0
    t = np.concatenate([[0.0], np.cumsum(dt)])
    nv = int(np.argmax(B))
    ir = np.arange(3 * nv, B.size)                            # the return branch
    br = np.round(B[ir], 3)
    burst = ir[(br >= -1.5) & (br <= -1.0)]
    dirty = clean.copy()
    dirty[burst] *= 1.2
    ref = symmetrize_field_loop(B * 1e4, clean, t)
    s = symmetrize_field_loop(B * 1e4, dirty, t)
    assert "rho0_drift_extrapolated" not in ref.flags and CLIP not in ref.flags
    assert CLIP in s.flags and _n_clip(s) == burst.size and BACKSTOP not in s.flags
    assert "rho0_drift_extrapolated" in s.flags
    assert abs(s.rho_zero_field / ref.rho_zero_field - 1) < 1e-3
    assert s.rho0_uncorrected is not None


def test_sparse_loop_clip_that_leaves_too_few_readings_is_attributed():
    """A sparse loop (coarse field steps, few saturated readings) with two gross readings: the
    clip leaves the quadratic drift fit under-determined. The next lower degree is fitted, as
    before, and the reason now names the clip and its count."""
    B = _grid(4.0, None, coarse=0.5)
    R = 1e-4 * (1 + 0.10 * (B / 4.0) ** 2) * (1 + 1e-4 * np.random.default_rng(10)
                                              .standard_normal(B.size))
    nv = int(np.argmax(B))
    iv = int(np.argmin(np.abs(B[:nv] - 3.5)))                # virgin reading near the top
    idn = nv + int(np.argmin(np.abs(B[nv:2 * nv] - 3.0)))    # down reading near the top
    R[iv] *= 5.7423
    R[idn] *= 3.5906
    s = _sym(B, R, b_sat_oe=2.6e4)
    assert "drift_not_estimable" not in s.flags and s.drift_per_hour is not None
    assert "left the drift fit under-determined at degree 2 (" in s.reason
    assert "lower degree was fitted" in s.reason


def test_no_mirror_overlap_decline_carries_the_clip_count(monkeypatch):
    B, _clean, dirty, _b, _s = _loop_gross()
    n = _n_clip(_sym(B, dirty, 30.0))
    assert n > 0
    monkeypatch.setattr(FS, "_MIRROR_TOL_FRAC", -10.0)        # no main reading finds a mirror
    s = _sym(B, dirty, 30.0)
    assert not s.applicable and "no_mirror_overlap" in s.flags
    assert CLIP in s.flags and _n_clip(s) == n
    assert "drift fit" in s.reason


def test_mr_t_note_names_the_backstop():
    from cryosweep_core.plotting.catalog import _no_even_reason
    sym = {"applicable": True, "flags": [BACKSTOP, "rho0_unavailable"],
           "rho0_readings": [{"branch": "down"}, {"branch": "return"}]}
    assert "not positive" in _no_even_reason(sym)
