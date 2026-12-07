"""MR at a common field (figure request 3a, 0.8.0).

Loops that reach different fields (+-8 T at low T, +-5 T above) give MR(H_max) values that are
not comparable across temperature: MR(T) then steps where H_max changes. `resistivity.mr_field_T`
(CLI `--mr-field`) evaluates every loop's MR at one field B_c; None = the smallest |B|max among
the loops. A loop within 5 % of B_c is evaluated at its own reach (reported per loop); a loop
short of that is declined (null + `mr_field_short`), never extrapolated. The value comes from the
branch-paired even part when the loop was separated, else from the raw loop.
`mr_percent_at_max_field` is unchanged. Synthetic data only.
"""
import pathlib
import csv

import numpy as np
import pytest

from cryosweep_core.analyzers.resistivity import ResistivityAnalyzer
from cryosweep_core.config import RunConfig
from cryosweep_core.io.export import export_result
from cryosweep_core.io.loader import load_dat

R0 = 1.0                   # ohm; header geometry unset -> rho (Ohm*cm) = 100 x R
ALPHA, RS, R0H, HC, W = -1.0, 0.04, 0.001, 0.3, 0.1     # odd Hall pickup, hysteretic
DT_S = 60.0


def quad(T):
    """True even MR coefficient: mr_even = quad(T) * B^2 (B in tesla)."""
    return 0.004 / (1.0 + T / 50.0)


def _m(B, branch):
    return np.tanh((B + HC) / W) if branch == "down" else (
        np.tanh((B - HC) / W) if branch == "up" else np.tanh(B / W))


def _grid(a, b, step):
    n = int(round(abs(b - a) / step))
    return np.round(np.linspace(a, b, n + 1), 6)


_HEADER = """[Header]
TITLE,{title}
BYAPP, Resistivity, 2.0, 1.0
INFO, , Sample1 Name
INFO, 1, Sample1 Cross Section
INFO, 1, Sample1 Length
[Data]
Comment,Time Stamp (sec),Status (code),Temperature (K),Magnetic Field (Oe),Sample Position (degrees),Bridge 1 Resistivity (Ohm-m),Number of Readings,Bridge 1 Resistance (Ohms)
"""


def write_loops(path, loops, pickup=True, seed=5):
    """loops = [(T_K, B_max_T), ...] in time order; each: virgin 0 -> +B, down +B -> -B,
    return -B -> 0 (0.25 T steps)."""
    rng = np.random.default_rng(seed)
    lines, t = [_HEADER.format(title=path.stem)], 0.0
    for T, bmax in loops:
        for B, br in ((_grid(0.0, bmax, 0.25), "virgin"), (_grid(bmax, -bmax, 0.25), "down"),
                      (_grid(-bmax, 0.0, 0.25), "up")):
            odd = ALPHA * R0 * (R0H * B + RS * _m(B, br)) if pickup else 0.0 * B
            R = R0 * (1.0 + quad(T) * B ** 2) + odd + 1e-6 * rng.standard_normal(B.size)
            for b, r in zip(B, R):
                lines.append(f",{t:.1f},0,{T + 0.005 * rng.standard_normal():.4f},"
                             f"{b * 1e4:.4f},90.0,{r:.8e},25,{r:.8e}\n")
                t += DT_S
    path.write_text("".join(lines), encoding="utf-8")
    return path


def _analyze(path, **rcfg):
    cfg = RunConfig.load(resistivity={"exclude_hall_channel": False, **rcfg})
    return ResistivityAnalyzer().analyze(load_dat(str(path)), cfg)


def _curves(res):
    (b,) = res.data["bridges"]
    return {round(c["held_temp_k"]): c for c in b["rho_h_curves"]}


LOOPS = [(10.0, 8.0), (20.0, 8.0), (50.0, 5.0), (100.0, 5.0)]


@pytest.fixture
def mixed(tmp_path):
    return write_loops(tmp_path / "mr_mixed_synth.dat", LOOPS)


def test_default_common_field_is_the_smallest_bmax(mixed):
    res = _analyze(mixed)
    assert res.data["mr_common_field_T"] == pytest.approx(5.0, abs=1e-3)
    assert res.data["mr_common_field_source"] == "auto"
    for T, c in _curves(res).items():
        assert c["mr_common_field_T"] == pytest.approx(5.0, abs=1e-3)
        assert c["mr_common_field_basis"] == "even"
        assert c["mr_percent_at_common_field"] == pytest.approx(100 * quad(T) * 25.0,
                                                                abs=0.02), T
        assert "mr_field_short" not in c["mr_flags"]


def test_max_field_mr_is_unchanged(mixed):
    c = _curves(_analyze(mixed))
    assert c[10]["max_abs_field_oe"] == pytest.approx(8e4, rel=1e-3)
    assert c[50]["max_abs_field_oe"] == pytest.approx(5e4, rel=1e-3)
    # the one-branch MR at each loop's own H_max still carries its own field
    assert c[10]["mr_percent_at_max_field"] != pytest.approx(c[10]["mr_percent_at_common_field"],
                                                             abs=0.5)


def test_user_field_declines_loops_that_stop_short(mixed):
    res = _analyze(mixed, mr_field_T=6.0)
    assert res.data["mr_common_field_T"] == 6.0
    assert res.data["mr_common_field_source"] == "config"
    c = _curves(res)
    for T in (10, 20):
        assert c[T]["mr_percent_at_common_field"] == pytest.approx(100 * quad(T) * 36.0, abs=0.02)
        assert c[T]["mr_common_field_T"] == pytest.approx(6.0)
    for T in (50, 100):
        assert c[T]["mr_percent_at_common_field"] is None      # never extrapolated
        assert c[T]["mr_common_field_T"] is None
        assert "mr_field_short" in c[T]["mr_flags"]
        assert c[T]["mr_percent_at_max_field"] is not None
    assert any("mr_field_short" in w for w in res.warnings), res.warnings


def test_a_loop_within_five_percent_is_evaluated_at_its_own_reach(tmp_path):
    p = write_loops(tmp_path / "mr_tol_synth.dat", [(10.0, 5.0), (50.0, 4.75)])
    res = _analyze(p, mr_field_T=5.0)
    c = _curves(res)
    assert c[50]["mr_common_field_T"] == pytest.approx(4.75, abs=1e-3)
    assert c[50]["mr_percent_at_common_field"] == pytest.approx(100 * quad(50) * 4.75 ** 2,
                                                                abs=0.02)
    assert "mr_field_short" not in c[50]["mr_flags"]


def test_unseparated_loops_use_the_raw_loop(mixed):
    res = _analyze(mixed, mr_symmetrization=False)
    for T, c in _curves(res).items():
        assert c["mr_common_field_basis"] == "raw"
        assert c["mr_common_field_T"] == pytest.approx(5.0, abs=1e-3)
        assert c["mr_percent_at_common_field"] is not None


def test_raw_without_pickup_agrees_with_even(tmp_path):
    p = write_loops(tmp_path / "mr_clean_synth.dat", LOOPS, pickup=False)
    raw = _curves(_analyze(p, mr_symmetrization=False))
    for T, c in raw.items():
        assert c["mr_percent_at_common_field"] == pytest.approx(100 * quad(T) * 25.0, abs=0.02)


def test_export_carries_the_common_field_columns(mixed, tmp_path):
    out = export_result(_analyze(mixed), tmp_path / "e")
    with open(out["mr_percent"], encoding="utf-8") as f:
        rows = list(csv.DictReader(ln for ln in f if not ln.startswith("#")))
    assert {"mr_percent_at_common_field", "mr_common_field (T)", "mr_common_field_basis",
            "mr_flags"} <= set(rows[0])
    assert all(float(r["mr_common_field (T)"]) == pytest.approx(5.0, abs=1e-3) for r in rows)


# ---- R9 rounds 4-5: the common-field scalar and its rho(0) -----------------------------------
# Owner decision (R9 round 5): the even MR at a common field |b| is the even value of the
# genuine time-reversal pair(s) only - main(s*b) with the RETURN at -s*b. On 0 -> +B -> -B -> 0
# that is down(+b) + return(-b) (`mr_common_field_pairing = "down+return"`); a closed loop
# +B -> -B -> +B has both pairs and averages them ("both_pairs"); a side whose mirror comes from
# the virgin curve is never used; no genuine pair reaching |b| -> declined
# (`mr_no_time_reversal_pair`). The array keeps one rho(0): symmetrization.rho_zero_field.
# Hysteretic synthetic fixtures, drift correction off.

_FIX = pathlib.Path(__file__).resolve().parent / "fixtures"


def _fix_curve(name, ch=1, **rcfg):
    cfg = RunConfig.load(resistivity={"exclude_hall_channel": False, "mr_drift_bmin_oe": 1e9,
                                      "mr_field_T": 3.0, **rcfg})
    res = ResistivityAnalyzer().analyze(load_dat(_FIX / f"{name}.dat"), cfg)
    b = next(b for b in res.data["bridges"] if b["channel"] == ch)
    (c,) = b["rho_h_curves"]
    return res, c


def _side(F, Y, side, b, keep=None):
    m = np.sign(F) == side
    if keep is not None:
        m &= keep
    a, y = np.abs(F[m]), Y[m]
    o = np.argsort(a)
    return float(np.interp(b, a[o], y[o]))


@pytest.mark.parametrize("name,rcfg", [
    ("rho_mr_steep_synth", {}),
    ("rho_mr_steep_synth", {"mr_rho0_down": "nearest"}),
    ("rho_mr_steep_synth", {"mr_rho0_baseline": "main_post_mean"}),
    ("rho_mr_fm_synth", {}),
])
def test_common_field_scalar_is_the_down_return_pair(name, rcfg):
    _res, c = _fix_curve(name, **rcfg)
    s = c["symmetrization"]
    F, E, M = (np.asarray(s[k], float) for k in ("field", "rho_even", "mr_percent"))
    src = np.asarray(s["pair_source"])
    r0 = s["rho_zero_field"]
    b = c["mr_common_field_T"] * 1e4
    assert c["mr_common_field_basis"] == "even" and b == pytest.approx(3e4)
    assert c["mr_common_field_pairing"] == "down+return"
    np.testing.assert_allclose(M, (E / r0 - 1) * 100, rtol=1e-12)
    # +b on the down branch pairs with the return at -b; -b pairs with the virgin curve
    assert set(src[F > 0]) == {"return"} and "virgin" in set(src[F < 0])
    pair = _side(F, M, 1.0, b)
    assert c["mr_percent_at_common_field"] == pytest.approx(pair, rel=1e-9)
    assert _side(F, E, 1.0, b) / (1 + c["mr_percent_at_common_field"] / 100) == \
        pytest.approx(r0, rel=1e-9)
    old = 0.5 * (pair + _side(F, M, -1.0, b))                  # the pre-round-5 +-b average
    assert abs(c["mr_percent_at_common_field"] - old) > 1e-3


def test_closed_loop_averages_both_time_reversal_pairs():
    # +5 -> -5 -> +5 T: the return covers both signs, both pairs are genuine
    _res, c = _fix_curve("rho_mr_novirgin_synth")
    s = c["symmetrization"]
    F, M = np.asarray(s["field"], float), np.asarray(s["mr_percent"], float)
    assert set(s["pair_source"]) == {"return"}
    assert c["mr_common_field_pairing"] == "both_pairs"
    b = c["mr_common_field_T"] * 1e4
    both = 0.5 * (_side(F, M, 1.0, b) + _side(F, M, -1.0, b))
    assert c["mr_percent_at_common_field"] == pytest.approx(both, rel=1e-9)


def test_no_time_reversal_pair_declines():
    from cryosweep_core.analyzers.resistivity import RhoHCurve, _apply_common_field
    from cryosweep_core.analyzers.field_symmetrization import FieldSymmetrization
    F = [-5e4, -3e4, -1e4, 1e4, 3e4, 5e4]
    sym = FieldSymmetrization(applicable=True, rho_zero_field=1.0, mr_percent_at_max_field=-5.0,
                              max_abs_field_oe=5e4, field=F, rho_even=[0.95] * 6,
                              rho_odd=[0.0] * 6, mr_percent=[-5.0] * 6,
                              pair_source=["virgin"] * 6)
    c = RhoHCurve(held_temp_k=10.0, symmetrization=sym, mr_percent_at_max_field=1.0,
                  max_abs_field_oe=5e4, rho_zero_field=1.0)

    class _B:
        rho_h_curves = [c]
    warn = []
    _apply_common_field([_B()], RunConfig.load(resistivity={"mr_field_T": 3.0}), warn)
    assert c.mr_percent_at_common_field is None
    assert "mr_no_time_reversal_pair" in c.mr_flags
    assert c.mr_common_field_pairing is None
    assert any("time-reversal" in w for w in warn)


def test_mr_t_figure_draws_the_scalar():
    from cryosweep_core.plotting.catalog import BUILTIN_PLOTKINDS, select_series
    from cryosweep_core.plotting.spec import PlotSpec
    res, c = _fix_curve("rho_mr_steep_synth")
    kind = next(k for k in BUILTIN_PLOTKINDS if k.key == "resistivity_mr_pct_t")
    (ser,) = [x for x in select_series(kind.series(res), PlotSpec()) if x.key.startswith("b1:")]
    assert ser.y == [pytest.approx(c["mr_percent_at_common_field"], rel=1e-12)]


def test_curve_rho0_is_the_one_branch_baseline_and_says_so():
    # rho_h_curves[].rho_zero_field is the baseline of the one-branch (raw) MR - not the even
    # MR's - and the curve names it; the even baseline lives in symmetrization.rho_zero_field
    _res, c = _fix_curve("rho_mr_steep_synth")
    assert c["rho_zero_field_basis"] == "one_branch"
    assert c["rho_zero_field"] != pytest.approx(c["symmetrization"]["rho_zero_field"], rel=1e-3)
    # the raw MR(H) curve on the figure divides by the same curve-level baseline
    from cryosweep_core.plotting.catalog import BUILTIN_PLOTKINDS
    res, _ = _fix_curve("rho_mr_steep_synth")
    kind = next(k for k in BUILTIN_PLOTKINDS if k.key == "resistivity_mr_pct")
    raw = next(x for x in kind.series(res) if x.key.startswith("b1:") and x.part == "raw")
    rho, r0 = np.asarray(c["rho"]), c["rho_zero_field"]
    np.testing.assert_allclose(raw.y, (rho - r0) / r0 * 100, rtol=1e-12)
