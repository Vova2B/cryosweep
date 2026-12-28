# tests/core/test_hall_fit_window.py
"""The headline R_H fit window (HallCfg.fit_bmax_T) and the through-origin antisym fit
(HallCfg.fit_through_origin).

The headline R_H is a straight line through the antisymmetrised R_xy over 0..B_max of EACH
loop. When the loops of one file reach different fields (e.g. +-8 T at low T, +-5 T above),
any curvature in R_xy(B) makes R_H(T) step exactly where B_max changes: a window artefact
that reads as physics. A common window removes it; without one, a file whose loops differ
is flagged. Separately, the antisymmetrised curve is odd by construction (its physical
intercept is 0); a free intercept absorbs curvature into the offset and moves the slope,
so the through-origin fit is available and BOTH are always reported, with the free fit's
intercept next to them.
"""
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from cryosweep_core.analyzers.hall import HallAnalyzer
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat

ROOT = pathlib.Path(__file__).parents[2]
_HDR = ("[Header]\nBYAPP, Resistivity\nINFO, window_synth, SAMPLE\n[Data]\n"
        "Temperature (K),Magnetic Field (Oe),Bridge 1 Resistance (Ohms),"
        "Bridge 2 Resistance (Ohms),Bridge 2 Resistivity (Ohm-m)\n")
THICK_MM = 0.1
A = 5e-4            # Ohm/T: the linear Hall slope


def _write(tmp_path, rxy, loops, name="w.dat"):
    """loops: [(T, Bmax_T), ...]. Each loop sweeps -Bmax -> +Bmax at a held T, then the
    temperature ramps (at the last field) to the next loop's T. rxy(B_T) -> Ohm, plus an
    even-in-B magnetoresistance admixture that antisymmetrisation must remove."""
    rows = []
    for k, (T, bmax) in enumerate(loops):
        for b in np.arange(-bmax * 1e4, bmax * 1e4 + 0.1, 1000.0):
            x = b / 1e4
            r = 1e-3 + 2e-5 * x ** 2 + rxy(x)
            rows.append(f"{T:.4f},{b:.1f},{r:.12e},{1e-3:.10e},{1e-6:.10e}")
        if k + 1 < len(loops):
            T2 = loops[k + 1][0]
            b = bmax * 1e4
            for t in np.linspace(T, T2, 25)[1:-1]:
                rows.append(f"{t:.4f},{b:.1f},{1e-3 + rxy(bmax):.12e},{1e-3:.10e},{1e-6:.10e}")
    p = tmp_path / name
    p.write_text(_HDR + "\n".join(rows) + "\n")
    return p


def _an(path, **hall):
    return HallAnalyzer().analyze(load_dat(str(path)), RunConfig(
        hall={"hall_channel": 1, "thickness_mm": THICK_MM, **hall}))


LOOPS = [(10.0, 8.0), (50.0, 8.0), (100.0, 8.0), (150.0, 5.0), (200.0, 5.0)]
_linear = lambda x: A * x
_cubic = lambda x: A * x + 2e-6 * x ** 3          # mild curvature, same at every T
_s_shape = lambda x: A * x + 3e-3 * np.tanh(x / 0.7)


def _rh(res):
    return {p["temperature"]: p["R_H"] for p in res.data["points"]}


# ------------------------------------------------------------------ common window

def test_loops_reach_the_fields_they_were_written_with(tmp_path):
    pts = _an(_write(tmp_path, _linear, LOOPS)).data["points"]
    assert [p["temperature"] for p in pts] == [T for T, _ in LOOPS]
    # the segmenter may trim one endpoint row of a loop (8.0 -> 7.9 T on this grid)
    assert [p["fit_bmax_T"] for p in pts] == pytest.approx([b for _, b in LOOPS], rel=0.02)


def test_a_linear_R_xy_gives_the_same_R_H_in_every_window(tmp_path):
    p = _write(tmp_path, _linear, LOOPS)
    for res in (_an(p), _an(p, fit_bmax_T=5.0)):
        assert list(_rh(res).values()) == pytest.approx([A * THICK_MM * 1e-3] * 5, rel=1e-9)


def test_differing_bmax_steps_R_H_and_is_flagged_without_a_common_window(tmp_path):
    res = _an(_write(tmp_path, _cubic, LOOPS))
    rh = _rh(res)
    step = rh[150.0] / rh[100.0] - 1.0
    assert abs(step) > 0.02                           # the window artefact, by construction
    assert rh[50.0] == pytest.approx(rh[100.0], rel=1e-9)   # same window, same R_H
    assert "fit_bmax_varies" in res.data["flags"]
    w = [x for x in res.warnings if "fit_bmax" in x]
    assert w and "--hall-fit-bmax" in w[0] and "4.9" in w[0]


def test_a_common_window_removes_the_step(tmp_path):
    res = _an(_write(tmp_path, _cubic, LOOPS), fit_bmax_T=4.5)
    rh = list(_rh(res).values())
    assert rh == pytest.approx([rh[0]] * 5, rel=1e-9)
    assert "fit_bmax_varies" not in res.data["flags"]
    assert all(p["fit_bmax_T"] == pytest.approx(4.5) for p in res.data["points"])


def test_equal_bmax_is_not_flagged(tmp_path):
    res = _an(_write(tmp_path, _cubic, [(10.0, 5.0), (50.0, 5.0), (100.0, 5.0)]))
    assert "fit_bmax_varies" not in res.data["flags"]
    assert not [x for x in res.warnings if "fit_bmax" in x]


def test_a_loop_short_of_the_common_window_is_flagged(tmp_path):
    res = _an(_write(tmp_path, _cubic, LOOPS), fit_bmax_T=8.0)
    by_t = {p["temperature"]: p for p in res.data["points"]}
    assert "fit_bmax_short" in by_t[150.0]["derived_flags"]
    assert "fit_bmax_short" not in by_t[10.0]["derived_flags"]
    assert "fit_bmax_short" not in by_t[50.0]["derived_flags"]    # 7.9 T: within 5 %
    assert by_t[150.0]["R_H"] is not None             # kept: a measurement, flagged
    assert [x for x in res.warnings if "fit_bmax_short" in x]


def test_the_ladder_runs_inside_the_common_window(tmp_path):
    res = _an(_write(tmp_path, _cubic, LOOPS), fit_bmax_T=4.5)
    p = res.data["points"][0]
    full = next(r for r in p["r_h_ladder"] if r["f"] == 1.0)
    assert full["R_H"] == p["R_H"]


def test_default_is_today_s_fit(tmp_path):
    p = _an(_write(tmp_path, _s_shape, LOOPS)).data["points"][0]
    assert p["r_h_fit_model"] == "free_intercept"
    assert p["R_H"] == p["R_H_free_intercept"]
    assert p["asym_intercept_ohm"] == p["asym_intercept_free_ohm"]


def test_bmax_must_be_positive():
    with pytest.raises(Exception):
        RunConfig(hall={"fit_bmax_T": 0.0})


# ------------------------------------------------------------------ through-origin

def test_s_shape_reports_origin_and_free_intercept_fits(tmp_path):
    p = _an(_write(tmp_path, _s_shape, LOOPS)).data["points"][0]
    free, origin = p["R_H_free_intercept"], p["R_H_through_origin"]
    assert free is not None and origin is not None
    # the S shape makes the free line steeper-offset: they differ by several %
    assert abs(free / origin - 1.0) > 0.05
    assert p["asym_intercept_free_ohm"] > 0           # tanh lifts the free line's offset


def test_through_origin_fit_is_the_headline_when_asked(tmp_path):
    p = _an(_write(tmp_path, _s_shape, LOOPS), fit_through_origin=True).data["points"][0]
    assert p["r_h_fit_model"] == "through_origin"
    assert p["R_H"] == p["R_H_through_origin"]
    assert p["asym_intercept_ohm"] == 0.0            # the drawn line goes through 0
    assert p["asym_intercept_free_ohm"] != 0.0       # the free fit's, still reported
    assert p["r_h_sigma"] is not None and p["r_h_sigma"] > 0


def test_on_a_line_both_fits_agree(tmp_path):
    p = _an(_write(tmp_path, _linear, LOOPS)).data["points"][0]
    assert p["R_H_through_origin"] == pytest.approx(p["R_H_free_intercept"], rel=1e-9)
    assert abs(p["asym_intercept_free_ohm"]) < 1e-12


def test_origin_fit_matches_the_closed_form(tmp_path):
    p = _an(_write(tmp_path, _s_shape, LOOPS), fit_through_origin=True).data["points"][0]
    B, R = np.asarray(p["field_asym_T"]), np.asarray(p["R_asym"])
    slope = float(np.sum(B * R) / np.sum(B * B))
    assert p["slope_ohm_per_T"] == pytest.approx(slope, rel=1e-12)
    resid = R - slope * B
    sig = np.sqrt(np.sum(resid ** 2) / (B.size - 1) / np.sum(B * B))
    assert p["slope_sigma_ohm_per_T"] == pytest.approx(sig, rel=1e-9)


# ------------------------------------------------------------------ export + CLI

def test_points_csv_carries_both_fits_and_the_window(tmp_path):
    import csv
    from cryosweep_core.io.export import export_result
    res = _an(_write(tmp_path, _s_shape, LOOPS), fit_bmax_T=4.5)
    out = export_result(res, str(tmp_path / "e"))
    with open(out["points"], newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(ln for ln in f if not ln.startswith("#")))
    for col in ("R_H_free_intercept (m^3/C)", "R_H_through_origin (m^3/C)",
                "asym_intercept_free (Ohm)", "fit_bmax (T)", "r_h_fit_model"):
        assert col in rows[0], col
    assert float(rows[0]["fit_bmax (T)"]) == pytest.approx(4.5)
    assert rows[0]["r_h_fit_model"] == "free_intercept"
    meta = json.loads(pathlib.Path(out["meta"]).read_text(encoding="utf-8"))
    assert meta["columns"]["points"]["fit_bmax (T)"]["unit"] == "T"
    assert meta["columns"]["points"]["asym_intercept_free (Ohm)"]["json_key"]


def _cli(*args):
    out = subprocess.run([sys.executable, "-m", "cryosweep_cli", *args], cwd=ROOT,
                         capture_output=True, text=True, encoding="utf-8")
    return json.loads(out.stdout)


def test_cli_flags_and_config_reach_the_fit(tmp_path):
    p = _write(tmp_path, _s_shape, LOOPS)
    base = ["--probe", "hall", "--hall-channel", "1", "--thickness", "0.1",
            "--thickness-unit", "mm"]
    j = _cli("analyze", str(p), *base, "--hall-fit-bmax", "4.5", "--hall-fit-through-origin")
    pts = j["data"]["points"]
    assert all(q["fit_bmax_T"] == pytest.approx(4.5) for q in pts)
    assert all(q["r_h_fit_model"] == "through_origin" for q in pts)
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"hall": {"fit_bmax_T": 4.5}}))
    j = _cli("analyze", str(p), *base, "--config", str(cfg))
    assert all(q["fit_bmax_T"] == pytest.approx(4.5) for q in j["data"]["points"])
    j = _cli("plot", str(p), *base, "--plot-kind", "hall_rh_t",
             "--out", str(tmp_path / "f.png"), "--hall-fit-bmax", "4.5")
    assert all(q["fit_bmax_T"] == pytest.approx(4.5) for q in j["data"]["points"])


# ------------------------------------------------------------------ verifier follow-ups

def test_instrument_sigma_of_an_origin_slope_uses_the_origin_estimator():
    """var(slope_origin) = sum(B^2 s^2) / (sum B^2)^2 -- not the with-intercept weights."""
    from cryosweep_core.analyzers.hall_sigma import slope_sigma_ols
    B = np.linspace(0.5, 5.0, 10)
    S = np.full(B.size, 2e-6)
    want = float(np.sqrt(np.sum(B ** 2 * S ** 2)) / np.sum(B ** 2))
    assert slope_sigma_ols(B, S, through_origin=True) == pytest.approx(want, rel=1e-12)
    assert slope_sigma_ols(B, S) != pytest.approx(want, rel=1e-3)   # the free one differs


def test_a_window_too_narrow_to_fit_is_named(tmp_path):
    res = _an(_write(tmp_path, _cubic, LOOPS), fit_bmax_T=0.15)
    assert all(p["R_H"] is None for p in res.data["points"])
    w = [x for x in res.warnings if "fit_bmax" in x and "too few" in x]
    assert w and "0.15" in w[0]


# ------------------------------------------------------------------ coarse grids (orch H1)

def _write_grid(tmp_path, rxy, temps, grid_T, name="g.dat"):
    """Each loop sweeps the symmetric grid -grid..+grid (tesla, as stored: e.g. 5.00004)."""
    g = sorted(grid_T)
    sweep = [-b for b in reversed(g)] + list(g)
    rows = []
    for k, T in enumerate(temps):
        for x in sweep:
            r = 1e-3 + 2e-5 * x ** 2 + rxy(x)
            rows.append(f"{T:.4f},{x * 1e4:.1f},{r:.12e},{1e-3:.10e},{1e-6:.10e}")
        if k + 1 < len(temps):
            for t in np.linspace(T, temps[k + 1], 25)[1:-1]:
                rows.append(f"{t:.4f},{g[-1] * 1e4:.1f},{1e-3 + rxy(g[-1]):.12e},"
                            f"{1e-3:.10e},{1e-6:.10e}")
    p = tmp_path / name
    p.write_text(_HDR + "\n".join(rows) + "\n")
    return p


_COARSE = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.3, 5.00004, 5.7, 6.4, 7.1, 7.8, 8.3]


def test_a_coarse_grid_that_runs_past_the_window_is_not_short(tmp_path):
    res = _an(_write_grid(tmp_path, _cubic, [2.0, 50.0, 100.0], _COARSE), fit_bmax_T=5.0)
    for p in res.data["points"]:
        assert "fit_bmax_short" not in p["derived_flags"], p["temperature"]
    assert not [x for x in res.warnings if "fit_bmax_short" in x]


def test_a_grid_point_at_the_window_edge_is_fitted(tmp_path):
    res = _an(_write_grid(tmp_path, _cubic, [2.0, 50.0, 100.0], _COARSE), fit_bmax_T=5.0)
    p = res.data["points"][0]
    assert p["fit_bmax_T"] == pytest.approx(5.0, rel=1e-4)     # 5.00004 T is inside 5 T


def test_a_loop_whose_own_range_ends_below_the_window_is_short(tmp_path):
    res = _an(_write_grid(tmp_path, _cubic, [2.0, 50.0], [g for g in _COARSE if g < 4.5]),
              fit_bmax_T=5.0)
    assert all("fit_bmax_short" in p["derived_flags"] for p in res.data["points"])
