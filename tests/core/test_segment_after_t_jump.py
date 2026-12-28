"""A field loop directly after a temperature sweep and an abrupt temperature jump.

Sequence: a temperature sweep 3 -> 81 K at 1 T, then straight to 300 K (no settle rows)
and the usual loop (virgin 0 -> +5 T in coarse steps, down +5 -> -5 T, return -5 -> 0 T).
find_blocks labels rows by rolling activity over a +-`window` row neighbourhood; the windows
of the coarse virgin readings reach back across the 81 -> 300 K jump, so temperature "wins" them
and they land in the temperature block. That block is then ambiguous (the field moves 5 T in
it), and its recovery kept only the held-field temperature sweep: the virgin sweep vanished,
the 300 K loop had only down + return, and the branch-paired AHE fit had no B < 0 points.
"""
import pytest

from cryosweep_core.analyzers.hall import HallAnalyzer
from cryosweep_core.config import RunConfig
from cryosweep_core.detect.sweeps import segment_sweeps
from cryosweep_core.io.columns import canonicalize_columns
from cryosweep_core.io.loader import load_dat
from tests.core.fixtures.make_hall_cooling_loops import loop_fields, write_hall_cooling_loops

CFG = RunConfig.load()
TEMPS = (300.0, 250.0)
# coarse enough (3 K per reading) that the window straddling the jump spans 3 -> 300 K
T_SWEEP = (3.0, 81.0, 27, 1.0)


@pytest.fixture
def jump_path(tmp_path):
    p = tmp_path / "tsweep_then_loops.dat"
    write_hall_cooling_loops(p, temps=TEMPS, t_sweep=T_SWEEP)
    return p


def _segments(path):
    rt = load_dat(path)
    df, cmap = canonicalize_columns(rt.df, rt.header)
    return segment_sweeps(df, cmap, CFG)


def test_temperature_sweep_is_kept(jump_path):
    t_segs = [s for s in _segments(jump_path) if s.swept.name == "temperature"]
    assert len(t_segs) == 1, [(s.branch, len(s.idx)) for s in t_segs]
    assert t_segs[0].branch == "up" and t_segs[0].x.max() == pytest.approx(81.0)


def test_loop_after_the_jump_keeps_its_virgin_sweep(jump_path):
    f_segs = [s for s in _segments(jump_path) if s.swept.name == "field"]
    for T in TEMPS:
        segs = sorted((s for s in f_segs if round(s.setpoint["temperature"]) == round(T)),
                      key=lambda s: s.idx[0])
        assert [s.branch for s in segs] == ["up", "down", "up"], \
            (T, [(s.branch, len(s.idx), s.x.min(), s.x.max()) for s in segs])
        virgin, _down, _ret = loop_fields(T)
        v = segs[0]
        assert v.x.min() == pytest.approx(0.0) and v.x.max() == pytest.approx(5e4), (T, v.x)
        # every virgin reading (the fixture's down sweep repeats +5 T; held readings at the
        # turnaround go to the run that ends there)
        assert len(v.idx) >= len(virgin), (T, v.x)
        for s in segs:
            assert s.tol["temperature"] <= CFG.stability.drift_max["temperature"]


def test_hall_branch_path_pairs_the_loop_after_the_jump(jump_path):
    cfg = RunConfig.load(hall={"hall_channel": 1, "thickness_mm": 0.1, "ahe_branch": True})
    res = HallAnalyzer().analyze(load_dat(jump_path), cfg)
    by_T = {round(p["temperature"]): p for p in res.data["points"]}
    assert sorted(by_T) == [250, 300], sorted(by_T)
    for T in (250, 300):
        ahe = by_T[T]["ahe"]
        assert "no_paired_branches" not in ahe["flags"], (T, ahe["flags"])
        down = ahe["down"]
        assert "fit_too_few_points" not in down["flags"], (T, down["flags"])
        # rho_down needs R_up(-B) for B < 0: only the virgin sweep supplies up readings at B > 0
        assert min(down["field_T"]) == pytest.approx(-5.0) and max(down["field_T"]) == pytest.approx(5.0)
