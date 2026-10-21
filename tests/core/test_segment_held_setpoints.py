"""Segmentation of field loops measured on cooling (one loop per held temperature).

Two defects broke Hall analysis of a loop sequence (virgin 0->+5 T, down +5->-5 T,
return -5->0 T, then the next loop a few K lower, no temperature-ramp rows between loops):

1. `_merge_consecutive` joined same-direction neighbours whose held temperatures agreed within
   cluster_rel_tol (5 % RELATIVE: 10 K at 200 K). The return of one loop and the virgin of the
   next were stitched into one segment with a held temperature nobody measured (153 K ...).
2. `min_segment_len` (8) dropped the 5-reading coarse virgin/return sweeps, so only the down
   sweep survived at the high temperatures -- and with them gone, the downs of two
   neighbouring loops became row-adjacent and merged too.
"""
import numpy as np
import pandas as pd
import pytest

from cryosweep_core.config import RunConfig
from cryosweep_core.detect.sweeps import segment_sweeps
from cryosweep_core.io.columns import ColumnMap, canonicalize_columns
from cryosweep_core.io.loader import load_dat
from tests.core.fixtures.make_hall_cooling_loops import (
    TEMPS, coarse, loop_fields, write_hall_cooling_loops)

CFG = RunConfig.load()
T_DRIFT = CFG.stability.drift_max["temperature"]


def _field_segments(path):
    rt = load_dat(path)
    df, cmap = canonicalize_columns(rt.df, rt.header)
    return [s for s in segment_sweeps(df, cmap, CFG) if s.swept.name == "field"]


def _by_temperature(segs):
    out = {}
    for s in segs:
        out.setdefault(round(s.setpoint["temperature"]), []).append(s)
    return out


def test_no_segment_straddles_two_held_temperatures(hall_cooling_loops_synth_path):
    segs = _field_segments(hall_cooling_loops_synth_path)
    for s in segs:
        # a segment holds ONE temperature: its spread is hold noise, not a 4 K step
        assert s.tol["temperature"] <= T_DRIFT, (s.setpoint["temperature"], s.tol)
    held = sorted(_by_temperature(segs))
    assert held == sorted(round(t) for t in TEMPS), held


def test_every_loop_keeps_virgin_down_and_return(hall_cooling_loops_synth_path):
    by_T = _by_temperature(_field_segments(hall_cooling_loops_synth_path))
    for T in TEMPS:
        segs = by_T[round(T)]
        virgin, down, ret = loop_fields(T)
        ups = sorted((s for s in segs if s.branch == "up"), key=lambda s: s.idx[0])
        downs = [s for s in segs if s.branch == "down"]
        assert len(downs) == 1, (T, [(s.branch, len(s.idx)) for s in segs])
        assert len(ups) == 2, (T, [(s.branch, len(s.idx)) for s in segs])  # virgin, return
        v, r = ups
        # the virgin runs 0 -> +5 T; the return runs -5 T -> 0. A turnaround reading belongs
        # to the run that ends there, so the return starts one field step above -5 T.
        step = 5e4 / (len(ret) - 1)
        assert v.x.min() <= step and v.x.max() == pytest.approx(5e4), (T, v.x)
        assert r.x.min() == pytest.approx(-5e4 + step) and r.x.max() == pytest.approx(0.0), (T, r.x)
        if coarse(T):
            assert len(v.idx) >= len(virgin) - 1 and len(r.idx) >= len(ret) - 1


def test_narrow_temperature_range_single_block(tmp_path):
    # 155/151/147 K only: the temperature span is too small for the ambiguous-block recovery
    # to split the file per loop, so the whole file is ONE field block. The return of one
    # loop and the virgin of the next are then one same-direction run straddling 4 K.
    p = tmp_path / "narrow.dat"
    write_hall_cooling_loops(p, temps=(155.0, 151.0, 147.0))
    by_T = _by_temperature(_field_segments(p))
    assert sorted(by_T) == [147, 151, 155], sorted(by_T)
    for T, segs in by_T.items():
        assert sorted(s.branch for s in segs) == ["down", "up", "up"], \
            (T, [(s.branch, len(s.idx)) for s in segs])
        for s in segs:
            assert s.tol["temperature"] <= T_DRIFT


# --- what must keep working ---------------------------------------------------------------

CMAP = ColumnMap(logical={"temperature": "T", "field": "H"}, unit={"temperature": "K", "field": "Oe"})


def _df(T, H):
    return pd.DataFrame({"T": np.asarray(T, float), "H": np.asarray(H, float)})


def test_settle_gap_inside_one_field_sweep_still_merges():
    # Bug 3b for a field sweep: one physical up-sweep at 200 K interrupted by a settle pause
    # (field held for 40 rows, T noise only). Both halves hold the same temperature, so they
    # are one segment.
    rng = np.random.default_rng(1)
    H = np.concatenate([np.linspace(-50000, 0, 40), np.zeros(40), np.linspace(0, 50000, 40),
                        np.linspace(50000, -50000, 80)])
    T = 200.0 + 0.02 * rng.standard_normal(H.size)
    segs = [s for s in segment_sweeps(_df(T, H), CMAP, CFG) if s.branch == "up"]
    assert len(segs) == 1, [(s.idx[0], s.idx[-1]) for s in segs]


def test_short_reversal_in_a_temperature_ramp_is_not_a_segment():
    # a 5-row overshoot/undershoot inside a warming ramp is noise, not a sweep: it is short AND
    # covers a negligible part of the ramp.
    rng = np.random.default_rng(2)
    T = np.concatenate([np.linspace(2.0, 15.0, 100), np.linspace(14.97, 14.85, 5),
                        np.linspace(15.0, 30.0, 100)])
    H = 1000.0 + 0.5 * rng.standard_normal(T.size)
    segs = segment_sweeps(_df(T, H), CMAP, CFG)
    assert [s.branch for s in segs] == ["up"], [(s.branch, len(s.idx)) for s in segs]


def test_short_fragment_at_a_loop_turnaround_is_not_a_segment():
    # a few readings creeping back at the +5 T turnaround (field overshoot) are not a sweep
    rng = np.random.default_rng(3)
    H = np.concatenate([np.linspace(0, 50000, 41), [49990, 49980, 49985, 49995, 50000],
                        np.linspace(50000, -50000, 81)])
    T = 150.0 + 0.01 * rng.standard_normal(H.size)
    segs = segment_sweeps(_df(T, H), CMAP, CFG)
    assert sorted(s.branch for s in segs) == ["down", "up"], [(s.branch, len(s.idx)) for s in segs]


def test_hall_groups_one_point_per_real_temperature(hall_cooling_loops_synth_path):
    from cryosweep_core.analyzers.hall import HallAnalyzer
    rt = load_dat(hall_cooling_loops_synth_path)
    cfg = RunConfig.load(hall={"hall_channel": 1, "thickness_mm": 0.1})
    res = HallAnalyzer().analyze(rt, cfg)
    pts = res.data["points"]
    temps = [p["temperature"] for p in pts]
    assert sorted(temps) == sorted(TEMPS), temps
    for p in pts:
        virgin, down, ret = loop_fields(p["temperature"])
        # Stage A sees the whole loop (allowing one shared row at each branch boundary)
        assert p["n_points"] >= len(virgin) + len(down) + len(ret) - 3, p
        assert p["antisymmetrized"] is True
