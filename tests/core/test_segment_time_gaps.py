"""Segmentation never joins rows across a time gap (StabilityCfg.max_gap_s).

The defect: nothing in segmentation looked at the time column. A file can hold runs hours
apart (a second series, a re-mounted sample, rows logged before the contacts settled); such
rows could be stitched to a later loop -- a sweep simply continued across the pause -- and a
VSM M(H) block interrupted by a re-mount spanned both mounts.
A run of rows separated by more than max_gap_s with no reading in between is two runs.
"""
import numpy as np
import pandas as pd
import pytest

from cryosweep_core.config import RunConfig
from cryosweep_core.detect.sweeps import segment_sweeps
from cryosweep_core.detect.vsm_blocks import classify_vsm_blocks
from cryosweep_core.io.columns import ColumnMap, canonicalize_columns
from cryosweep_core.io.loader import load_dat
from tests.core.fixtures.make_hall_repeat_loops import GAP_S, write_hall_repeat_loops

CFG = RunConfig.load()
NO_GUARD = RunConfig.load(stability={"max_gap_s": None})


def _load(path):
    rt = load_dat(path)
    return canonicalize_columns(rt.df, rt.header)


def _t(df, cmap):
    return pd.to_numeric(df[cmap.logical["time"]], errors="coerce").to_numpy(float)


def _max_internal_gap(seg, t):
    ts = np.sort(t[seg.idx])
    return float(np.max(np.diff(ts))) if ts.size > 1 else 0.0


def test_default_max_gap_is_1800_s():
    assert CFG.stability.max_gap_s == 1800.0


def test_slow_ramp_with_600_s_pauses_is_not_split():
    # slow M(T) ramps can pause for several minutes inside one ramp.
    # The default must leave such a ramp whole.
    T = np.linspace(2.0, 30.0, 120)
    t = np.arange(T.size) * 20.0
    for i in (30, 60, 90):
        t[i:] += 600.0                       # three ~10 min row-free pauses inside the ramp
    df = pd.DataFrame({"Time": t, "Field (Oe)": np.full(T.size, 1000.0), "Temperature (K)": T,
                       "Long Moment (emu)": 1e-4 / T})
    df, cmap = canonicalize_columns(df, None)
    segs = [s for s in segment_sweeps(df, cmap, CFG) if s.swept.name == "temperature"]
    assert [(int(s.idx[0]), int(s.idx[-1])) for s in segs] == [(0, 119)]


def test_time_column_is_canonicalized():
    for name in ("Time Stamp (sec)", "Time"):
        df = pd.DataFrame({name: [0.0, 1.0], "Temperature (K)": [2.0, 2.0]})
        _, cmap = canonicalize_columns(df, None)
        assert cmap.logical.get("time") == name, (name, cmap.logical)
        assert cmap.unit["time"] == "s"


def test_no_segment_straddles_a_time_gap(tmp_path):
    p = tmp_path / "repeat.dat"
    write_hall_repeat_loops(p, lead_bad_rows=10)
    df, cmap = _load(p)
    t = _t(df, cmap)
    segs = segment_sweeps(df, cmap, CFG)
    assert segs
    for s in segs:
        assert _max_internal_gap(s, t) <= CFG.stability.max_gap_s, \
            (s.branch, s.setpoint, s.idx[0], s.idx[-1], _max_internal_gap(s, t) / 3600)


def test_bad_lead_rows_are_not_stitched_to_the_first_loop(tmp_path):
    # the 10 lead rows must stay out of the first loop: without a gap guard a run can
    # continue across the 12 h pause and swallow the loop's first rows
    p = tmp_path / "repeat.dat"
    write_hall_repeat_loops(p, lead_bad_rows=10)
    df, cmap = _load(p)
    for s in segment_sweeps(df, cmap, CFG):
        assert not (s.idx.min() < 10 <= s.idx.max()), (s.branch, s.idx.min(), s.idx.max())


def test_same_temperature_sweeps_either_side_of_a_gap_stay_apart(tmp_path):
    # one loop at 200 K, then the same loop 12 h later: the return (-5 -> 0 T) of the first
    # and the virgin (0 -> +5 T) of the second are row-adjacent, same direction, same T.
    p = tmp_path / "two200.dat"
    write_hall_repeat_loops(p, series_temps=((200.0,), (200.0,)))
    df, cmap = _load(p)
    segs = [s for s in segment_sweeps(df, cmap, CFG) if s.swept.name == "field"]
    assert sorted(s.branch for s in segs) == ["down", "down", "up", "up", "up", "up"], \
        [(s.branch, len(s.idx)) for s in segs]


def test_guard_can_be_switched_off(tmp_path):
    # The knob is real: with max_gap_s=None the old behaviour (stitch across the pause) comes
    # back, so the tests above pin the guard and not some other change.
    p = tmp_path / "two200.dat"
    write_hall_repeat_loops(p, series_temps=((200.0,), (200.0,)))
    df, cmap = _load(p)
    t = _t(df, cmap)
    segs = segment_sweeps(df, cmap, NO_GUARD)
    assert max(_max_internal_gap(s, t) for s in segs) >= GAP_S - 700


def test_threshold_is_configurable(tmp_path):
    p = tmp_path / "two200.dat"
    write_hall_repeat_loops(p, series_temps=((200.0,), (200.0,)))
    df, cmap = _load(p)
    t = _t(df, cmap)
    wide = RunConfig.load(stability={"max_gap_s": 2 * GAP_S})
    assert max(_max_internal_gap(s, t) for s in segment_sweeps(df, cmap, wide)) >= GAP_S - 700


def test_continuous_or_untimed_files_segment_exactly_as_before(tmp_path, hall_cooling_loops_synth_path):
    # no gap anywhere (10 s cadence): the guard changes nothing
    df, cmap = _load(hall_cooling_loops_synth_path)
    a = segment_sweeps(df, cmap, CFG)
    b = segment_sweeps(df, cmap, NO_GUARD)
    assert [(s.branch, list(s.idx)) for s in a] == [(s.branch, list(s.idx)) for s in b]
    # a file whose Time Stamp is 0 everywhere carries no timing: nothing can be split
    p = tmp_path / "untimed.dat"
    write_hall_repeat_loops(p, series_temps=((200.0,), (200.0,)), time_column=False)
    df, cmap = _load(p)
    a = segment_sweeps(df, cmap, CFG)
    b = segment_sweeps(df, cmap, NO_GUARD)
    assert [(s.branch, list(s.idx)) for s in a] == [(s.branch, list(s.idx)) for s in b]


def test_gap_chunks_helper():
    from cryosweep_core.detect.gaps import gap_chunks, time_seconds
    t =np.array([0.0, 15.0, 30.0, 30.0 + 7200.0, 7245.0, np.nan, 7260.0])
    df = pd.DataFrame({"Time Stamp (sec)": t})
    _, cmap = canonicalize_columns(df, None)
    assert time_seconds(df, cmap) is not None
    assert gap_chunks(df, cmap, CFG) == [(0, 3), (3, 7)]
    assert gap_chunks(df, cmap, NO_GUARD) == [(0, 7)]
    # a backwards jump (two files appended) is a break as well
    df2 = pd.DataFrame({"Time Stamp (sec)": [5000.0, 5015.0, 10.0, 25.0]})
    _, cmap2 = canonicalize_columns(df2, None)
    assert gap_chunks(df2, cmap2, CFG) == [(0, 2), (2, 4)]
    # no time column: one chunk
    assert gap_chunks(pd.DataFrame({"x": [1, 2, 3]}), ColumnMap({}, {}), CFG) == [(0, 3)]


# --- magnetometry ---------------------------------------------------------------------------

def _vsm_remount_frame():
    """A 10 K M(H) branch +5 T -> -5 T whose second half was measured after a 20 h re-mount
    (sample taken out and mounted again), same temperature, same direction."""
    H = np.linspace(50000.0, -50000.0, 201)
    t = np.arange(H.size) * 15.0
    t[120:] += 20 * 3600.0
    rng = np.random.default_rng(4)
    T = 10.0 + 0.01 * rng.standard_normal(H.size)
    m = 1e-3 * np.tanh(H / 5000.0)
    m[120:] *= 0.7                           # remounted sample: different filling factor
    return pd.DataFrame({"Time Stamp (sec)": t, "Temperature (K)": T,
                         "Magnetic Field (Oe)": H, "Moment (emu)": m})


def test_vsm_remount_gap_splits_the_field_block():
    df, cmap = canonicalize_columns(_vsm_remount_frame(), None)
    blks = [b for b in classify_vsm_blocks(df, cmap, CFG) if b.kind == "field"]
    for b in blks:
        assert not (b.start < 120 < b.end), (b.start, b.end)
    assert {b.start for b in blks} >= {0, 120}
    # switched off: the one block across both mounts comes back
    blks_off = classify_vsm_blocks(df, cmap, NO_GUARD)
    assert any(b.start < 120 < b.end for b in blks_off)


def test_vsm_loops_carry_their_start_time(tmp_path):
    from cryosweep_core.analyzers.mag import VSMAnalyzer
    rt = _vsm_rawtable(_vsm_remount_frame(), tmp_path)
    res = VSMAnalyzer().analyze(rt, CFG)
    loops = res.data["loops"]
    assert len(loops) >= 2
    t0 = [L["t_start_h"] for L in loops]
    assert t0[0] == pytest.approx(0.0, abs=1e-9)
    assert any(abs(x - (20 + 120 * 15 / 3600)) < 0.01 for x in t0), t0
    assert any("time gap" in w for w in res.warnings), res.warnings


def _vsm_rawtable(df, tmp_path):
    """Write an in-memory VSM frame as a .dat (header with mass and molar mass) and load it."""
    p = tmp_path / "vsm_remount.dat"
    head = ("[Header]\nTITLE,vsm_remount\nBYAPP,VSM,1.0,1.0\nINFO,5.0,MASS:Sample Mass (mg)\n"
            "INFO,200.0,MOLWGHT:Formula Weight (g/mole)\n[Data]\n")
    p.write_text(head + df.to_csv(index=False, lineterminator="\n"), encoding="utf-8")
    return load_dat(str(p))


def test_mpms_time_column_splits_a_resumed_temperature_ramp():
    # MPMS classic files name the column plain "Time" (seconds). A warming ramp at 1 kOe,
    # interrupted for 20 h (helium refill) and resumed at the same field and temperature, is
    # two ramps, not one.
    T = np.concatenate([np.linspace(2.0, 150.0, 80), np.linspace(150.5, 300.0, 80)])
    t = np.arange(T.size) * 60.0
    t[80:] += 20 * 3600.0
    df = pd.DataFrame({"Time": t, "Field (Oe)": np.full(T.size, 1000.0), "Temperature (K)": T,
                       "Long Moment (emu)": 1e-4 / T})
    df, cmap = canonicalize_columns(df, None)
    segs = [s for s in segment_sweeps(df, cmap, CFG) if s.swept.name == "temperature"]
    assert [(int(s.idx[0]), int(s.idx[-1])) for s in segs] == [(0, 79), (80, 159)], \
        [(int(s.idx[0]), int(s.idx[-1])) for s in segs]
    assert len(segment_sweeps(df, cmap, NO_GUARD)) == 1
