"""Hall field-sweep analysis: each loop instance is analysed on its own.

The defect: field segments were grouped by clustered temperature ONLY, so two series
measured at one temperature under different conditions (another excitation, hours apart)
became one antisymmetrisation, which can move Stage B R_H by an order of magnitude -- a
number neither measurement supports.
A loop instance is a temperature cluster x a contiguous run: a new instance starts when a field
sweep at ANOTHER temperature, a time gap (StabilityCfg.max_gap_s), or a temperature excursion lies
between two sweeps.
"""
import csv
import pathlib

import numpy as np
import pytest

from cryosweep_core.analyzers.hall import HallAnalyzer
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from tests.core.fixtures.make_hall_repeat_loops import write_hall_repeat_loops

D_MM = 0.1


def _analyze(path, channel=1, **hall):
    cfg = RunConfig.load(hall={"hall_channel": channel, "thickness_mm": D_MM, **hall})
    return HallAnalyzer().analyze(load_dat(str(path)), cfg)


def _at(points, T):
    return sorted((p for p in points if p["temperature"] == pytest.approx(T)),
                  key=lambda p: p["loop_index"])


@pytest.mark.parametrize("channel", [1, 2])
def test_two_series_at_one_temperature_give_two_points(tmp_path, channel):
    p = tmp_path / "repeat.dat"
    truth = write_hall_repeat_loops(p)
    res = _analyze(p, channel=channel)
    pts = res.data["points"]
    key = "slope" if channel == 1 else "slope_ch2"
    for T in (300.0, 200.0, 100.0):
        inst = _at(pts, T)
        assert [q["loop_index"] for q in inst] == [0, 1], [(q["temperature"], q.get("loop_index")) for q in pts]
        for q, ser in zip(inst, truth["series"]):
            assert q["n_loops_at_temperature"] == 2
            # each instance carries ITS series' slope -- not a blend of the two
            assert q["slope_ohm_per_T"] == pytest.approx(ser[key], rel=0.02), (T, q["loop_index"])
            loop = next(L for L in ser["loops"] if L["temperature"] == T)
            assert q["t_start_h"] == pytest.approx(loop["t_start_h"], abs=0.01)
            assert q["t_end_h"] > q["t_start_h"]
            assert "repeat_loop_at_temperature" in q["derived_flags"]
    assert any("more than one loop instance" in w for w in res.warnings), res.warnings


def test_single_series_is_one_point_per_temperature_without_flags(tmp_path):
    p = tmp_path / "single.dat"
    truth = write_hall_repeat_loops(p, series_temps=((300.0, 200.0, 100.0),))
    res = _analyze(p)
    pts = res.data["points"]
    assert sorted(q["temperature"] for q in pts) == [100.0, 200.0, 300.0]
    for q in pts:
        assert q["loop_index"] == 0 and q["n_loops_at_temperature"] == 1
        assert "repeat_loop_at_temperature" not in q["derived_flags"]
        assert q["slope_ohm_per_T"] == pytest.approx(truth["series"][0]["slope"], rel=0.02)
    assert not any("loop instance" in w for w in res.warnings)


def test_bad_first_rows_before_a_long_pause_stay_out_of_the_first_loop(tmp_path):
    # first-contact rows, a long pause, then the first loop. Merged, the bad rows set the
    # loop's R_H (off by orders of magnitude).
    p = tmp_path / "lead.dat"
    truth = write_hall_repeat_loops(p, series_temps=((300.0, 200.0),), lead_bad_rows=10)
    res = _analyze(p)
    inst = _at(res.data["points"], 300.0)
    # the bad block is reported as its own instance (flagged, not silently dropped) ...
    assert len(inst) == 2, [(q["loop_index"], q["n_points"]) for q in inst]
    bad, good = inst
    assert bad["t_start_h"] == pytest.approx(0.0, abs=1e-6)
    assert bad["n_points"] <= 10
    assert "repeat_loop_at_temperature" in bad["derived_flags"]
    # ... and the loop itself is analysed alone
    assert good["slope_ohm_per_T"] == pytest.approx(truth["series"][0]["slope"], rel=0.02)
    assert good["n_points"] >= 80


@pytest.mark.parametrize("pattern", ["no_virgin", "unipolar"])
def test_other_sweep_patterns(tmp_path, pattern):
    p = tmp_path / f"{pattern}.dat"
    truth = write_hall_repeat_loops(p, pattern=pattern, series_temps=((200.0, 100.0), (200.0, 100.0)))
    pts = _analyze(p).data["points"]
    for T in (200.0, 100.0):
        inst = _at(pts, T)
        assert [q["loop_index"] for q in inst] == [0, 1]
        for q, ser in zip(inst, truth["series"]):
            if pattern == "unipolar":                  # no -B: Stage B cannot run
                assert q["antisymmetrized"] is False and q["R_H"] is None
            else:
                assert q["slope_ohm_per_T"] == pytest.approx(ser["slope"], rel=0.02)


def test_repeat_without_time_gap_is_still_split_by_the_temperatures_between(tmp_path):
    # continuous logging (no row-free pause anywhere): the 200 K loops are still two
    # instances, because the 100 K loop was measured between them
    p = tmp_path / "nogap.dat"
    write_hall_repeat_loops(p, series_temps=((200.0, 100.0), (200.0,)), gap_s=15.0, pause_s=15.0)
    inst = _at(_analyze(p).data["points"], 200.0)
    assert [q["loop_index"] for q in inst] == [0, 1]


def test_repeat_without_any_separator_is_one_instance(tmp_path):
    # two loops at 200 K back to back, nothing between them (no gap, no other T): one
    # continuous measurement at one setpoint -- the existing behaviour, one point
    p = tmp_path / "b2b.dat"
    write_hall_repeat_loops(p, series_temps=((200.0,), (200.0,)), gap_s=15.0, pause_s=15.0,
                            series=({"slope": 4.0e-4, "offset": 1.0e-3},))
    inst = _at(_analyze(p).data["points"], 200.0)
    assert len(inst) == 1 and inst[0]["n_loops_at_temperature"] == 1


def test_a_loop_measured_in_two_halves_is_still_one_point(tmp_path):
    # -B half at 200 K, the 100 K half, then the +B half at 200 K in one session: neither
    # 200 K piece can be antisymmetrised alone, so they are joined (as before) and flagged
    one = ({"slope": 4.0e-4, "offset": 1.0e-3},)
    p = tmp_path / "halves.dat"
    write_hall_repeat_loops(p, series_temps=((200.0, 100.0), (200.0,)),
                            pattern=("neg_half", "pos_half"), gap_s=15.0, pause_s=15.0,
                            series=one)
    inst = _at(_analyze(p).data["points"], 200.0)
    assert len(inst) == 1
    q = inst[0]
    assert q["antisymmetrized"] is True
    assert q["slope_ohm_per_T"] == pytest.approx(4.0e-4, rel=0.02)
    assert "one_sided_sweeps_joined" in q["derived_flags"]
    # ... but never across a time gap: 12 h apart they are two (one-sided) instances
    p2 = tmp_path / "halves_gap.dat"
    write_hall_repeat_loops(p2, series_temps=((200.0, 100.0), (200.0,)),
                            pattern=("neg_half", "pos_half"), series=one)
    inst = _at(_analyze(p2).data["points"], 200.0)
    assert [q["loop_index"] for q in inst] == [0, 1]
    assert all(q["R_H"] is None for q in inst)


def test_combine_repeat_loops_is_opt_in_and_guarded(tmp_path):
    same = ({"slope": 4.0e-4, "offset": 1.0e-3},)
    p = tmp_path / "same.dat"
    write_hall_repeat_loops(p, series_temps=((200.0,), (200.0,)), series=same)
    # default: two points even when the loops agree
    assert len(_at(_analyze(p).data["points"], 200.0)) == 2
    # opt-in: offsets agree within noise -> one combined point, flagged
    inst = _at(_analyze(p, combine_repeat_loops=True).data["points"], 200.0)
    assert len(inst) == 1
    assert "repeat_loops_combined" in inst[0]["derived_flags"]
    assert inst[0]["n_loops_at_temperature"] == 2
    # opt-in, but the even offsets differ (different excitation): refused, kept apart, flagged
    q = tmp_path / "diff.dat"
    write_hall_repeat_loops(q, series_temps=((200.0,), (200.0,)))
    inst = _at(_analyze(q, combine_repeat_loops=True).data["points"], 200.0)
    assert len(inst) == 2
    for x in inst:
        assert "repeat_loops_offset_mismatch" in x["derived_flags"]
    # opt-in, identical even parts, but the reported excitation changed (0.3 -> 1 mA): a
    # different measurement -- refused before the offsets are even compared
    r = tmp_path / "exc.dat"
    write_hall_repeat_loops(r, series_temps=((200.0,), (200.0,)),
                            series=({"slope": 4.0e-4, "offset": 1.0e-3, "excitation_ua": 300.0},
                                    {"slope": 4.0e-4, "offset": 1.0e-3, "excitation_ua": 1000.0}))
    inst = _at(_analyze(r, combine_repeat_loops=True).data["points"], 200.0)
    assert len(inst) == 2
    for x in inst:
        assert "repeat_loops_excitation_mismatch" in x["derived_flags"]


def test_export_identifies_each_instance(tmp_path):
    from cryosweep_core.io.export import export_result
    p = tmp_path / "repeat.dat"
    write_hall_repeat_loops(p, series_temps=((200.0,), (200.0,)))
    res = _analyze(p)
    outs = export_result(res, str(tmp_path / "e"))
    lines = [ln for ln in pathlib.Path(outs["points"]).read_text(encoding="utf-8").splitlines()
             if not ln.startswith("#")]
    rows = list(csv.DictReader(lines))
    assert [r["loop_index"] for r in rows] == ["0", "1"]
    assert all(r["t_start (h)"] for r in rows)        # 0.8.0 contract: unit in the header
    assert {r["n_loops_at_temperature"] for r in rows} == {"2"}
    ladder = list(csv.DictReader(
        [ln for ln in pathlib.Path(outs["hall_ladder"]).read_text(encoding="utf-8").splitlines()
         if not ln.startswith("#")]))
    assert {r["loop_index"] for r in ladder} == {"0", "1"}


def test_plot_series_keys_stay_unique(tmp_path):
    from cryosweep_core.plotting.catalog import (series_hall_asym_vs_B, series_hall_raw_vs_asym,
                                                 series_hall_rxy_vs_B)
    p = tmp_path / "repeat.dat"
    write_hall_repeat_loops(p, series_temps=((200.0,), (200.0,)))
    res = _analyze(p)
    for fn in (series_hall_rxy_vs_B, series_hall_asym_vs_B, series_hall_raw_vs_asym):
        keys = [s.key for s in fn(res)]
        assert len(keys) == len(set(keys)), (fn.__name__, keys)
    labels = [s.label for s in series_hall_rxy_vs_B(res)]
    assert len(set(labels)) == 2, labels


def test_time_gaps_are_reported(tmp_path):
    p = tmp_path / "repeat.dat"
    write_hall_repeat_loops(p, series_temps=((200.0,), (200.0,)))
    d = _analyze(p).data
    assert d["max_gap_s"] == 1800.0
    assert any(g["gap_h"] == pytest.approx(12.0, abs=0.2) for g in d["time_gaps"]), d["time_gaps"]
