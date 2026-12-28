"""hall-tdep odd-part integrity (KNOWN-ISSUES 57).

n = 1/(e|R_H|) holds only when the antisymmetric part of R_xy is the ordinary Hall term, i.e.
linear in B with slope R_0/d, and only when R(+B, T) and R(-B, T) are comparable readings. On a
ferromagnet the odd part is dominated by the anomalous term R_s*M(T, B), and on a fixed-field
temperature-sweep protocol the +B and -B ramps can come from different runs (warming vs
cooling, a different drive). Without these gates a ferromagnet's anomalous odd part, or a
mixed +-B pair, was turned into a carrier density with a confident sign.

Every fixture is synthetic (tests/core/fixtures/make_hall_tdep_magnetic.py), written into
tmp_path from its formula."""
import csv
import json
import pathlib
import sys

import pytest

from cryosweep_core.analyzers.hall_tempdep import HallTempDepAnalyzer
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "fixtures"))
import make_hall_tdep_magnetic as mk  # noqa: E402

NEW_WITHHOLD_FLAGS = {"odd_part_nonlinear", "odd_part_nonlinear_in_file",
                      "odd_linearity_untested", "pair_mixes_runs"}


def _run(tmp_path, scenario, **hall):
    path = getattr(mk, scenario)(tmp_path / f"{scenario}.dat")
    cfg = RunConfig(hall={"hall_channel": 1, "thickness_mm": mk.THICKNESS_M * 1e3, **hall})
    res = HallTempDepAnalyzer().analyze(load_dat(str(path)), cfg)
    return res, res.data["points"]


def _cap(res, name):
    return next(c for c in res.data["capabilities"] if c["name"] == name)


# ---- (a) a non-magnetic metal keeps publishing -------------------------------------

def test_metal_with_several_fields_publishes_exact_n(tmp_path):
    res, pts = _run(tmp_path, "metal_multi")
    assert len(pts) > 50
    for p in pts:
        assert p["R_H"] == pytest.approx(mk.R_H_METAL, rel=1e-9)
        assert p["carrier_n"] is not None and p["carrier_type"] == "electrons"
        assert p["odd_linearity"] == "linear"
        assert p["odd_fields_T"] == pytest.approx([1.5, 5.0])
        assert p["pair_flags"] == []
        assert not NEW_WITHHOLD_FLAGS & set(p["derived_flags"])
    assert not {"odd_part_nonlinear", "pair_mixes_runs"} & set(res.data["flags"])
    assert _cap(res, "carrier_concentration")["applicable"] is True


def test_metal_single_pair_publishes_as_before_with_linearity_untested(tmp_path):
    res, pts = _run(tmp_path, "metal_single_pair")
    assert pts and all(p["carrier_n"] is not None for p in pts)
    assert all(p["odd_linearity"] == "untested" for p in pts)
    assert all(p["R_H"] == pytest.approx(mk.R_H_METAL, rel=1e-9) for p in pts)
    lin = _cap(res, "odd_part_linearity")
    assert lin["applicable"] is False and "single" in lin["reason"]


# ---- (b) a ferromagnet: the odd part is not R0*B -----------------------------------

def test_ferromagnet_withholds_every_carrier_density(tmp_path):
    res, pts = _run(tmp_path, "ferro_multi")
    below = [p for p in pts if p["temperature"] < mk.TC]
    above = [p for p in pts if p["temperature"] >= mk.TC]
    assert below and above
    for p in below:
        assert p["odd_linearity"] == "nonlinear"
        assert "odd_part_nonlinear" in p["derived_flags"]
    for p in above:
        # linear in B above TC, but the slope is R0/d + A*chi(T): one anomalous temperature
        # in the file is enough to say the coefficient is not R0 -- gate, don't guess
        assert p["odd_linearity"] == "linear"
        assert "odd_part_nonlinear_in_file" in p["derived_flags"]
    for p in pts:
        assert p["carrier_n"] is None and p["carrier_type"] is None and p["mobility"] is None
        assert p["carrier_sign_confidence"] is None
        assert p["withheld"] and p["withheld"]["carrier_n"] is not None   # inspectable
        assert p["R_H"] is not None                                       # the fit stays
    assert "odd_part_nonlinear" in res.data["flags"]
    cap = _cap(res, "carrier_concentration")
    assert cap["applicable"] is False
    assert "not linear in B" in cap["reason"]
    ahe = _cap(res, "anomalous_hall")
    assert ahe["applicable"] is False and "M(" in ahe["reason"]
    assert any("not linear in B" in w for w in res.warnings)


def test_ferromagnet_still_publishes_the_antisymmetric_rho_xy(tmp_path):
    res, pts = _run(tmp_path, "ferro_multi")
    d = mk.THICKNESS_M
    for p in pts[::7]:
        T = p["temperature"]
        assert p["odd_fields_T"] == pytest.approx([0.2, 1.5, 5.0])
        want = [(mk.rxy_ferro(T, B) - mk.rxy_ferro(T, -B)) / 2 * d for B in (0.2, 1.5, 5.0)]
        assert p["rho_xy_odd_ohm_m"] == pytest.approx(want, rel=1e-6)
        assert p["odd_slopes_ohm_per_T"] == pytest.approx(
            [w / d / B for w, B in zip(want, (0.2, 1.5, 5.0))], rel=1e-6)
    spread = [p["odd_slope_rel_spread"] for p in pts if p["temperature"] < mk.TC]
    assert min(spread) > 0.2


def test_pointwise_linearity_opt_in_publishes_only_the_linear_temperatures(tmp_path):
    res, pts = _run(tmp_path, "ferro_multi", tdep_pointwise_linearity=True)
    for p in pts:
        if p["temperature"] < mk.TC:
            assert p["carrier_n"] is None and "odd_part_nonlinear" in p["derived_flags"]
        else:
            assert p["carrier_n"] is not None
            assert "odd_part_nonlinear_in_file" not in p["derived_flags"]


def test_single_field_ferromagnet_reports_linearity_untested(tmp_path):
    """One |B| cannot test linearity. With nothing in the file showing a non-linear odd part
    the point says so (odd_linearity = untested); the strict knob withholds it."""
    res, pts = _run(tmp_path, "ferro_single_pair")
    assert pts and all(p["odd_linearity"] == "untested" for p in pts)
    res, pts = _run(tmp_path, "ferro_single_pair", tdep_require_linearity=True)
    for p in pts:
        assert p["carrier_n"] is None
        assert "odd_linearity_untested" in p["derived_flags"]
    assert _cap(res, "carrier_concentration")["applicable"] is False


# ---- (c) +-B pairs that mix runs ------------------------------------------------------

def test_pair_mixing_warming_and_cooling_is_withheld(tmp_path):
    res, pts = _run(tmp_path, "metal_mixed_direction")
    assert pts
    for p in pts:
        assert "pair_mixes_direction" in p["pair_flags"]
        assert "pair_mixes_runs" in p["derived_flags"]
        assert p["carrier_n"] is None and p["withheld"]["carrier_n"] is not None
        chk = p["pair_checks"][0]
        assert chk["field_T"] == pytest.approx(1.0)
        assert chk["directions"] == [-1, 1]
        assert chk["time_separation_h"] > 0
    assert "pair_mixes_runs" in res.data["flags"]
    assert "pair" in _cap(res, "carrier_concentration")["reason"]


def test_pair_mixing_opt_in_publishes_but_keeps_the_flags(tmp_path):
    res, pts = _run(tmp_path, "metal_mixed_direction", tdep_allow_mixed_pairs=True)
    for p in pts:
        assert p["carrier_n"] is not None
        assert "pair_mixes_direction" in p["pair_flags"]
        assert "pair_mixes_runs" not in p["derived_flags"]
    assert any("--allow-mixed-pairs" in w for w in res.warnings)


def test_pair_with_changed_excitation_is_withheld(tmp_path):
    res, pts = _run(tmp_path, "metal_mixed_excitation")
    assert pts
    for p in pts:
        assert "pair_excitation_differs" in p["pair_flags"]
        assert p["pair_checks"][0]["excitation_uA"] == pytest.approx([100.0, 1000.0])
        assert p["carrier_n"] is None and "pair_mixes_runs" in p["derived_flags"]


def test_field_curve_merging_two_runs_is_withheld(tmp_path):
    res, pts = _run(tmp_path, "metal_merged_runs")
    assert pts
    for p in pts:
        assert "field_curve_merges_runs" in p["pair_flags"]
        assert p["pair_checks"][0]["runs_pos"] == 2
        assert p["carrier_n"] is None


def test_cli_allow_mixed_pairs_flag(tmp_path, capsys):
    from cryosweep_cli.__main__ import main
    path = mk.metal_mixed_direction(tmp_path / "mixed.dat")
    main(["hall-tdep", str(path), "--hall-channel", "1", "--thickness", "0.05"])
    off = json.loads(capsys.readouterr().out)
    main(["hall-tdep", str(path), "--hall-channel", "1", "--thickness", "0.05",
          "--allow-mixed-pairs"])
    on = json.loads(capsys.readouterr().out)
    assert all(p["carrier_n"] is None for p in off["data"]["points"])
    assert all(p["carrier_n"] is not None for p in on["data"]["points"])
    assert on["provenance"]["config"]["hall"]["tdep_allow_mixed_pairs"] is True


# ---- export: the odd part is a measurement and gets its own CSV ---------------------

def test_export_writes_odd_part_csv(tmp_path):
    from cryosweep_core.io.export import export_result
    res, pts = _run(tmp_path, "ferro_multi")
    out = export_result(res, tmp_path / "fm", fmt="csv")
    # export contract 1: a value table opens with the '#' warning block when the run warned
    rows = list(csv.DictReader(ln for ln in open(out["odd_part"], encoding="utf-8")
                               if not ln.startswith("#")))
    assert len(rows) == 3 * len(pts)
    r0 = rows[0]
    assert float(r0["rho_xy_odd (Ohm*m)"]) == pytest.approx(pts[0]["rho_xy_odd_ohm_m"][0])
    assert r0["odd_linearity"] == "nonlinear"
    prow = next(csv.DictReader(
        line for line in open(out["points"], encoding="utf-8") if not line.startswith("#")))
    assert prow["odd_linearity"] == "nonlinear"
    assert "odd_part_nonlinear" in prow["derived_flags"]


# ---- the time-gap guard underneath (stack integration on stack/4) -----------------------
#
# Run detection here reads the temperature-swept segments of segment_sweeps, which since the
# time-gap guard (stack/2) never spans a pause longer than stability.max_gap_s. A ramp that
# pauses mid-way is therefore two segments: they cover different temperatures, so no
# temperature sees two runs of that field and nothing is withheld for it. Two separate runs
# of one field, by contrast, must still be recognised as two when a pause lies between them.

def _write_paused(path, ramps, pause_after, pause_s):
    """mk.write with a row-free pause of pause_s seconds after row index pause_after."""
    rows, t, i = [mk.COLUMNS], 0.0, 0
    for field_oe, temps, exc in ramps:
        for T in temps:
            r = mk.rxy_metal(float(T), field_oe / 10000.0)
            rows.append(f"{t:.1f},{T:.4f},{field_oe:.1f},{r:.12e},{r / mk.RATIO:.12e},"
                        f"{mk.STD_OHM_M:.6e},{exc:.4f}")
            t += 60.0 + (pause_s if i == pause_after else 0.0)
            i += 1
    path.write_text(mk.HEADER + "\n".join(rows) + "\n")
    return path


def _analyze_tdep(path, **hall):
    cfg = RunConfig(hall={"hall_channel": 1, "thickness_mm": mk.THICKNESS_M * 1e3, **hall})
    return HallTempDepAnalyzer().analyze(load_dat(str(path)), cfg)


def test_a_ramp_paused_past_the_gap_limit_is_not_a_merged_run(tmp_path):
    ramps = [mk.ramp(15000), mk.ramp(-15000), mk.ramp(50000), mk.ramp(-50000)]
    plain = mk.write(tmp_path / "plain.dat", ramps, mk.rxy_metal)
    paused = _write_paused(tmp_path / "paused.dat", ramps, pause_after=60, pause_s=7200.0)
    p0 = _analyze_tdep(plain).data["points"]
    p1 = _analyze_tdep(paused).data["points"]
    assert len(p1) >= len(p0) - 2              # the pause costs at most its edge rows
    for p in p1:
        assert p["R_H"] == pytest.approx(mk.R_H_METAL, rel=1e-9)
        assert p["carrier_n"] is not None, (p["temperature"], p["derived_flags"], p["pair_flags"])
        assert "field_curve_merges_runs" not in p["pair_flags"]


def test_two_runs_of_one_field_across_a_gap_are_still_two_runs(tmp_path):
    ramps = [mk.ramp(10000), mk.ramp(-10000), mk.ramp(10000)]
    n_first_two = 2 * len(ramps[0][1])
    path = _write_paused(tmp_path / "two_series.dat", ramps, pause_after=n_first_two - 1,
                         pause_s=12 * 3600.0)
    res = _analyze_tdep(path)
    covered = [p for p in res.data["points"] if p["carrier_n"] is None
               and "pair_mixes_runs" in p["derived_flags"]]
    assert covered, "a field measured in two runs must withhold n where both cover T"
    assert all("field_curve_merges_runs" in p["pair_flags"] for p in covered)
    assert "pair_mixes_runs" in res.data["flags"]