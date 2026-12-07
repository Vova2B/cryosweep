"""Export of an M(H)-only VSM file (field-sweep loops, no M(T) ramp).

The analyzer returns data.fit = None and the measurement lives entirely in data.loops. Export
used to crash on fit.get(...) after writing a points.csv with no rows — the loops, which ARE
the measurement, reached no exported file at all.
"""
import csv
import json
import pathlib
import subprocess
import sys

import pytest

from cryosweep_core.analyzers.mag import VSMAnalyzer
from cryosweep_core.config import RunConfig
from cryosweep_core.io.export import export_result
from cryosweep_core.io.loader import load_dat

import csv as _csvmod

# 0.8.0 export contract: value-bearing CSVs of a run with warnings open with a '#' block
# (python's csv module has no comment support), and that block is UTF-8.
def _nc(f):
    if hasattr(f, "name") and isinstance(getattr(f, "name"), str):
        f = open(f.name, newline="", encoding="utf-8")
    return (ln for ln in f if not ln.startswith("#"))


def _DR(f, *a, **k):
    return _csvmod.DictReader(_nc(f), *a, **k)


def _R(f, *a, **k):
    return _csvmod.reader(_nc(f), *a, **k)


ROOT = pathlib.Path(__file__).resolve().parents[2]
FIX = pathlib.Path(__file__).parent / "fixtures" / "vsm_mh_only_synth.dat"
LOOP_COLS = ["loop_index", "temperature (K)", "field (Oe)", "moment_per_fu (mu_B/f.u.)"]


@pytest.fixture
def mh_result():
    res = VSMAnalyzer().analyze(load_dat(FIX), RunConfig.load())
    assert res.status == "ok" and res.data["fit"] is None and len(res.data["loops"]) == 4
    return res


def test_fixture_is_regenerable_byte_for_byte(tmp_path):
    sys.path.insert(0, str(FIX.parent))
    import make_vsm
    p = tmp_path / FIX.name
    make_vsm.write_vsm_mh_only(p)
    assert p.read_bytes() == FIX.read_bytes()


def test_mh_only_export_does_not_crash_and_writes_loop_points(tmp_path, mh_result):
    out = export_result(mh_result, tmp_path / "mh", fmt="csv")
    rows = list(_DR(pathlib.Path(out["points"]).open()))
    assert rows, "points.csv must carry the loop points, not be empty"
    assert list(rows[0]) == LOOP_COLS
    loops = mh_result.data["loops"]
    assert len(rows) == sum(L["n_points"] for L in loops)
    # every loop round-trips in row order, tagged with its index and setpoint
    for i, L in enumerate(loops):
        mine = [r for r in rows if int(r["loop_index"]) == i]
        assert [float(r["field (Oe)"]) for r in mine] == pytest.approx(L["field_oe"])
        assert [float(r["moment_per_fu (mu_B/f.u.)"]) for r in mine] == pytest.approx(L["moment"])
        assert {float(r["temperature (K)"]) for r in mine} == {L["temperature"]}


def test_mh_only_fit_tables_say_no_fit_rather_than_invent_one(tmp_path, mh_result):
    out = export_result(mh_result, tmp_path / "mh", fmt="csv")
    fitp = list(_R(pathlib.Path(out["fit_params"]).open()))
    assert fitp == [["param", "value", "sigma", "unit"]]          # header only: no fit ran
    derived = list(_R(pathlib.Path(out["derived"]).open()))
    assert derived == [["quantity", "value", "sigma", "unit", "model"]]
    meta = json.loads(pathlib.Path(out["meta"]).read_text())
    assert meta["units"] == {"temperature": "K", "field": "Oe",
                             "moment_per_fu": "mu_B/f.u."}


def test_mh_only_export_json_points(tmp_path, mh_result):
    out = export_result(mh_result, tmp_path / "mh", fmt="json")
    rows = json.loads(pathlib.Path(out["points"]).read_text())
    assert len(rows) == sum(L["n_points"] for L in mh_result.data["loops"])
    assert list(rows[0]) == LOOP_COLS


def test_cli_export_mh_only_exits_zero(tmp_path):
    r = subprocess.run([sys.executable, "-m", "cryosweep_cli", "export", str(FIX),
                        "--out", str(tmp_path / "out")], capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["data"]["exported"]["points"]
    assert len((tmp_path / "out.points.csv").read_text().splitlines()) > 1
