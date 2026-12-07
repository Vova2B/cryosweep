"""Curie-Weiss T_max ladder (vsm.cw_ladder_tmax_k).

The default Curie-Weiss window ladder raises T_min (T >= 25/50/100/150/200 K): it asks "does
theta move when the low-T rows are dropped?". A weak Curie tail -- a few % of free moments on
a diamagnetic background -- needs the opposite question: only LOW-T windows are meaningful
(above some tens of K the tail is buried in the temperature-independent background), so the
fit is judged on 3-30, 3-50, ... 3-200 K and the spread across those windows is the window
sensitivity. `vsm.cw_ladder_tmax_k = [30, 50, ...]` switches the ladder to upper cutoffs; None
(default) keeps the T_min ladder byte-for-byte.
"""
import csv
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from cryosweep_core.analyzers.mag import VSMAnalyzer
from cryosweep_core.config import RunConfig
from cryosweep_core.fitting.models import fit_cw_ladder
from cryosweep_core.io.export import export_result
from cryosweep_core.io.loader import load_dat

ROOT = pathlib.Path(__file__).parents[2]
TMAX = (30.0, 50.0, 100.0, 150.0, 200.0)


def _cw(theta=-2.0, C=0.05, tmin=3.0, tmax=300.0, n=200):
    T = np.linspace(tmin, tmax, n)
    return T, (T - theta) / C


def _write_dat(path, T, chi, H=1000.0, mass_mg=5.0, mol=200.0):
    mom = np.asarray(chi) * H * (mass_mg / 1000.0) / mol
    path.write_text(
        "[Header]\nTITLE,synthetic\nBYAPP,VSM,1.0,1.0\n"
        f"INFO,{mass_mg},MASS:Sample Mass (mg)\nINFO,{mol},MOLWGHT:Formula Weight (g/mole)\n"
        "[Data]\nTemperature (K),Magnetic Field (Oe),Moment (emu),M. Std. Err. (emu)\n"
        + "".join(f"{t:.6f},{H:.4f},{v:.10e},1e-9\n" for t, v in zip(T, mom)))


def _tail_dat(tmp_path):
    """Weak Curie tail on a diamagnetic background: chi = chi_dia + C/(T - theta) with the
    paramagnetic part ~ a few % of free spin-1/2 moments. 1/chi is linear only at low T."""
    T = np.linspace(3.0, 300.0, 200)
    chi = -2e-5 + 0.01 / (T + 1.0)       # chi stays > 0 up to 300 K, 1/chi bends
    p = tmp_path / "tail.dat"
    _write_dat(p, T, chi)
    return p


def _an(path, vsm):
    return VSMAnalyzer().analyze(load_dat(str(path)), RunConfig.load(vsm=vsm))


# ------------------------------------------------------------------ core ladder

def test_tmax_ladder_fits_windows_from_the_bottom_up():
    T, inv = _cw()
    _, ladder, spread, _ = fit_cw_ladder(T, inv, tmax_rungs=TMAX)
    assert [e["tmax_k"] for e in ladder] == list(TMAX)
    for e in ladder:
        assert e["tmin_k"] == pytest.approx(3.0)            # lower edge stays the data's
        assert e["n_points"] >= 10
    assert spread is not None


def test_tmax_ladder_rungs_are_nested_and_skip_the_top_and_slivers():
    T, inv = _cw(tmax=120.0)
    _, ladder, _, _ = fit_cw_ladder(T, inv, tmax_rungs=(10.0, 30.0, 50.0, 100.0, 150.0))
    # 10 K: a 3-10 K sliver (< 20 K wide); 150 K: at/above the data top = the primary itself
    assert [e["tmax_k"] for e in ladder] == [30.0, 50.0, 100.0]


def test_tmax_ladder_one_rung_already_gives_a_spread():
    """The primary is a different (wider) window, so primary + one rung = two fits."""
    T, inv = _cw(tmax=45.0)
    _, ladder, spread, _ = fit_cw_ladder(T, inv, tmax_rungs=TMAX)
    assert [e["tmax_k"] for e in ladder] == [30.0]
    assert spread is not None


def test_default_ladder_is_unchanged():
    T, inv = _cw()
    inv = inv * (1 + 0.01 * np.sin(T / 7.0))
    a = fit_cw_ladder(T, inv)
    b = fit_cw_ladder(T, inv, tmax_rungs=None)
    assert a[1] == b[1] and a[2] == b[2] and a[0].quality_flags == b[0].quality_flags
    assert all("tmax_k" not in e for e in a[1])


# ------------------------------------------------------------------ analyzer

def test_tmax_ladder_runs_inside_a_low_t_window_where_the_tmin_ladder_cannot(tmp_path):
    p = _tail_dat(tmp_path)
    tmin_only = _an(p, {"cw_fit_min_k": 3.0, "cw_fit_max_k": 30.0}).data
    assert not tmin_only["cw_ladder"] and tmin_only["theta_spread_k"] is None
    d = _an(p, {"cw_fit_max_k": 200.0, "cw_ladder_tmax_k": list(TMAX)}).data
    assert [e["tmax_k"] for e in d["cw_ladder"]] == [30.0, 50.0, 100.0, 150.0]  # 200 = primary
    assert d["theta_spread_k"] is not None
    # the background bends 1/chi: theta moves a lot between 3-30 K and 3-200 K windows
    assert d["theta_spread_k"] > 3 * d["fit"]["sigma"]["theta"]
    assert "window_sensitive" in d["fit"]["quality_flags"]


def test_invalid_tmax_rungs_are_ignored_with_a_warning(tmp_path):
    p = _tail_dat(tmp_path)
    for bad in ([30.0, float("nan")], [-5.0, 30.0], []):
        r = _an(p, {"cw_ladder_tmax_k": bad})
        assert any("cw_ladder_tmax_k" in w for w in r.warnings), bad
        assert all("tmax_k" not in e for e in r.data["cw_ladder"] or [])


def test_tmax_key_is_in_the_config_schema():
    props = RunConfig.model_json_schema()["$defs"]["VSMCfg"]["properties"]
    assert "cw_ladder_tmax_k" in props
    assert RunConfig().vsm.cw_ladder_tmax_k is None


# ------------------------------------------------------------------ export

def _rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.reader(ln for ln in f if not ln.startswith("#")))


def test_fit_params_names_the_tmax_rungs(tmp_path):
    r = _an(_tail_dat(tmp_path), {"cw_ladder_tmax_k": list(TMAX)})
    out = export_result(r, str(tmp_path / "e"))
    rows = _rows(out["fit_params"])
    assert rows[0][-1] == "rung_tmax_k"
    i = rows[0].index("rung_tmax_k")
    tagged = [x for x in rows[1:] if x[0].startswith("theta(T<=")]
    assert [float(x[i]) for x in tagged] == [e["tmax_k"] for e in r.data["cw_ladder"]]
    meta = json.loads(pathlib.Path(out["meta"]).read_text(encoding="utf-8"))
    assert meta["columns"]["fit_params"]["rung_tmax_k"]["unit"] == "K"


def test_fit_params_layout_unchanged_without_tmax(tmp_path):
    r = _an(_tail_dat(tmp_path), {})
    rows = _rows(export_result(r, str(tmp_path / "e"))["fit_params"])
    assert "rung_tmax_k" not in rows[0]
    assert not [x for x in rows if x[0].startswith("theta(T<=")]


# ------------------------------------------------------------------ CLI

def _cli(*args):
    out = subprocess.run([sys.executable, "-m", "cryosweep_cli", *args], cwd=ROOT,
                         capture_output=True, text=True, encoding="utf-8")
    return json.loads(out.stdout)


def test_cli_flag_and_config_reach_the_ladder(tmp_path):
    p = _tail_dat(tmp_path)
    j = _cli("analyze", str(p), "--cw-ladder-tmax", "30,50,100")
    assert [e["tmax_k"] for e in j["data"]["cw_ladder"]] == [30.0, 50.0, 100.0]
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"vsm": {"cw_ladder_tmax_k": [30, 50]}}))
    j = _cli("analyze", str(p), "--config", str(cfg))
    assert [e["tmax_k"] for e in j["data"]["cw_ladder"]] == [30.0, 50.0]
    j = _cli("plot", str(p), "--plot-kind", "inverse_chi", "--out", str(tmp_path / "f.png"),
             "--cw-ladder-tmax", "30,50")
    assert [e["tmax_k"] for e in j["data"]["cw_ladder"]] == [30.0, 50.0]


def test_report_names_the_upper_edge(tmp_path):
    from cryosweep_core.reports import build_report
    r = _an(_tail_dat(tmp_path), {"cw_ladder_tmax_k": list(TMAX)})
    md = build_report(r)["markdown"]
    assert "| T_min (K) | T_max (K) |" in md


def test_rungs_with_nonpositive_C_are_listed_but_not_in_the_spread():
    """A rung whose own Curie-Weiss line has C <= 0 is not a Curie-Weiss measurement: its
    theta is kept in the ladder, flagged, and excluded from the spread (the resistivity
    precedent for bound-pinned rungs). Diamagnetism-dominated wide windows produce these."""
    T = np.linspace(3.0, 300.0, 200)
    # 1/chi FALLS below 60 K (no Curie-Weiss regime there), rises above it
    inv = np.where(T < 60.0, 80.0 - 0.5 * T, 50.0 + 0.3 * (T - 60.0))
    prim, ladder, spread, _ = fit_cw_ladder(T, inv, tmax_rungs=(30.0, 50.0, 150.0, 250.0))
    bad = [e for e in ladder if e.get("c_nonpositive")]
    good = [e for e in ladder if not e.get("c_nonpositive")]
    assert bad and good
    assert all(e["mu_eff"] is None for e in bad)
    thetas = [e["theta_k"] for e in good]
    if prim.params["C"] > 0:
        thetas.append(prim.params["theta"])
    expect = max(thetas) - min(thetas) if len(thetas) >= 2 else None
    assert spread == (pytest.approx(expect) if expect is not None else None)


def test_default_ladder_marks_nonpositive_C_rungs_too():
    T = np.linspace(2.0, 300.0, 150)
    inv = np.where(T < 60.0, 50.0 - 0.5 * T, 20.0 + 0.01 * T)
    _, ladder, _, _ = fit_cw_ladder(T, inv)
    for e in ladder:
        assert ("c_nonpositive" in e) == (e["mu_eff"] is None)


def test_fit_params_flags_a_nonpositive_C_rung(tmp_path):
    T = np.linspace(3.0, 300.0, 200)
    p = tmp_path / "turn.dat"
    _write_dat(p, T, 1.0 / np.where(T < 60.0, 80.0 - 0.5 * T, 50.0 + 0.3 * (T - 60.0)))
    r = _an(p, {"cw_ladder_tmax_k": [30.0, 50.0, 150.0, 250.0]})
    rows = _rows(export_result(r, str(tmp_path / "e"))["fit_params"])
    i = rows[0].index("flags")
    assert [x[i] for x in rows if x[0] == "theta(T<=30K)"] == ["C_nonpositive"]
