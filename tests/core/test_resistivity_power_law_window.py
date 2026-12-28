"""User window for the rho(T) power-law fit (figure request 1c, 0.8.0).

`resistivity.power_law_fit_min_k` / `power_law_fit_max_k` (CLI `--rho-fit-tmin/--rho-fit-tmax`)
bound the points the power law rho = rho0 + A*T^n, its cutoff ladder and the other low-T fits
are judged on. None (the default) keeps the automatic window (T <= 30 K, above a detected
resistive transition) unchanged. The oracle: a synthetic Fermi-liquid metal (n = 2) with a
step artefact below 8 K. In the automatic window the step drives the exponent; a user window
above the step recovers n = 2, and the ladder rungs stay inside it.
"""
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from cryosweep_core.analyzers.resistivity import ResistivityAnalyzer
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat

ROOT = pathlib.Path(__file__).resolve().parents[2]

_HEADER = (
    "[Header]\n"
    "TITLE,rho_window_synth\n"
    "BYAPP, Resistivity, 2.0, 1.0\n"
    "INFO, , Sample1 Name\n"
    "INFO, 1, Sample1 Cross Section\n"
    "INFO, 1, Sample1 Length\n"
    "[Data]\n"
)
_COLS = ("Comment,Time Stamp (sec),Status (code),Temperature (K),Magnetic Field (Oe),"
         "Sample Position (degrees),Bridge 1 Resistivity (Ohm-m),Number of Readings,"
         "Bridge 1 Resistance (Ohms)\n")

RHO0, A, N = 1.0e-5, 2.0e-8, 2.0          # Ohm*cm; rho = rho0 + A*T^2
STEP_T, STEP = 8.0, 0.4e-5                # artefact: +4e-6 Ohm*cm below 8 K


def _write(path, step=True):
    """300 -> 2 K zero-field ramp, 1 K steps below 40 K, then coarser."""
    T = np.concatenate([np.arange(300.0, 40.0, -2.0), np.arange(40.0, 1.99, -0.5)])
    rho = RHO0 + A * T ** N
    if step:
        rho = rho + np.where(T < STEP_T, STEP, 0.0)
    rows = [f",{i * 10},,{t:.6f},0.0000,90.0,{r / 100.0:.10e},25,{r / 100.0:.10e}"
            for i, (t, r) in enumerate(zip(T, rho))]
    path.write_text(_HEADER + _COLS + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def _bridge(path, **res):
    r = ResistivityAnalyzer().analyze(load_dat(str(path)), RunConfig(resistivity=res))
    return r, r.data["bridges"][0]


def test_auto_window_is_unchanged_when_no_bound_is_set(tmp_path):
    p = _write(tmp_path / "w.dat")
    _r0, b0 = _bridge(p)
    _r1, b1 = _bridge(p, power_law_fit_min_k=None, power_law_fit_max_k=None)
    assert b0["power_law"] == b1["power_law"]
    assert b0["power_law_ladder"] == b1["power_law_ladder"]
    assert b0["power_law"]["fit_range"][1] <= 30.0


def test_step_below_the_window_no_longer_drives_the_fit(tmp_path):
    p = _write(tmp_path / "w.dat")
    _r, auto = _bridge(p)
    n_auto = (auto["power_law"]["params"] or {}).get("n")
    # the artefact drives the auto fit away from n = 2 (or declines it)
    assert n_auto is None or abs(n_auto - N) > 0.2, n_auto
    _r, user = _bridge(p, power_law_fit_min_k=10.0, power_law_fit_max_k=30.0)
    pl = user["power_law"]
    assert pl["params"]["n"] == pytest.approx(N, abs=0.02)
    assert pl["fit_range"][0] >= 10.0 and pl["fit_range"][1] <= 30.0
    # the ladder runs inside the user window: every rung's points lie in [10, 30] K
    rungs = user["power_law_ladder"]
    assert rungs and all(10.0 < r["cutoff_k"] <= 30.0 + 1e-9 for r in rungs), rungs
    for r in rungs:
        if r["n"] is not None:
            assert r["n"] == pytest.approx(N, abs=0.05)


def test_only_the_lower_bound_keeps_the_automatic_top(tmp_path):
    p = _write(tmp_path / "w.dat")
    _r, b = _bridge(p, power_law_fit_min_k=10.0)
    assert b["power_law"]["params"]["n"] == pytest.approx(N, abs=0.02)
    assert b["power_law"]["fit_range"][1] <= 30.0


def test_a_window_above_30_k_is_honoured(tmp_path):
    p = _write(tmp_path / "w.dat", step=False)
    _r, b = _bridge(p, power_law_fit_min_k=20.0, power_law_fit_max_k=60.0)
    assert b["power_law"]["fit_range"][1] > 30.0
    assert b["power_law"]["params"]["n"] == pytest.approx(N, abs=0.02)


def test_invalid_window_is_ignored_with_a_warning(tmp_path):
    p = _write(tmp_path / "w.dat")
    r0, b0 = _bridge(p)
    r, b = _bridge(p, power_law_fit_min_k=30.0, power_law_fit_max_k=10.0)
    assert b["power_law"] == b0["power_law"]
    assert any("resistivity.power_law_fit_min_k" in w for w in r.warnings), r.warnings


def test_too_narrow_window_declines_with_a_warning_naming_the_key(tmp_path):
    p = _write(tmp_path / "w.dat")
    r, b = _bridge(p, power_law_fit_min_k=20.0, power_law_fit_max_k=20.6)
    assert b["power_law"] is None
    assert any("power_law_fit_min_k" in w for w in r.warnings), r.warnings


def _cli(*args):
    out = subprocess.run([sys.executable, "-m", "cryosweep_cli", *args], cwd=ROOT,
                         capture_output=True, text=True, encoding="utf-8")
    return json.loads(out.stdout)


def test_cli_flags_reach_analyze_and_plot(tmp_path):
    p = _write(tmp_path / "w.dat")
    env = _cli("analyze", str(p), "--rho-fit-tmin", "10", "--rho-fit-tmax", "30")
    pl = env["data"]["bridges"][0]["power_law"]
    assert pl["params"]["n"] == pytest.approx(N, abs=0.02)
    assert env["provenance"]["config"]["resistivity"]["power_law_fit_min_k"] == 10.0
    penv = _cli("plot", str(p), "--rho-fit-tmin", "10", "--rho-fit-tmax", "30",
                "--plot-kind", "resistivity_rho_t", "--out", str(tmp_path / "pl"))
    assert penv["status"] != "error", penv
    assert penv["provenance"]["config"]["resistivity"]["power_law_fit_max_k"] == 30.0
