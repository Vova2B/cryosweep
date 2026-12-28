"""Heat-capacity low-T fit-window ladder (2026-11-14 review D3b).

The low-T fit (gamma, beta -> theta_D from Cp/T = gamma + beta*T^2) is re-run with the
window's upper edge lowered rung by rung. The max-min spread over resolved rungs is published
NEXT TO sigma_stat, never as sigma, and `<param>_window_sensitive` fires when it exceeds
3 x the largest rung sigma; only when that sigma is degenerate does the threshold become
max(3 sigma, 5 % of the full-window value) (owner decision 2026-12-03; Hall/AHE keep the max).
"""
import numpy as np
import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.fitting.heat_capacity import fit_lowt_ladder
from cryosweep_core.io.loader import load_dat
from cryosweep_core.registry import build_default_registry
from cryosweep_core.reports import build_report
from tests.core.fixtures.make_hc import BETA, GAMMA, write_hc_lowt

_T = np.arange(2.0, 10.0 + 1e-9, 0.25)


def _cp(t5=0.0, nuclear=0.0, noise=0.0):
    cp = GAMMA * _T + BETA * _T**3 + t5 * _T**5 + nuclear / _T**2
    if noise:
        cp = cp * (1.0 + noise * np.random.default_rng(11).standard_normal(_T.size))
    return cp


def _analyze(tmp_path, **kw):
    p = write_hc_lowt(tmp_path / "hc_lowt.dat", **kw)
    return analyze_file(load_dat(str(p)), RunConfig.load(), build_default_registry())


# --- fitting layer ---------------------------------------------------------------------
def test_clean_debye_ladder_is_stable():
    lad = fit_lowt_ladder(_T, _cp(noise=0.002), "debye_t3", n_atoms=3)
    assert len(lad["rungs"]) >= 3
    assert lad["rungs"][0]["t_max_k"] == pytest.approx(10.0)       # rung 0 IS the published window
    assert lad["gamma_spread"] is not None and lad["theta_D_spread_k"] is not None
    assert not [f for f in lad["flags"] if f.endswith("window_sensitive")]
    assert "lowt_ladder_incomplete" not in lad["flags"]


def test_exact_data_does_not_trip_on_float_noise():
    lad = fit_lowt_ladder(_T, _cp(), "debye_t3", n_atoms=3)
    assert lad["theta_D_spread_k"] < 1e-6
    assert not [f for f in lad["flags"] if f.endswith("window_sensitive")]


def test_t5_term_makes_theta_d_window_sensitive():
    lad = fit_lowt_ladder(_T, _cp(t5=2e-6, noise=0.002), "debye_t3", n_atoms=3)
    assert "theta_D_window_sensitive" in lad["flags"]
    sig = max(r["sigma_theta_D_k"] for r in lad["rungs"] if r["theta_D_k"] is not None)
    assert lad["theta_D_spread_k"] > 3 * sig


def test_nuclear_tail_makes_gamma_window_sensitive():
    lad = fit_lowt_ladder(_T, _cp(nuclear=0.04, noise=0.002), "debye_t3", n_atoms=3)
    assert "gamma_window_sensitive" in lad["flags"]


def test_too_few_points_is_incomplete_not_zero_spread():
    T = _T[:6]
    lad = fit_lowt_ladder(T, GAMMA * T + BETA * T**3, "debye_t3", n_atoms=3)
    assert lad["gamma_spread"] is None and lad["theta_D_spread_k"] is None
    assert "lowt_ladder_incomplete" in lad["flags"]


def test_spin_fluctuation_model_has_no_theta_d_spread():
    lad = fit_lowt_ladder(_T, _cp(noise=0.002), "spin_fluct_weak", n_atoms=3)
    assert lad["theta_D_spread_k"] is None
    assert all(r["theta_D_k"] is None for r in lad["rungs"])


# --- analyzer / report ------------------------------------------------------------------
def test_analyzer_publishes_ladder_beside_sigma_on_clean_data(tmp_path):
    res = _analyze(tmp_path, noise=0.002)
    d = res.data
    assert d["lowt_ladder"] and d["gamma_spread"] is not None
    assert d["theta_D_spread_k"] is not None
    assert d["fit"]["sigma"]["theta_D"] > 0                       # sigma untouched, separate key
    assert not [f for f in d["fit"]["quality_flags"] if f.endswith("window_sensitive")]
    assert res.status == "ok"


def test_analyzer_flags_t5_case_and_warns(tmp_path):
    res = _analyze(tmp_path, t5=2e-6, noise=0.002)
    d = res.data
    assert "theta_D_window_sensitive" in d["fit"]["quality_flags"]
    w = [x for x in res.warnings if "window" in x and "θ_D" in x]
    assert w and "not an error bar" in w[0]
    # the published value is still the full-window fit, unchanged by the ladder
    assert d["fit"]["params"]["theta_D"] == pytest.approx(d["lowt_ladder"][0]["theta_D_k"])


def test_report_quotes_spread_next_to_sigma(tmp_path):
    md = build_report(_analyze(tmp_path, t5=2e-6, noise=0.002))["markdown"]
    assert "window spread" in md and "not an error bar" in md
    assert "theta_D_window_sensitive" in md


def _annotation_text(res):
    import matplotlib; matplotlib.use("Agg")
    from cryosweep_core.plotting.render import ANNOTATION_GID, render_kind
    fig = render_kind([res], "cp_over_t")
    return "\n".join(t.get_text() for t in fig.findobj(lambda a: a.get_gid() == ANNOTATION_GID)
                     if hasattr(t, "get_text"))


def test_figure_states_window_sensitivity_only_when_flagged(tmp_path):
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    assert "WINDOW-SENSITIVE" not in _annotation_text(_analyze(tmp_path / "a", noise=0.002))
    txt = _annotation_text(_analyze(tmp_path / "b", t5=2e-6, noise=0.002))
    # O7F: the value is quoted with its σ AND its window spread, side by side, never merged
    flat = " ".join(txt.split())
    assert "WINDOW-SENSITIVE" in txt and "θ_D = " in flat and "(window spread" in flat
    assert "±" in flat


# --- export (docs/export-contract.md) ------------------------------------------------------
def _read_csv(p):
    import csv
    lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if not ln.startswith("#")]
    return list(csv.DictReader(lines))


def test_export_writes_hc_ladder_sibling_with_units_and_meta_columns(tmp_path):
    import json
    from cryosweep_core.io.export import export_result
    res = _analyze(tmp_path, t5=2e-6, noise=0.002)
    out = export_result(res, tmp_path / "run")
    p = tmp_path / "run.hc_ladder.csv"
    assert out["hc_ladder"] == str(p)
    text = p.read_text(encoding="utf-8")
    assert text.startswith("# cryosweep: this file has a comment header")   # run warned
    rows = _read_csv(p)
    assert list(rows[0]) == ["model", "t_max (K)", "t_min (K)", "n_points",
                             "gamma (J/(mol*K^2))", "gamma_sigma (J/(mol*K^2))",
                             "beta (J/(mol*K^4))", "beta_sigma (J/(mol*K^4))",
                             "theta_D (K)", "theta_D_sigma (K)", "r2", "declined"]
    assert len(rows) == len(res.data["lowt_ladder"])
    assert float(rows[0]["theta_D (K)"]) == pytest.approx(res.data["lowt_ladder"][0]["theta_D_k"])
    meta = json.loads((tmp_path / "run.meta.json").read_text(encoding="utf-8"))
    cols = meta["columns"]["hc_ladder"]
    assert cols["theta_D (K)"]["unit"] == "K"
    assert cols["theta_D (K)"]["json_key"] == "lowt_ladder[].theta_D_k"
    assert meta["files"]["hc_ladder"] == "run.hc_ladder.csv"


def test_export_declined_rung_value_is_a_blank_cell(tmp_path):
    from cryosweep_core.io.export import export_result
    res = _analyze(tmp_path, noise=0.002)
    res.data["lowt_ladder"][1]["gamma"] = None             # as the decline rule leaves it
    res.data["lowt_ladder"][1]["sigma_gamma"] = None
    res.data["lowt_ladder"][1]["declined"] = ["gamma"]
    export_result(res, tmp_path / "run")
    rows = _read_csv(tmp_path / "run.hc_ladder.csv")
    assert rows[1]["gamma (J/(mol*K^2))"] == "" and rows[1]["declined"] == "gamma"


def test_no_ladder_no_sibling(tmp_path):
    from cryosweep_core.io.export import export_result
    res = _analyze(tmp_path, noise=0.002)
    res.data["lowt_ladder"] = None
    out = export_result(res, tmp_path / "run")
    assert "hc_ladder" not in out and not (tmp_path / "run.hc_ladder.csv").exists()


# --- O8H (owner decision 2026-12-03): 3 sigma alone when sigma is reliable ---------------
# The 5 % floor used to sit under the 3-sigma test unconditionally, so a theta_D that moved
# ~14 sigma across the ladder but under 5 % went unflagged. The floor now applies only when
# sigma is degenerate (the Hall rule, analyzers/hall.py degenerate_residual_sigma).
def test_many_sigma_shift_under_five_percent_is_flagged():
    lad = fit_lowt_ladder(_T, _cp(t5=2e-7, noise=2e-4), "debye_t3", n_atoms=3)
    good = [r for r in lad["rungs"] if r["theta_D_k"] is not None]
    sig = max(r["sigma_theta_D_k"] for r in good)
    assert lad["theta_D_spread_k"] > 10 * sig                         # far outside sigma ...
    assert lad["theta_D_spread_k"] < 0.05 * abs(good[0]["theta_D_k"])  # ... but under 5 %
    assert "theta_D_window_sensitive" in lad["flags"]
    assert "gamma_window_sensitive" in lad["flags"]                  # gamma: ~5 sigma, ~2.5 %


def _fake_lowt(theta_of_tmax, sigma=0.0):
    """Stand-in for fit_lowt_models: theta_D as a function of the window top, every sigma
    a fixed fraction `sigma` of its value -- 0.0 is the degenerate case a real fit gives only
    on exact data (see test_exact_data_does_not_trip_on_float_noise)."""
    def fake(T, cp, n_atoms=1.0, **kw):
        th = float(theta_of_tmax(float(np.max(T))))
        return {"fits": [{"key": "debye_t3", "ok": True, "declined": [], "r2": 1.0,
                          "params": {"gamma": GAMMA, "beta": BETA, "theta_D": th},
                          "sigma": {"gamma": sigma * GAMMA, "beta": sigma * BETA,
                                    "theta_D": sigma * th}}]}
    return fake


def test_degenerate_sigma_keeps_floor_under_five_percent(monkeypatch):
    import cryosweep_core.fitting.heat_capacity as hc
    monkeypatch.setattr(hc, "fit_lowt_models", _fake_lowt(lambda t: 300.0 * (1 + 0.003 * (10 - t))))
    lad = hc.fit_lowt_ladder(_T, _cp(), "debye_t3", n_atoms=3)
    assert 0 < lad["theta_D_spread_k"] < 0.05 * 300.0       # spread >> 3*0, but under the floor
    assert "theta_D_window_sensitive" not in lad["flags"]


def test_degenerate_sigma_above_five_percent_is_flagged(monkeypatch):
    import cryosweep_core.fitting.heat_capacity as hc
    monkeypatch.setattr(hc, "fit_lowt_models", _fake_lowt(lambda t: 300.0 * (1 + 0.02 * (10 - t))))
    lad = hc.fit_lowt_ladder(_T, _cp(), "debye_t3", n_atoms=3)
    assert lad["theta_D_spread_k"] > 0.05 * 300.0
    assert "theta_D_window_sensitive" in lad["flags"]


def test_reliable_sigma_spread_under_three_sigma_not_flagged(monkeypatch):
    import cryosweep_core.fitting.heat_capacity as hc
    # spread ~0.9 % of theta_D against sigma 1 % on each rung: < 3 sigma, so quiet
    monkeypatch.setattr(hc, "fit_lowt_models",
                        _fake_lowt(lambda t: 300.0 * (1 + 0.002 * (10 - t)), sigma=0.01))
    lad = hc.fit_lowt_ladder(_T, _cp(), "debye_t3", n_atoms=3)
    assert "theta_D_window_sensitive" not in lad["flags"]


# --- O8H follow-up: the verdict text quotes the sigma the threshold actually uses ---------
# The flag tests 3 x sigma_max (largest resolved-rung sigma); a warning that quoted rung 0's
# sigma left the reader unable to reproduce the verdict.
def _sig_max(rungs, key, skey):
    return max(abs(r[skey]) for r in rungs if r[key] is not None and r[skey] is not None)


def test_ladder_verdict_carries_the_threshold_sigma():
    lad = fit_lowt_ladder(_T, _cp(nuclear=0.04, noise=0.002), "debye_t3", n_atoms=3)
    v = lad["verdicts"]["theta_D_k"]
    assert v["sigma_max"] == _sig_max(lad["rungs"], "theta_D_k", "sigma_theta_D_k")
    assert v["degenerate"] is False and v["threshold"] == pytest.approx(3 * v["sigma_max"])
    assert v["flagged"] is ("theta_D_window_sensitive" in lad["flags"])
    assert v["sigma_max"] > 2 * lad["rungs"][0]["sigma_theta_D_k"]  # rung 0 is not sigma_max here


def test_verdict_phrase_quotes_sigma_max_and_its_multiple():
    from cryosweep_core.fitting.heat_capacity import lowt_verdict_phrase
    v = {"spread": 1.2, "sigma_max": 0.2, "value0": 50.0, "degenerate": False,
         "threshold": 0.6, "flagged": True}
    s = lowt_verdict_phrase(v, "K", "%.3g")
    assert "spread 1.2 K = 6.0 σ_max" in s and "σ_max = 0.2 K" in s and "largest" in s


def test_verdict_phrase_degenerate_names_the_floor():
    from cryosweep_core.fitting.heat_capacity import lowt_verdict_phrase
    v = {"spread": 3.0, "sigma_max": 0.0, "value0": 50.0, "degenerate": True,
         "threshold": 2.5, "flagged": True}
    s = lowt_verdict_phrase(v, "K", "%.3g")
    assert "6 % of the value" in s and "degenerate" in s and "5 % floor" in s
    assert "σ_max =" in s


def test_analyzer_warning_quotes_sigma_max(tmp_path):
    res = _analyze(tmp_path, nuclear=0.04, noise=0.002)
    d = res.data
    sm = _sig_max(d["lowt_ladder"], "theta_D_k", "sigma_theta_D_k")
    w = [x for x in res.warnings if "window" in x and "θ_D" in x][0]
    assert f"σ_max = {sm:.3g} K" in w
    import re
    n = re.search(r"= (\S+) σ_max", w).group(1)
    assert abs(float(n) - d["theta_D_spread_k"] / sm) < 0.051 and "." in n
    assert "not an error bar" in w


def test_report_quotes_sigma_max_next_to_fit_sigma(tmp_path):
    res = _analyze(tmp_path, nuclear=0.04, noise=0.002)
    sm = _sig_max(res.data["lowt_ladder"], "theta_D_k", "sigma_theta_D_k")
    md = build_report(res)["markdown"]
    assert f"σ_max = {sm:.3g} K" in md


# verify M2: the quoted multiple never prints equal to the threshold it is compared with
@pytest.mark.parametrize("ratio, shown", [(3.04, "3.04"), (2.96, "2.96"), (3.0004, "3.0004"),
                                          (5.43, "5.4"), (15.8, "15.8"), (3.96, "4.0")])
def test_verdict_multiple_never_rounds_to_the_threshold(ratio, shown):
    from cryosweep_core.fitting.heat_capacity import lowt_verdict_phrase
    v = {"spread": ratio * 0.5, "sigma_max": 0.5, "value0": 50.0, "degenerate": False,
         "threshold": 1.5, "flagged": ratio > 3}
    assert f"= {shown} σ_max" in lowt_verdict_phrase(v, "K", "%.3g")
