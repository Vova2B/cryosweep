"""D4 (2026-11-22): Cp/T draws ONE low-T fit by default -- the fit the analysis itself selected
(D4b, owner decision), so the line and the printed gamma/beta/theta_D are one fit. PlotSpec.cp_fits
"all" draws every fit (the pre-D4 figure), "none" none. The fit numbers in the JSON are
untouched. Synthetic data only."""
import pathlib
import subprocess
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting import render as R
from cryosweep_core.plotting.fitcolor import _is_fit
from cryosweep_core.plotting.render import render_kind
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.registry import build_default_registry

ROOT = pathlib.Path(__file__).resolve().parents[2]
EX = ROOT / "examples"


@pytest.fixture(scope="module")
def hc():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return analyze_file(load_dat(EX / "heat_capacity.dat"), RunConfig.load(),
                            build_default_registry())


def _fit_labels(fig):
    ax = fig.axes[0]
    return [ln.get_label() for ln in ax.lines if _is_fit(ln) and not ln.get_label().startswith("_")]


def _render(r, spec=None):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fig = render_kind(r, "cp_over_t", spec, GlobalStyle())
    return fig, [str(x.message) for x in w]


def _d(fits, model, T=None):
    T = np.linspace(2.0, 10.0, 30) if T is None else T
    x = T ** 2
    return {"t_squared": list(x), "cp_over_t": list(0.01 + 0.001 * x), "temperature": list(T),
            "lowt_fits": fits, "model": model, "fit": {"model": model}}


def _fit(key, declined=(), ok=True):
    return {"key": key, "label": key, "ok": ok, "r2": 0.99, "n_params": 2,
            "params": {"gamma": 0.01, "beta": 0.001, "delta": 0.0}, "fit_range": [2.0, 10.0],
            "declined": list(declined), "declined_reasons": {}}


def test_selected_is_the_analyzers_model_not_a_ranking():
    d = _d([_fit("debye_t3"), _fit("debye_t3_t5")], "debye_t3")
    best, crit = R._selected_lowt_fit(d, {"debye_t3", "debye_t3_t5"})
    assert best["key"] == "debye_t3" and "selected by" in crit


def test_declined_selected_fit_gives_none():
    d = _d([_fit("debye_t3", declined=["gamma"]), _fit("debye_t3_t5")], "debye_t3")
    assert R._selected_lowt_fit(d, {"debye_t3", "debye_t3_t5"}) == (None, None)
    assert R._selected_lowt_fit(_d([_fit("debye_t3")], None), {"debye_t3"}) == (None, None)


def test_default_draws_one_fit_named_selected(hc):
    fig, _ = _render(hc)
    labs = _fit_labels(fig)
    assert len(labs) == 1 and "selected by" in labs[0]
    plt.close(fig)


def test_all_draws_every_ok_fit(hc):
    fig, _ = _render(hc, PlotSpec(cp_fits="all"))
    n_ok = sum(1 for f in hc.data["lowt_fits"] if f["ok"])
    labs = _fit_labels(fig)
    assert len(labs) == n_ok and not any("selected by" in l for l in labs)
    plt.close(fig)


def test_none_draws_no_fit(hc):
    fig, _ = _render(hc, PlotSpec(cp_fits="none"))
    assert _fit_labels(fig) == []
    plt.close(fig)


def test_json_keeps_every_fit(hc):
    assert len(hc.data["lowt_fits"]) >= 2          # unchanged by the display choice


def test_every_fit_declined_draws_none_with_note(hc):
    fits = [{**f, "declined": ["gamma"]} for f in hc.data["lowt_fits"]]
    r = hc.model_copy(update={"data": {**hc.data, "lowt_fits": fits}})
    fig, msgs = _render(r)
    assert _fit_labels(fig) == []
    notes = [t.get_text() for t in fig.axes[0].texts if t.get_gid() == "cp_fit_note"]
    assert notes and "declined" in notes[0]
    plt.close(fig)


def test_cli_cp_fits(tmp_path):
    r = subprocess.run([sys.executable, "-m", "cryosweep_cli", "plot",
                        str(EX / "heat_capacity.dat"), "--plot-kind", "cp_over_t",
                        "--cp-fits", "all", "--out", str(tmp_path / "c")],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode in (0, 11), r.stderr
    assert (tmp_path / "c.png").exists()


@pytest.mark.parametrize("name", ["heat_capacity", "heat_capacity_multifield"])
def test_drawn_fit_is_the_analysis_selected_model(name):
    """The one line drawn and the gamma/beta/theta_D block belong to the same fit."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = analyze_file(load_dat(EX / f"{name}.dat"), RunConfig.load(), build_default_registry())
    chosen = r.data["fit"]["model"]
    label = next(f["label"] for f in r.data["lowt_fits"] if f["key"] == chosen)
    fig, _ = _render(r)
    labs = _fit_labels(fig)
    assert len(labs) == 1 and labs[0].startswith(label) and "selected by" in labs[0]
    block = [t.get_text() for t in fig.axes[0].texts if "γ =" in t.get_text()]
    assert block and block[0].startswith("γ =")          # no model-name header workaround
    fig2, _ = _render(r, PlotSpec(cp_fits="all"))
    assert not any("selected by" in l for l in _fit_labels(fig2))
    plt.close(fig); plt.close(fig2)


def test_each_result_draws_its_own_selected_model(hc):
    """Several results (multi-field overlay): each draws the model its analysis selected."""
    import copy
    other = copy.deepcopy(hc)
    other.data["model"] = other.data["fit"]["model"] = "debye_t3_t5"
    hc.data["model"] = hc.data["fit"]["model"] = "debye_t3"
    fig, _ = _render([hc, other])
    labs = _fit_labels(fig)
    assert len(labs) == 2 and all("selected by" in l for l in labs)
    assert labs[0].split(" (")[0] != labs[1].split(" (")[0]
    plt.close(fig)
