"""O6i G2: a plot kind can declare its style role (PlotKind.style_role). Precedence (owner
B4a, 2026-11-15): declared role > x-label inference > renderer hint. "auto" = today's
inference; None = never restyle. A declared role applies only to axes that carry an x label
(or share x with one): unlabelled orphan axes keep inference/hint, as today."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from cryosweep_core.plotting import roles
from cryosweep_core.plotting.catalog import BUILTIN_PLOTKINDS, STYLE_ROLES
from cryosweep_core.plotting.spec import GlobalStyle


def _fig(xlabel, n=600):
    f, ax = plt.subplots()
    x = np.linspace(2, 300, n)
    ax.plot(x, 1 / x, marker="o", ms=3.0, ls="-", label="s")
    ax.set_xlabel(xlabel)
    return f, ax.get_lines()[0]


def _apply(fig, declared):
    tok = roles.declared_role.set(declared)
    try:
        roles.apply_style_roles(fig, GlobalStyle())
    finally:
        roles.declared_role.reset(tok)


def test_every_kind_declares_a_known_role():
    for k in BUILTIN_PLOTKINDS:
        assert k.style_role in ("tdep", "field", "auto", None), k.key
    assert set(STYLE_ROLES) <= {k.key for k in BUILTIN_PLOTKINDS}


def test_declared_role_beats_label_inference():
    f, ln = _fig("Temperature (K)")          # inference: tdep
    _apply(f, "field")                       # 600 pts -> loop: line, no markers
    assert ln.get_marker() in ("None", "none") and ln.get_linestyle() == "-"


def test_declared_role_restyles_an_axis_inference_misses():
    f, ln = _fig("theta (deg)")              # inference: None
    _apply(f, "tdep")
    assert ln.get_markersize() == pytest.approx(5.0) and ln.get_linestyle() == "None"


def test_declared_none_never_restyles():
    f, ln = _fig("Temperature (K)")
    _apply(f, None)
    assert ln.get_markersize() == pytest.approx(3.0) and ln.get_linestyle() == "-"


def test_auto_is_todays_inference():
    f, ln = _fig("theta (deg)")
    _apply(f, "auto")
    assert ln.get_markersize() == pytest.approx(3.0)


def test_declared_role_skips_unlabelled_orphan_axes():
    f, ln = _fig("Temperature (K)")
    ins = f.add_axes([0.6, 0.6, 0.25, 0.25])           # an inset drawn as figure axes
    x = np.linspace(-9, 9, 30)
    ins_ln, = ins.plot(x, x, marker="o", ms=3.0, ls="-")
    _apply(f, "field")
    assert ins_ln.get_markersize() == pytest.approx(3.0) and ins_ln.get_linestyle() == "-"


def test_render_kind_uses_the_declared_role(monkeypatch):
    """The declared role reaches every apply_style_roles call of a render."""
    import pathlib
    from cryosweep_core.analyzers.dispatch import analyze_file
    from cryosweep_core.config import RunConfig
    from cryosweep_core.io.loader import load_dat
    from cryosweep_core.registry import build_default_registry
    from cryosweep_core.plotting import catalog
    from cryosweep_core.plotting.render import render_kind
    ex = pathlib.Path(__file__).resolve().parents[2] / "examples" / "magnetization_vsm.dat"
    r = analyze_file(load_dat(str(ex)), RunConfig.load(), build_default_registry())
    monkeypatch.setitem(catalog.STYLE_ROLES, "vsm_moment_t", None)
    fig = render_kind([r], "vsm_moment_t")
    data = [ln for ax in fig.axes for ln in ax.get_lines() if roles._has_marker(ln)]
    assert data and all(ln.get_markersize() == pytest.approx(3.0) for ln in data)
    plt.close(fig)
