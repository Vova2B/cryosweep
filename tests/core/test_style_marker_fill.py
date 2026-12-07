"""O6i G3: GlobalStyle.marker_fill (None | "open" | "filled"), 2026-11-15.
None = the role/renderer decides (today). A set fill applies to role-styled and non-role
series alike, but never to an axes whose fill carries meaning (hollow = not identifiable /
fallback estimator), whether that is tagged by the renderer or seen as mixed fills."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from cryosweep_core.plotting.roles import apply_marker_fill, apply_style_roles, mark_fill_meaning
from cryosweep_core.plotting.spec import GlobalStyle


def _fig(xlabel="Temperature (K)"):
    f, ax = plt.subplots()
    x = np.linspace(2, 300, 600)
    ax.plot(x, 1 / x, marker="o", ms=3.0, ls="-", label="a", color="C0")
    ax.set_xlabel(xlabel); ax.legend()
    return f, ax.get_lines()[0]


def _render(f, style):
    apply_style_roles(f, style); apply_marker_fill(f, style)


def test_default_is_none_and_changes_nothing():
    assert GlobalStyle().marker_fill is None
    f, ln = _fig(); _render(f, GlobalStyle())
    assert str(ln.get_markerfacecolor()) == "none"          # the tdep role's open marker


def test_filled_overrides_the_role_fill_and_syncs_the_legend():
    f, ln = _fig(); _render(f, GlobalStyle(marker_fill="filled"))
    assert str(ln.get_markerfacecolor()) != "none"
    h = f.axes[0].get_legend().legend_handles[0]
    assert str(h.get_markerfacecolor()) != "none"


def test_open_applies_on_the_non_role_path():
    f, ln = _fig("theta (deg)")
    _render(f, GlobalStyle(style_roles=False, marker_fill="open"))
    assert str(ln.get_markerfacecolor()) == "none"


def test_a_tagged_meaning_fill_is_never_overridden():
    f, ln = _fig(); ln.set_markerfacecolor("none"); mark_fill_meaning(ln)
    _render(f, GlobalStyle(marker_fill="filled"))
    assert str(ln.get_markerfacecolor()) == "none"


def test_mixed_fills_are_never_overridden():
    f, ln = _fig("theta (deg)")
    ln2, = f.axes[0].plot([1, 2], [1, 2], marker="o", markerfacecolor="none", ls="none")
    _render(f, GlobalStyle(style_roles=False, marker_fill="filled"))
    assert str(ln2.get_markerfacecolor()) == "none"


def test_errorbar_hollow_points_are_tagged():
    from cryosweep_core.plotting.render import _errorbar_series
    from types import SimpleNamespace
    f, ax = plt.subplots()
    s = SimpleNamespace(x=[1, 2, 3], y=[1, 2, 3], yerr=[.1, .1, .1], open_mask=[True, True, True])
    _errorbar_series(ax, s, {"label": "x"})
    ax.set_xlabel("theta")
    apply_marker_fill(f, GlobalStyle(marker_fill="filled"))
    data = [ln for ln in ax.get_lines() if ln.get_marker() == "o"]     # not the error caps
    assert data and all(str(ln.get_markerfacecolor()) == "none" for ln in data)
