"""Consolidation verify round 1 (S6, N6): --no-annotation hides the value block and nothing
else. A decline-like flag (unphysical gamma, window-sensitive) stays as one short line on
Cp/T; on rho(T) the legend and the low-T inset do not move.

No local data: examples/ only.
"""
import functools
import pathlib

import matplotlib
import matplotlib.pyplot as plt

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.render import ANNOTATION_GID, render_kind
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.registry import build_default_registry

matplotlib.use("Agg")
ROOT = pathlib.Path(__file__).resolve().parents[2]


@functools.lru_cache(maxsize=None)
def _res(name):
    return analyze_file(load_dat(str(ROOT / "examples" / name)), RunConfig.load(),
                        build_default_registry())


def _ann(fig):
    return [t.get_text() for a in fig.axes for t in a.texts
            if t.get_gid() == ANNOTATION_GID and t.get_visible() and t.get_text()]


def test_cp_over_t_no_annotation_keeps_the_flags():
    res = _res("heat_capacity_multifield.dat")
    fig = render_kind(res, "cp_over_t", PlotSpec(annotation=False), GlobalStyle())
    fig.canvas.draw()
    txt = _ann(fig)
    assert txt == ["γ unphysical · window-sensitive (see JSON)"], txt
    assert "=" not in txt[0]                                # no value printed
    plt.close(fig)
    fig = render_kind(res, "cp_over_t", PlotSpec(), GlobalStyle())
    full = _ann(fig)
    assert full and "γ =" in full[0] and "(unphysical)" in full[0]
    plt.close(fig)


def test_cp_over_t_no_annotation_without_flags_draws_nothing():
    fig = render_kind(_res("heat_capacity.dat"), "cp_over_t", PlotSpec(annotation=False),
                      GlobalStyle())
    assert _ann(fig) == []
    plt.close(fig)


def _geom(fig):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ax = fig.axes[0]
    leg = ax.get_legend()
    insets = [c for c in ax.child_axes if c.get_visible()]
    return (leg.get_window_extent(r).bounds if leg is not None else None,
            leg is not None and leg.get_bbox_to_anchor() is not None and
            leg.get_window_extent(r).y1 <= ax.get_window_extent(r).y0 + 1,
            len(insets))


def test_rho_t_no_annotation_only_hides_the_block():
    res = _res("resistivity_superconductor.dat")
    a = render_kind(res, "resistivity_rho_t", PlotSpec(), GlobalStyle())
    b = render_kind(res, "resistivity_rho_t", PlotSpec(annotation=False), GlobalStyle())
    ga, gb = _geom(a), _geom(b)
    assert _ann(b) == []
    assert gb[1] == ga[1], "the legend moved below the plot"
    assert gb[2] == ga[2], "an inset appeared or vanished"
    assert gb[0] == ga[0], "the legend moved"
    plt.close(a); plt.close(b)
