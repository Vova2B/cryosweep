"""C2 (figure check of the pin, 2026-11-21): the rho(T) low-T inset shows at least two readable
tick labels on each axis, none of them on the inset's data (the x label "10" was hidden by the
data, and the y axis had a single label). The inset "K" stays the inset x label (gid
inset-unit-x). Examples only."""
import pathlib

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.render import _ink_touches, render_kind
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.registry import build_default_registry

EX = pathlib.Path(__file__).resolve().parents[2] / "examples"
FILES = ["hall_mixed_sweeps.dat", "hall_temperature_dependence.dat"]
STYLES = {"canvas": GlobalStyle(), "p1": GlobalStyle(size_preset="paper-1col"),
          "slide": GlobalStyle(size_preset="slide"), "w60": GlobalStyle(width_mm=60, height_mm=45)}


def _inset(name, style):
    res = analyze_file(load_dat(EX / name), RunConfig.load(), build_default_registry())
    fig = render_kind(res, "resistivity_rho_t", PlotSpec(), style)
    ins = [a for a in fig.axes if a.get_label() == "inset"]
    return fig, (ins[0] if ins else None)


def _ink(iax):
    """Marker centres (radius) and line samples of the inset's own lines, in display px."""
    fig = iax.get_figure()
    k = fig.dpi / 72.0
    xs, rs = [], []
    for ln in iax.get_lines():
        xy = np.asarray(ln.get_xydata(), float)
        xy = xy[np.isfinite(xy).all(axis=1)]
        if not len(xy):
            continue
        p = iax.transData.transform(xy)
        if ln.get_marker() not in (None, "None", "none", "", " "):
            xs.append(p); rs.append(np.full(len(p), 0.5 * ln.get_markersize() * k))
        if ln.get_linestyle() not in ("None", "none", "", " ") and len(p) > 1:
            t = np.linspace(0, 1, 30)[:, None]
            for a, b in zip(p[:-1], p[1:]):
                s = a + t * (b - a)
                xs.append(s); rs.append(np.full(len(s), 0.5 * ln.get_linewidth() * k))
    return (np.vstack(xs), np.concatenate(rs)) if xs else (np.empty((0, 2)), np.empty(0))


@pytest.mark.parametrize("sty", list(STYLES))
@pytest.mark.parametrize("name", FILES)
def test_two_clear_labels_per_inset_axis(name, sty):
    fig, iax = _inset(name, STYLES[sty])
    if iax is None:
        pytest.skip("no inset at this size (dropped with its note)")
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ink_xy, ink_r = _ink(iax)
    frame = iax.get_window_extent(r)
    for axis in (iax.xaxis, iax.yaxis):
        labs = [t for t in axis.get_ticklabels() if t.get_visible() and t.get_text()]
        assert len(labs) >= 2, [t.get_text() for t in axis.get_ticklabels()]
        boxes = [t.get_window_extent(r) for t in labs]
        for t, bb in zip(labs, boxes):
            assert _ink_touches((bb.x0, bb.y0, bb.x1, bb.y1), ink_xy, ink_r, 0.5) == 0, \
                f"tick label {t.get_text()!r} sits on the inset data"
            assert frame.x0 - 0.5 <= bb.x0 and bb.x1 <= frame.x1 + 0.5
            assert frame.y0 - 0.5 <= bb.y0 and bb.y1 <= frame.y1 + 0.5
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                assert not boxes[i].overlaps(boxes[j])
    # the x and y labels and the "K" / channel name never meet
    others = [t.get_window_extent(r) for t in iax.texts] + [iax.xaxis.label.get_window_extent(r)]
    for axis in (iax.xaxis, iax.yaxis):
        for t in axis.get_ticklabels():
            if t.get_visible() and t.get_text():
                bb = t.get_window_extent(r)
                assert not any(bb.overlaps(o) for o in others), t.get_text()
    xb = [t.get_window_extent(r) for t in iax.xaxis.get_ticklabels() if t.get_text()]
    yb = [t.get_window_extent(r) for t in iax.yaxis.get_ticklabels() if t.get_text()]
    assert not any(a.overlaps(b) for a in xb for b in yb)


def test_k_unit_label_kept():
    fig, iax = _inset(FILES[0], GlobalStyle())
    assert iax is not None
    assert iax.xaxis.label.get_text() == "K" and iax.xaxis.label.get_gid() == "inset-unit-x"
