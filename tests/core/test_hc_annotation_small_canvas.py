"""HC low-T fit block on small canvases (O8P follow-up). With two window-sensitive values
(the HC2 rule) the block below the axes grew to 9 lines and collapsed the plot at 60x50 mm
and 50x40 mm serif ('constrained_layout not applied', the legend dropped, the axes a sliver).
Below the axes the block takes a narrow form that quotes each value once, with its σ and its
window spread side by side (never merged) and the legend line saying which is which; the plot
keeps its height. Synthetic example file only."""
from __future__ import annotations

import re
import warnings
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.render import ANNOTATION_GID, render_kind
from cryosweep_core.plotting.spec import GlobalStyle
from cryosweep_core.registry import build_default_registry

ROOT = Path(__file__).resolve().parents[2]
_REG = build_default_registry()
SMALL = {"60x50": GlobalStyle(width_mm=60, height_mm=50),
         "50x40serif": GlobalStyle(width_mm=50, height_mm=40, font_family="DejaVu Serif")}
KINDS = ("cp_over_t", "hc_c_over_t_linear")


@lru_cache(maxsize=None)
def _res():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return analyze_file(load_dat(str(ROOT / "examples/heat_capacity_multifield.dat")),
                            RunConfig.load(), _REG)


def _render(kind, style):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fig = render_kind(_res(), kind, None, style)
    fig.canvas.draw()
    return fig, [str(x.message) for x in w]


def test_premise_two_window_sensitive_values():
    qf = set(_res().data["fit"]["quality_flags"])
    assert {"gamma_window_sensitive", "theta_D_window_sensitive"} <= qf


#: Cp/T vs T² at 50x40 mm serif: its K1 fit key ("Debye T³ ..., selected by analysis") goes
#: below the axes too, and the legend choosers' trial layouts (`_occupancy_legend_loc`,
#: `_short_fit_key_below`) already warned "constrained_layout not applied" at 47c8164, before
#: HC2. Those trials are not the fit block's; the figure itself must still keep a plot.
K1_TRIALS = {("cp_over_t", "50x40serif")}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("sname", list(SMALL))
def test_small_canvas_keeps_the_plot(kind, sname):
    fig, ws = _render(kind, SMALL[sname])
    if (kind, sname) not in K1_TRIALS:
        assert not [w for w in ws if "constrained_layout not applied" in w], ws
    assert not [w for w in ws if w.startswith("legend:")], ws
    ax = fig.axes[0]
    floor = 0.25 if (kind, sname) in K1_TRIALS else 0.3
    assert ax.get_window_extent().height >= floor * fig.bbox.height
    ann = [t for t in ax.texts if t.get_gid() == ANNOTATION_GID and t.get_visible()]
    leg = ax.get_legend()
    if ann and leg is not None and leg.get_visible():          # block and key never overlap
        a, b = ann[0].get_window_extent(), leg.get_window_extent()
        assert a.x1 <= b.x0 or b.x1 <= a.x0 or a.y1 <= b.y0 or b.y1 <= a.y0, (a, b)


def _block(kind, sname):
    fig, _ = _render(kind, SMALL[sname])
    ann = [t for t in fig.axes[0].texts if t.get_gid() == ANNOTATION_GID and t.get_visible()]
    assert ann
    bb, fb = ann[0].get_window_extent(), fig.bbox
    assert bb.x0 >= fb.x0 - 1 and bb.x1 <= fb.x1 + 1 and bb.y0 >= fb.y0 - 1   # on the canvas
    return ann[0].get_text()


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("sname", list(SMALL))
def test_small_canvas_block_never_drops_a_verdict(kind, sname):
    """Full narrow form: each value once, σ and window spread side by side, the legend line.
    Where that still squeezes the plot: the values and the verdict, σ / spread pointed to the
    JSON; at the last level the --no-annotation one-liner (verdicts, values pointed to)."""
    txt = _block(kind, sname)
    flat = " ".join(txt.split())
    d = _res().data
    p, s = d["fit"]["params"], d["fit"]["sigma"]
    assert "unphysical" in flat and ("WINDOW-SENSITIVE" in flat or "window-sensitive" in flat)
    if "see JSON" in flat:
        assert "±" not in flat and "window spread 1" not in flat     # nothing half-quoted
        return
    assert f"γ = {p['gamma']:.1e} ± {s['gamma']:.1e} J/mol·K²" in flat, txt
    assert f"window spread {d['gamma_spread']:.1e} J/mol·K²" in flat, txt
    assert f"θ_D = {p['theta_D']:.3g} ± {s['theta_D']:.3g} K" in flat, txt
    assert f"window spread {d['theta_D_spread_k']:.3g} K" in flat, txt
    assert f"β = {p['beta']:.1e} J/mol·K⁴" in flat, txt
    assert "± is σ" in flat and "across fit windows" in flat     # which is which
    assert len(re.findall(r"γ = ", txt)) == 1 and len(re.findall(r"θ_D = ", txt)) == 1
    # the explanation closes the values: after the last value, and no dangling colon
    last_value = max(txt.rfind("window spread"), txt.rfind("β = "))
    assert txt.find("± is σ") > last_value, txt
    assert not txt.rstrip().endswith(":"), txt


def test_where_it_fits_the_small_canvas_keeps_sigma_and_spread():
    txt = _block("hc_c_over_t_linear", "60x50")
    assert "see JSON" not in txt and "window spread" in txt and "±" in txt


def test_the_default_and_paper_figures_keep_their_block():
    for style in (GlobalStyle(), GlobalStyle(size_preset="paper-1col")):
        for kind in KINDS:
            fig, _ = _render(kind, style)
            ann = [t for t in fig.axes[0].texts if t.get_gid() == ANNOTATION_GID]
            assert ann and "see JSON" not in ann[0].get_text()
            assert "window spread" in ann[0].get_text()


def test_paper_1col_keeps_the_one_line_per_group_form():
    # the narrow forms are tried only where that form fits at no font (a wider-font narrow
    # block must not displace it: seen while fixing the closing explanation line)
    fig, _ = _render("cp_over_t", GlobalStyle(size_preset="paper-1col"))
    ann = [t for t in fig.axes[0].texts if t.get_gid() == ANNOTATION_GID][0].get_text()
    assert ann.splitlines()[0].count(" = ") == 3, ann
