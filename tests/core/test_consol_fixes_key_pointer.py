"""Verify round 1 (S7, owner 2026-11-26 "short 'see CSV' pointer"): when the key does not fit
and the curves are not temperature-coloured (field families, multi-fit keys), the figure says
"key: see CSV" in its caption strip -- never on the data, at paper-1col too. A T-coloured
family keeps its T colour bar and gets no pointer.

No local data: examples/ only.
"""
import functools
import pathlib
import warnings

import matplotlib
import matplotlib.pyplot as plt
import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.render import caption_full, figure_caption, render_kind
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.registry import build_default_registry

matplotlib.use("Agg")
ROOT = pathlib.Path(__file__).resolve().parents[2]
FIX = pathlib.Path(__file__).parent / "fixtures"


@functools.lru_cache(maxsize=None)
def _res(path):
    return analyze_file(load_dat(str(path)), RunConfig.load(), build_default_registry())


def _render(path, kind, spec=None):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fig = render_kind(_res(path), kind, spec or PlotSpec(),
                          GlobalStyle(size_preset="paper-1col"))
    return fig, [str(w.message) for w in rec]


@pytest.mark.parametrize("name,kind", [("magnetization_vsm_multifield.dat", "inverse_chi"),
                                       ("heat_capacity_multifield.dat", "hc_lowt_multifield")])
# (cp_over_t of heat_capacity_multifield: a two-entry key naming its fit model -- since the
# fontfix rule B it stays on the figure, see test_fontfix_keys.py)
def test_family_without_a_key_points_at_the_csv(name, kind):
    fig, warns = _render(ROOT / "examples" / name, kind)
    assert any(w.startswith("legend:") for w in warns), warns       # the key was left out
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    cap = figure_caption(fig)
    assert cap is not None and "key: see CSV" in cap.get_text(), cap and cap.get_text()
    assert "key: see CSV" in (caption_full(fig) or "")
    assert not any(a.get_legend() is not None and a.get_legend().get_visible()
                   for a in fig.axes)                                # never key AND pointer
    for ax in fig.axes:                                              # below every axes
        if ax.get_visible():
            assert cap._raw_extent(rend).y1 <= ax.get_tightbbox(rend).y0 + 1.0
    plt.close(fig)


def test_figure_with_its_key_has_no_pointer():
    fig, _ = _render(ROOT / "examples" / "heat_capacity.dat", "cp_over_t")
    assert "see CSV" not in (caption_full(fig) or "")
    plt.close(fig)


def test_t_coloured_family_keeps_the_colour_bar_and_no_pointer():
    fig, _ = _render(FIX / "rho_mr_fm_synth.dat", "resistivity_mr_pct",
                     PlotSpec(mr_parts="raw", mr_display="measured"))
    assert "see CSV" not in (caption_full(fig) or "")
    plt.close(fig)
