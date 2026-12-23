"""Hall fit-quality panel (1 - R² vs T) when the misfit spans a decade or more, and what a
figure export does when one kind fails to render for an unexpected reason."""
import pathlib

import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting import export as export_mod
from cryosweep_core.plotting.export import export_plots
from cryosweep_core.plotting.render import render_kind
from cryosweep_core.plotting.spec import GlobalStyle, PlotEntry, PlotLayout, PlotSpec
from cryosweep_core.registry import build_default_registry

FIX = pathlib.Path(__file__).parent / "fixtures"


def _hall(r2=None):
    res = analyze_file(load_dat(str(FIX / "hall_synth.dat")),
                       RunConfig.load(probe_override="hall",
                                      hall={"hall_channel": 1, "thickness_mm": 0.5}),
                       build_default_registry())
    if r2 is None:
        return res
    data = dict(res.data)
    pts = [dict(p) for p in data["points"]]
    assert len(pts) >= len(r2)
    for p, v in zip(pts, r2):
        p["r2"] = v
    data["points"] = pts[:len(r2)]
    return res.model_copy(update={"data": data})


def test_misfit_spanning_a_decade_draws_on_a_log_axis():
    fig = render_kind(_hall(r2=[1 - 1e-3, 1 - 1e-6]), "hall_r2_t", PlotSpec())
    ax = fig.axes[0]
    assert ax.get_yscale() == "log"
    ys = [float(y) for ln in ax.lines for y in ln.get_ydata()]
    assert ys and min(ys) == pytest.approx(1e-6, rel=1e-3) and max(ys) == pytest.approx(1e-3, rel=1e-6)


def test_an_explicit_linear_axis_is_kept():
    fig = render_kind(_hall(r2=[1 - 1e-3, 1 - 1e-6]), "hall_r2_t", PlotSpec(yscale="linear"))
    assert fig.axes[0].get_yscale() == "linear"


def test_export_reports_a_kind_that_fails_to_render_and_writes_the_rest(tmp_path, monkeypatch):
    real = export_mod.render_kind

    def flaky(result, kind, spec, style):
        if kind == "hall_n_t":
            raise TypeError("boom")
        return real(result, kind, spec, style)

    monkeypatch.setattr(export_mod, "render_kind", flaky)
    layout = PlotLayout(plots=[PlotEntry(kind="hall_rh_t"), PlotEntry(kind="hall_n_t"),
                               PlotEntry(kind="hall_r2_t")])
    skipped = []
    paths = export_plots(_hall(), layout, GlobalStyle(), tmp_path, "x", skipped=skipped)
    assert sorted(p.name for p in paths) == ["x_hall_r2_t.png", "x_hall_rh_t.png"]
    assert skipped == [("hall_n_t", "render failed: TypeError: boom")]
