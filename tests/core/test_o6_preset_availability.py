"""GUI review D13 + U4d (core side): presets are filtered to the kinds the loaded result can
draw, and AC / thermal-transport tabs get built-in presets like every other tab."""
import pathlib

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.catalog import BUILTIN_PLOTKINDS
from cryosweep_core.plotting.presets import builtin_presets, drawable_layout
from cryosweep_core.plotting.spec import PlotEntry, PlotLayout
from cryosweep_core.registry import build_default_registry

FIX = pathlib.Path(__file__).resolve().parent / "fixtures"


def _result(name, probe):
    return analyze_file(load_dat(str(FIX / name)), RunConfig.load(probe_override=probe),
                        build_default_registry())


def test_acms_and_tto_have_journal_and_all_plots():
    for probe in ("acms", "tto"):
        names = [p.name for p in builtin_presets(probe)]
        assert names == ["Journal", "All plots"], (probe, names)
        allp = builtin_presets(probe)[1]
        assert [e.kind for e in allp.layout.plots] == [
            k.key for k in BUILTIN_PLOTKINDS if k.probe == probe]
        known = {k.key for k in BUILTIN_PLOTKINDS if k.probe == probe}
        j = builtin_presets(probe)[0]
        assert j.layout.plots and {e.kind for e in j.layout.plots} <= known


def test_drawable_layout_drops_kinds_without_data_and_keeps_order_and_specs():
    reg = build_default_registry()
    res = _result("hc_synth.dat", "heatcapacity")
    allp = next(p for p in builtin_presets("heatcapacity") if p.name == "All plots")
    out = drawable_layout(allp.layout, [res], reg)
    backed = [k.key for k in reg.plot_kinds_for("heatcapacity") if k.series(res)]
    assert [e.kind for e in out.plots] == backed
    assert "hc_gamma_vs_field" not in [e.kind for e in out.plots]
    # an entry's own spec survives the filter
    lay = PlotLayout(plots=[PlotEntry(kind="cp_vs_t"), PlotEntry(kind="hc_tc_vs_field")])
    lay.plots[0].spec.title = "kept"
    out2 = drawable_layout(lay, [res], reg)
    assert [e.kind for e in out2.plots] == ["cp_vs_t"]
    assert out2.plots[0].spec.title == "kept"


def test_drawable_layout_with_no_results_is_unchanged():
    lay = PlotLayout(plots=[PlotEntry(kind="cp_vs_t")])
    assert [e.kind for e in drawable_layout(lay, [], build_default_registry()).plots] == ["cp_vs_t"]
