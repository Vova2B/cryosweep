"""Consolidation stage C, D6: the per-plot "Figure options" group, shown per kind on the kinds
that read each option (OPTIONS kinds), writing PlotSpec fields; expert analysis switches stay
out. The temperature bins (a global tdep-role option) sit in the controls panel.
"""
from PySide6.QtWidgets import QCheckBox, QComboBox, QLineEdit

from cryosweep_core.plotting.catalog import BUILTIN_PLOTKINDS
from cryosweep_core.plotting.spec import PlotSpec

_KIND = {k.key: k for k in BUILTIN_PLOTKINDS}


def _strip(kind, spec=None):
    from cryosweep_gui.plot_controls import AxisStrip
    return AxisStrip([], spec if spec is not None else PlotSpec(), _KIND[kind])


def test_mr_loop_kind_shows_every_mr_knob(qapp):
    s = _strip("resistivity_mr_pct")
    assert {"mr_parts", "raw_style", "mr_display", "mr_layout", "split_t_K", "mr_loops_T",
            "mr_exclude_loops", "field_grid", "thin", "axes_from_zero", "fit_line",
            "loop_lines_only", "legend_on", "title"} <= set(s._fo)


def test_gated_per_kind(qapp):
    s = _strip("cp_over_t")
    assert "annotation" in s._fo and "mr_display" not in s._fo and "field_grid" not in s._fo
    t = _strip("resistivity_mr_pct_t")
    assert "mr_parts" in t._fo and "mr_display" not in t._fo and "mr_layout" not in t._fo
    k = _strip("resistivity_kohler")
    assert "split_t_K" in k._fo and "raw_style" not in k._fo
    names = {n for st in (s, t, k) for n in st._fo}
    assert not any(n.startswith(("mr_rho0", "cw_", "ahe")) for n in names)   # expert: out


def test_controls_write_the_spec_and_rerender(qapp):
    spec = PlotSpec()
    s = _strip("resistivity_mr_pct", spec)
    fired = []
    s.spec_changed.connect(lambda: fired.append(1))
    s._fo["mr_display"].setCurrentText("half")
    s._fo["legend_on"].setCurrentText("off")
    s._fo["fit_line"].setChecked(False)
    s._fo["thin"].setValue(3)
    s._fo["field_grid"].setText("2:0.5,9:1"); s._fo_text("field_grid")
    s._fo["mr_loops_T"].setText("2:10"); s._fo_text("mr_loops_T")
    s._fo["title"].setText("A"); s._fo_text("title")
    assert spec.mr_display == "half" and spec.legend_on is False and spec.fit_line is False
    assert spec.thin == 3 and spec.field_grid == [[2.0, 0.5], [9.0, 1.0]]
    assert spec.mr_loops_T == (2.0, 10.0) and spec.title == "A" and len(fired) == 7
    s._fo["mr_display"].setCurrentText("auto")
    assert spec.mr_display is None


def test_a_bad_text_is_marked_not_cleared(qapp):
    spec = PlotSpec(mr_loops_T=(2.0, 10.0))
    s = _strip("resistivity_mr_pct", spec)
    s._fo["mr_loops_T"].setText("two:ten"); s._fo_text("mr_loops_T")
    assert spec.mr_loops_T == (2.0, 10.0)


def test_bins_group_writes_the_tdep_role(qapp):
    from cryosweep_core.registry import build_default_registry
    from cryosweep_gui.plot_controls import PlotControlsPanel
    p = PlotControlsPanel(build_default_registry())
    got = []
    p.style_changed.connect(got.append)
    p._bin_k.setValue(0.0)
    assert p.style.tdep.bin_k is None
    p._bin_segments.setText("2:20:0.5,20:300:2"); p._set_bin_segments()
    assert p.style.tdep.bin_segments == [(2.0, 20.0, 0.5), (20.0, 300.0, 2.0)] or \
        [list(x) for x in p.style.tdep.bin_segments] == [[2.0, 20.0, 0.5], [20.0, 300.0, 2.0]]
    assert got
