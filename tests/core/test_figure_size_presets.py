"""Figure request 5 step 2: size presets, the panel sizing mode and the export size. Synthetic
example files only."""
from __future__ import annotations

import functools
import json
import pathlib

import matplotlib
import pytest

matplotlib.use("Agg")

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.header import apply_sample_inputs
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting import sizing
from cryosweep_core.plotting.export import save_figure
from cryosweep_core.plotting.render import render_kind
from cryosweep_core.plotting.spec import STYLE_SCHEMA, GlobalStyle, PlotSpec
from cryosweep_core.registry import build_default_registry

EX = pathlib.Path(__file__).resolve().parents[2] / "examples"


@functools.lru_cache(maxsize=None)
def _res(name, probe_override=None):
    rt = apply_sample_inputs(load_dat(EX / name), {"molar_mass": 200.0, "mass_mg": 10.0})
    kw = {"probe_override": probe_override, "hall": {"thickness_mm": 0.5, "hall_channel": 1}} if probe_override else {}
    return analyze_file(rt, RunConfig.load(**kw), build_default_registry())


# ------------------------------------------------------------------ fields + presets

def test_new_globalstyle_fields_default_to_todays_behaviour():
    s = GlobalStyle()
    assert s.size_preset == "custom" and s.size_mode == "canvas"
    assert s.panel_w_mm is None and s.panel_h_mm is None and s.max_width_mm is None
    assert s.multi_panel == "auto" and s.insets is True and s.inset_font_pt is None
    assert STYLE_SCHEMA == 4          # 3: sizing fields; 4: consolidation store v4
    assert not sizing.is_panel_mode(s)


def test_old_style_dict_loads_unchanged():
    raw = {"width_mm": 85.0, "height_mm": 65.0, "font_pt": 9.0}
    s = GlobalStyle.model_validate(raw)
    assert (s.width_mm, s.height_mm, s.size_mode, s.size_preset) == (85.0, 65.0, "canvas", "custom")


def test_presets_table():
    assert set(sizing.PRESET_NAMES) == {"paper-1col", "paper-2col", "report", "slide", "custom"}
    p = sizing.PRESETS["paper-1col"]
    assert (p.font_pt, p.panel_w_mm, p.panel_h_mm, p.max_width_mm) == (9.0, 66.0, 50.0, 85.0)
    assert sizing.PRESETS["custom"] is None


@pytest.mark.parametrize("name", ["paper-1col", "paper-2col", "report", "slide"])
def test_resolve_style_expands_a_preset(name):
    p = sizing.PRESETS[name]
    r = sizing.resolve_style(GlobalStyle(size_preset=name, font_pt=12.0))
    assert r.size_mode == "panel" and r.font_pt == p.font_pt
    assert (r.panel_w_mm, r.panel_h_mm, r.max_width_mm) == (p.panel_w_mm, p.panel_h_mm, p.max_width_mm)


def test_explicit_panel_and_cap_win_over_the_preset():
    r = sizing.resolve_style(GlobalStyle(size_preset="report", panel_w_mm=70, max_width_mm=150))
    assert (r.panel_w_mm, r.panel_h_mm, r.max_width_mm) == (70, 50.0, 150)


def test_custom_panel_mode_uses_font_pt_and_default_panel():
    r = sizing.resolve_style(GlobalStyle(size_mode="panel", font_pt=11.0))
    assert r.font_pt == 11.0 and (r.panel_w_mm, r.panel_h_mm) == sizing.DEFAULT_PANEL_MM
    assert r.max_width_mm is None


def test_custom_canvas_mode_is_untouched():
    s = GlobalStyle(font_pt=11.0)
    assert sizing.resolve_style(s) is s


def test_plotkind_panels():
    from cryosweep_core.plotting.catalog import get_kind
    assert get_kind("vsm_mh").panels == (1, 2)
    assert get_kind("inverse_chi").panels == (1, 1)


def test_multi_panel_layout_per_preset():
    assert sizing.multi_panel_layout("vsm_mh", GlobalStyle()) == "row"
    assert sizing.multi_panel_layout("vsm_mh", GlobalStyle(size_preset="paper-1col")) == "stack"
    assert sizing.multi_panel_layout("vsm_mh", GlobalStyle(size_preset="report")) == "row"
    assert sizing.multi_panel_layout("vsm_mh", GlobalStyle(multi_panel="stack")) == "stack"


# ------------------------------------------------------------------ panel mode

def _boxes(fig):
    return sizing.panel_boxes_mm(fig)


_P_CASES = [("inverse_chi", "magnetization_vsm.dat", None),
            ("resistivity_rho_t", "hall_mixed_sweeps.dat", None),
            ("hc_full_cp_t", "heat_capacity.dat", None),
            ("hall_asym_vs_B", "hall_field_sweeps.dat", "hall")]


@pytest.mark.parametrize("kind,name,po", _P_CASES)
@pytest.mark.parametrize("preset", ["paper-1col", "report"])
def test_panel_mode_panels_measure_P(kind, name, po, preset):
    fig = render_kind(_res(name, po), kind, PlotSpec(), GlobalStyle(size_preset=preset))
    p = sizing.PRESETS[preset]
    boxes = _boxes(fig)
    assert boxes
    notes = getattr(fig, "_cryosweep_size_notes", [])
    for w, h in boxes:
        assert abs(h - p.panel_h_mm) <= 0.03 * p.panel_h_mm, (w, h)
        if not any("narrowed" in n for n in notes):
            assert abs(w - p.panel_w_mm) <= 0.03 * p.panel_w_mm, (w, h)
    cw, ch = fig._cryosweep_canvas_mm
    assert cw <= p.max_width_mm + 0.1


def test_vsm_mh_stacks_in_one_column_and_rows_in_a_report():
    r = _res("magnetization_vsm_multifield.dat")
    one = render_kind(r, "vsm_mh", PlotSpec(), GlobalStyle(size_preset="paper-1col"))
    rep = render_kind(r, "vsm_mh", PlotSpec(), GlobalStyle(size_preset="report"))
    for fig, rows, cols in ((one, 2, 1), (rep, 1, 2)):
        assert sizing._grid_of(fig) == (rows, cols)
        for w, h in _boxes(fig):
            assert abs(w - 66) <= 0.03 * 66 and abs(h - 50) <= 0.03 * 50, (w, h)
    assert one._cryosweep_canvas_mm[0] <= 85.1


def test_vsm_chi_t_one_column_keeps_its_twin_with_a_note():
    fig = render_kind(_res("magnetization_vsm.dat"), "vsm_chi_t", PlotSpec(),
                      GlobalStyle(size_preset="paper-1col"))
    assert len(fig.axes) >= 2                                   # twin kept
    assert fig._cryosweep_canvas_mm[0] <= 85.1
    assert any("narrowed" in n for n in fig._cryosweep_size_notes)


def test_panel_mode_export_has_the_resolved_canvas(tmp_path):
    from PIL import Image
    st = GlobalStyle(size_preset="paper-1col")
    fig = render_kind(_res("magnetization_vsm.dat"), "inverse_chi", PlotSpec(), st)
    w, h = fig._cryosweep_canvas_mm
    out = save_figure(fig, tmp_path / "a.png", st)
    px = Image.open(out).size
    assert px == (round(w / 25.4 * st.dpi), round(h / 25.4 * st.dpi))


def test_explicit_spec_size_wins_over_panel_mode(tmp_path):
    from PIL import Image
    st = GlobalStyle(size_preset="paper-1col")
    spec = PlotSpec(width_mm=100.0, height_mm=60.0)
    fig = render_kind(_res("magnetization_vsm.dat"), "inverse_chi", spec, st)
    out = save_figure(fig, tmp_path / "a.png", st, spec=spec)
    assert Image.open(out).size == (round(100 / 25.4 * 300), round(60 / 25.4 * 300))


def test_no_text_below_7pt_in_panel_mode():
    for kind, name, po in _P_CASES:
        fig = render_kind(_res(name, po), kind, PlotSpec(), GlobalStyle(size_preset="paper-1col"))
        fig.canvas.draw()
        small = [(t.get_text(), t.get_fontsize()) for t in fig.findobj(matplotlib.text.Text)
                 if t.get_text().strip() and t.get_visible() and t.get_fontsize() < 7.0 - 1e-9]
        assert not small, (kind, small)


def test_insets_off_drops_the_inset_silently():
    fig = render_kind(_res("heat_capacity.dat"), "hc_full_cp_t", PlotSpec(), GlobalStyle(insets=False))
    assert not [a for a in fig.axes if a.get_label() == "inset"]
    assert not [t for a in fig.axes for t in a.texts if t.get_gid() == "inset_note"]


def test_style_json_round_trip_keeps_the_sizing_fields():
    s = GlobalStyle(size_preset="slide", multi_panel="row", max_width_mm=300, insets=False)
    s2 = GlobalStyle.model_validate(json.loads(s.model_dump_json()))
    assert s2 == s
