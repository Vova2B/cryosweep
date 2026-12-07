"""Long legends must not take the plot's width (owner decisions 2026-11-16).

1. An ORDERED family (temperature or field labels) with more than ~12 entries is coloured
   along a sequential colormap and keyed by ONE colourbar labelled with the quantity and
   unit; non-ordered extras (fits, role keys) keep a small legend.
2. An export is exactly the requested size: the canvas never grows for a legend. The axes
   keep >= 60 % of the figure width at export and Focus sizes, >= 50 % in cards.
3. Every other long legend is capped (~35 % of the width, an enforced row cap, a smaller
   font) and beyond that becomes a compact "n series" note; compare labels are shortened.
Plus: the legend / colourbar always lies fully on the canvas, at every size.
"""
import dataclasses
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting import render as R
from cryosweep_core.plotting.catalog import OverlayFile, Series
from cryosweep_core.plotting.export import save_figure
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.registry import build_default_registry

EXAMPLES = pathlib.Path(__file__).resolve().parents[2] / "examples"
_REG = build_default_registry()
_RES = {}

NS = (3, 12, 15, 30, 60, 130)
FOCUS = ((1100, 700), (1800, 1000))
CARDS = ((240, 280), (337, 280), (560, 420))
EXPORT_MIN, CARD_MIN = 0.6, 0.5
GUI_DPI = 100


def _result(fname, probe=None):
    key = (fname, probe)
    if key not in _RES:
        cfg = RunConfig.load(probe_override=probe) if probe else RunConfig.load()
        cfg.hall.hall_channel = 1
        cfg.hall.thickness_mm = 0.5
        _RES[key] = analyze_file(load_dat(str(EXAMPLES / fname)), cfg, _REG)
    return _RES[key]


def _lab_T(i, n):
    return f"{300.0 - i * (298.0 / max(n - 1, 1)):.1f} K"


def _lab_ch(i, n):
    return f"Ch{1 + i % 2} · {300 - 5 * (i // 4)} K · {'up' if (i // 2) % 2 == 0 else 'down'}"


def _fake(n, lab, xr):
    def series(result, field_unit="Oe", **_):
        x = np.linspace(xr[0], xr[1], 40)
        return [Series(key=f"s{i}", label=lab(i, n), x=x.tolist(),
                       y=((1.0 + 0.05 * i) * (x / xr[1])).tolist(), group=f"g{i}",
                       default_on=True) for i in range(n)]
    return series


# family -> (example, probe, kind, label maker, x range)
FAMILIES = {
    "ordered": ("hall_field_sweeps.dat", "hall", "hall_asym_vs_B", _lab_T, (0.0, 9.0)),
    "channels": ("resistivity_semiconductor.dat", None, "resistivity_rho_t", _lab_ch, (2.0, 300.0)),
}
_FIGS = {}


def _fig(family, n):
    key = (family, n)
    if key not in _FIGS:
        fname, probe, kind, lab, xr = FAMILIES[family]
        r = _result(fname, probe)
        old = R._KIND[kind]
        R._KIND[kind] = dataclasses.replace(old, series=_fake(n, lab, xr))
        try:
            _FIGS[key] = R.render_kind(r, kind, None, GlobalStyle())
        finally:
            R._KIND[kind] = old
    return _FIGS[key]


def _overlay_fig(n):
    key = ("overlay", n)
    if key not in _FIGS:
        r = _result("heat_capacity.dat")
        old = R._KIND["cp_over_t"]
        R._KIND["cp_over_t"] = dataclasses.replace(old, series=_fake(1, lambda i, k: "Cp/T",
                                                                     (2.0, 300.0)))
        ov = [OverlayFile(i, f"S1_run{i:02d}_cooldown_long_name.dat") for i in range(n)]
        try:
            _FIGS[key] = R.render_kind([r] * n, "cp_over_t", None, GlobalStyle(), overlay=ov)
        finally:
            R._KIND["cp_over_t"] = old
    return _FIGS[key]


def _hosts(fig):
    return [a for a in fig.axes if a.get_label() not in ("<colorbar>", "inset")
            and a.get_visible() and a.get_subplotspec() is not None]


def _geometry(fig):
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    fb = fig.bbox
    hosts = _hosts(fig)
    boxes = [a.get_window_extent(rend) for a in hosts]
    x0, x1 = min(b.x0 for b in boxes), max(b.x1 for b in boxes)
    keys = []                                   # legend + colourbar boxes (with decorations)
    for a in fig.axes:
        leg = a.get_legend()
        if leg is not None and leg.get_visible():
            keys.append(("legend", leg.get_window_extent(rend), leg))
        if a.get_label() == "<colorbar>":
            keys.append(("colorbar", a.get_tightbbox(rend), a))
    return dict(axes_frac=(x1 - x0) / fb.width, boxes=boxes, keys=keys, fb=fb)


def _check(fig, min_frac, where):
    g = _geometry(fig)
    assert g["axes_frac"] >= min_frac - 0.005, f"{where}: axes share {g['axes_frac']:.3f}"
    fb = g["fb"]
    for kind, bb, _art in g["keys"]:
        assert (bb.x0 >= fb.x0 - 1 and bb.y0 >= fb.y0 - 1 and bb.x1 <= fb.x1 + 1
                and bb.y1 <= fb.y1 + 1), f"{where}: {kind} off the canvas {bb} vs {fb}"
        if kind == "colorbar" or bb.x0 >= max(b.x1 for b in g["boxes"]) - 1:
            for b in g["boxes"]:                # an outside key never overlaps a plot
                assert not (bb.x0 < b.x1 - 1 and bb.x1 > b.x0 + 1 and bb.y0 < b.y1 - 1
                            and bb.y1 > b.y0 + 1), f"{where}: {kind} overlaps the axes"
    return g


def _at(fig, w_px, h_px, dpi=GUI_DPI):
    fig.set_dpi(dpi)
    fig.set_size_inches(w_px / dpi, h_px / dpi)


def _cases():
    return [(f, n) for f in FAMILIES for n in NS]


# ---------------- 2: exact export size, axes share ----------------

@pytest.mark.parametrize("family,n", _cases())
def test_export_is_the_requested_size_and_keeps_the_axes(family, n, tmp_path):
    fig = _fig(family, n)
    st = GlobalStyle()
    p = save_figure(fig, tmp_path / "x.png", st)
    want = (round(st.width_mm / 25.4 * st.dpi), round(st.height_mm / 25.4 * st.dpi))
    assert Image.open(p).size == want
    assert not getattr(fig, "_cryosweep_legend_extra_in", 0.0)
    _at(fig, *want, dpi=st.dpi)
    _check(fig, EXPORT_MIN, f"export {family} N={n}")


@pytest.mark.parametrize("size", FOCUS)
@pytest.mark.parametrize("family,n", _cases())
def test_focus_sizes_keep_the_axes(family, n, size):
    fig = _fig(family, n)
    _at(fig, *size)
    _check(fig, EXPORT_MIN, f"focus {size} {family} N={n}")


@pytest.mark.parametrize("size", CARDS)
@pytest.mark.parametrize("family,n", _cases())
def test_cards_keep_half_the_axes_and_the_key_on_the_canvas(family, n, size):
    fig = _fig(family, n)
    _at(fig, *size)
    _check(fig, CARD_MIN, f"card {size} {family} N={n}")


# ---------------- 1: ordered families get one colourbar ----------------

@pytest.mark.parametrize("n", NS)
def test_ordered_family_above_twelve_is_a_colourbar(n):
    fig = _fig("ordered", n)
    st = GlobalStyle()
    _at(fig, round(st.width_mm / 25.4 * st.dpi), round(st.height_mm / 25.4 * st.dpi), st.dpi)
    cbars = [a for a in fig.axes if a.get_label() == "<colorbar>"]
    leg = fig.axes[0].get_legend()
    # fontfix rule A (2026-11-29): a temperature family with more temperatures than the
    # ten-colour cycle (12 here) is keyed by the T colour bar at any font, like a long one
    if n <= 10:
        assert not cbars
        assert leg is not None and len(leg.get_texts()) == n       # few series: unchanged
    else:
        assert len(cbars) == 1
        assert cbars[0].get_ylabel() == "T (K)"
        assert leg is None or not any(t.get_text().endswith(" K") for t in leg.get_texts())
        # colours run along the value: the hottest and the coldest curve differ
        cols = {ln.get_label(): ln.get_color() for ln in fig.axes[0].lines}
        assert cols[_lab_T(0, n)] != cols[_lab_T(n - 1, n)]


def test_ordered_values_parse_temperature_and_field_labels():
    info = R._ordered_info([f"{v} K" for v in range(13)] + ["fit"])
    assert info is not None and info["quantity"] == "T" and info["unit"] == "K"
    assert info["values"][-1] is None
    info = R._ordered_info([f"{v} kOe ↓" for v in range(7)] + [f"{v} kOe ↑" for v in range(7)])
    assert info is not None and info["quantity"] == "H"
    assert R._ordered_info([f"Ch{i} · 5 K" for i in range(20)]) is None
    assert R._ordered_info([f"{v} K" for v in range(12)]) is None      # not above ~12


# ---------------- 3: compare labels + capped categorical legends ----------------

def test_compare_labels_are_shortened():
    from cryosweep_core.plotting.catalog import compare_label
    files = [f"S1_run{i:02d}_cooldown_long_name.dat" for i in range(3)]
    labs = [compare_label(f, "Cp/T", files) for f in files]
    assert len(set(labs)) == 3
    assert all(len(lab) <= 26 for lab in labs), labs
    assert all(lab.endswith(" · Cp/T") for lab in labs)
    assert compare_label("a.dat", "x", ["a.dat"]) == "a · x"


@pytest.mark.parametrize("n", (3, 15, 30))
def test_overlay_keeps_the_size_and_the_axes(n, tmp_path):
    fig = _overlay_fig(n)
    st = GlobalStyle()
    p = save_figure(fig, tmp_path / "x.png", st)
    want = (round(st.width_mm / 25.4 * st.dpi), round(st.height_mm / 25.4 * st.dpi))
    assert Image.open(p).size == want
    _at(fig, *want, dpi=st.dpi)
    _check(fig, EXPORT_MIN, f"overlay export N={n}")
    for size in FOCUS:
        _at(fig, *size)
        _check(fig, EXPORT_MIN, f"overlay focus {size} N={n}")
    for size in CARDS:
        _at(fig, *size)
        _check(fig, CARD_MIN, f"overlay card {size} N={n}")


def test_categorical_legend_respects_the_row_cap_or_is_left_out():
    fig = _fig("channels", 130)
    st = GlobalStyle()
    _at(fig, round(st.width_mm / 25.4 * st.dpi), round(st.height_mm / 25.4 * st.dpi), st.dpi)
    fig.canvas.draw()
    leg = fig.axes[0].get_legend()
    notes = [t for t in fig.axes[0].texts if t.get_gid() == R.LEGEND_SUMMARY_GID]
    if leg is not None and leg.get_visible():
        rows = -(-len(leg.get_texts()) // leg._ncols)
        assert rows <= R.LEGEND_MAX_ROWS
    else:
        # T4 (stage C): no "N series" box; the legend is left out and a 'legend:' warning
        # says so (the series are in the CSV)
        assert not [t for t in notes if t.get_visible() and t.get_text()]


# ---------------- field colourbar unit + sweep direction (coordinator round 2) ----------------

def test_field_colourbar_reads_in_kOe_for_large_fields_and_in_T_when_plotted_in_tesla():
    info = R._ordered_info([f"{v} kOe" for v in range(5, 75, 5)])
    assert info["unit"] == "kOe" and info["vmax"] == pytest.approx(70.0)
    info = R._ordered_info([f"{v} Oe" for v in range(100, 1400, 100)])
    assert info["unit"] == "Oe" and info["vmax"] == pytest.approx(1300.0)
    info = R._ordered_info([f"{v} kOe" for v in range(5, 75, 5)], field_unit="T")
    assert info["unit"] == "T" and info["vmax"] == pytest.approx(7.0)


def _mt_fig():
    r = _result("magnetization_vsm_multifield.dat")
    lab = lambda i, n: f"{(i // 2 + 1) * 5} kOe {'↑' if i % 2 == 0 else '↓'}"      # noqa: E731
    old = R._KIND["vsm_moment_t"]
    R._KIND["vsm_moment_t"] = dataclasses.replace(old, series=_fake(28, lab, (2.0, 300.0)))
    try:
        return R.render_kind(r, "vsm_moment_t", None, GlobalStyle())
    finally:
        R._KIND["vsm_moment_t"] = old


def test_sweep_direction_stays_visible_with_a_small_key():
    fig = _mt_fig()
    cb = [a for a in fig.axes if a.get_label() == "<colorbar>"]
    assert len(cb) == 1 and cb[0].get_ylabel() == "H (kOe)"
    ax = fig.axes[0]
    up = [ln for ln in ax.lines if ln.get_label().endswith("↑")]
    down = [ln for ln in ax.lines if ln.get_label().endswith("↓")]
    assert up and down
    look = lambda ln: (ln.get_marker(), ln.get_linestyle())                       # noqa: E731
    assert {look(ln) for ln in up}.isdisjoint({look(ln) for ln in down})
    # same field, same colour: the direction is carried by the marker / line style
    assert up[0].get_color() == down[0].get_color()
    leg = ax.get_legend()
    assert leg is not None and {t.get_text() for t in leg.get_texts()} >= {"↑", "↓"}


# ---------------- verify round (VERIFY-V1): A-D ----------------

def _example_fig(fname, kind):
    return R.render_kind(_result(fname), kind, None, GlobalStyle())


def test_fit_model_key_is_never_an_n_series_note():
    # A: Cp/T + 4 fit models; a free inside corner exists -> the key stays, at a smaller
    # font if needed, never "5 series"
    # D4: cp_fits="all" keeps the 4-model key this test is about (the default draws one)
    fig = R.render_kind(_result("heat_capacity_multifield.dat"), "cp_over_t",
                        PlotSpec(cp_fits="all"), GlobalStyle())
    st = GlobalStyle()
    _at(fig, round(st.width_mm / 25.4 * st.dpi), round(st.height_mm / 25.4 * st.dpi), st.dpi)
    fig.canvas.draw()
    leg = fig.axes[0].get_legend()
    assert leg is not None and leg.get_visible() and len(leg.get_texts()) == 5
    assert not [t for a in fig.axes for t in a.texts if t.get_gid() == R.LEGEND_SUMMARY_GID]
    _check(fig, EXPORT_MIN, "cp_over_t multifield export")


def test_twin_chi_key_becomes_a_field_colourbar_with_direction_and_axis_keys():
    # B: vsm_chi_t's 10 entries (5 fields x chi, 1/chi) -> colourbar H (kOe) + small key
    fig = _example_fig("magnetization_vsm_multifield.dat", "vsm_chi_t")
    st = GlobalStyle()
    _at(fig, round(st.width_mm / 25.4 * st.dpi), round(st.height_mm / 25.4 * st.dpi), st.dpi)
    fig.canvas.draw()
    cb = [a for a in fig.axes if a.get_label() == "<colorbar>"]
    # beside the plot, or on top of it when the twin axis already takes the width
    assert len(cb) == 1 and (cb[0].get_ylabel() or cb[0].get_xlabel()) == "H (kOe)"
    assert not [t for a in fig.axes for t in a.texts if t.get_gid() == R.LEGEND_SUMMARY_GID]
    leg = next(a.get_legend() for a in fig.axes if a.get_legend() is not None)
    texts = {t.get_text() for t in leg.get_texts()}
    assert {"↑", "↓"} <= texts and "1/χ" in texts
    _check(fig, EXPORT_MIN, "vsm_chi_t export")


@pytest.mark.parametrize("n", (30, 60))
def test_hc_multifield_colourbar_keeps_the_width_at_export_and_in_cards(n):
    # D: a colourbar costs at most what leaves the plot 60 % (export) / 50 % (cards)
    r = _result("heat_capacity_multifield.dat")
    old = R._KIND["hc_full_cp_t"]
    lab = lambda i, k: f"{(i + 1) * 5} kOe"                                         # noqa: E731
    R._KIND["hc_full_cp_t"] = dataclasses.replace(old, series=_fake(n, lab, (2.0, 300.0)))
    try:
        fig = R.render_kind(r, "hc_full_cp_t", None, GlobalStyle())
    finally:
        R._KIND["hc_full_cp_t"] = old
    st = GlobalStyle()
    _at(fig, round(st.width_mm / 25.4 * st.dpi), round(st.height_mm / 25.4 * st.dpi), st.dpi)
    _check(fig, EXPORT_MIN, f"hc_full_cp_t export N={n}")
    for size in CARDS:
        _at(fig, *size)
        _check(fig, CARD_MIN, f"hc_full_cp_t card {size} N={n}")


@pytest.mark.parametrize("n", (15, 60))
def test_ordered_colourbar_cards_keep_half_the_width(n):
    fig = _fig("ordered", n)
    _at(fig, 240, 280)
    _check(fig, CARD_MIN, f"ordered card 240 N={n}")
