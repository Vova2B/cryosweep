"""P4: opt-in rho vs T^2 fit inset on resistivity_rho_t2 (PlotSpec.fit_inset, default OFF).

The inset shows rho against T^2 over [0, (1.3 T_fit,max)^2]: the data in that range, the
rho = rho0 + beta T^2 fit over its window and its extrapolation to T^2 = 0 (the intercept is
rho0). A declined or absent fit draws no inset and says so; the option counts as acted on only
once the inset axes exist. Default OFF keeps every existing figure as it was.

Synthetic fixtures and examples only.
"""
import copy
import io
import json
import pathlib
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting import options as O
from cryosweep_core.plotting.acted import TRACKED, track
from cryosweep_core.plotting.presets import load_store
from cryosweep_core.plotting.render import render_kind
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.registry import build_default_registry

ROOT = pathlib.Path(__file__).resolve().parents[2]
FIX = pathlib.Path(__file__).parent / "fixtures"
EX = ROOT / "examples"
KIND = "resistivity_rho_t2"
WARN = "fit_inset: no ρ = ρ₀ + βT² fit on this file; inset not drawn"
BIG = GlobalStyle(dpi=60, width_mm=160, height_mm=120)


def _res(path):
    return analyze_file(load_dat(str(path)), RunConfig.load(probe_override="resistivity"),
                        build_default_registry())


def _fl():          # two bridges, each with an accepted rho0 + beta T^2 fit (2..30 K)
    return _res(FIX / "act_synth.dat")


def _declined():    # the same file, every T^2 fit flagged rho0_unresolved (a decline)
    r = copy.deepcopy(_fl())
    for b in r.data["bridges"]:
        f = b["rho_t2_linear"]
        f["quality_flags"] = list(f.get("quality_flags") or []) + ["rho0_unresolved"]
    return r


def _insets(fig):
    return [a for a in fig.axes if a.get_label() == "inset"]


def _render(res, spec, style=BIG):
    with track() as seen, warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fig = render_kind([res], KIND, spec, style)
    return fig, seen, [str(w.message) for w in rec]


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


# ---- the key ----------------------------------------------------------------------------

def test_spec_default_is_off():
    assert PlotSpec().fit_inset is False


def test_option_registered_layout_only_on_rho_t2():
    o = O.BY_NAME["spec.fit_inset"]
    assert o.kinds == (KIND,)
    assert o.cli == ()
    assert o.layout_only
    assert "spec.fit_inset" in TRACKED


def test_old_preset_without_the_key_loads_off(tmp_path):
    p = tmp_path / "old.json"
    p.write_text(json.dumps({
        "version": 1,
        "last_used": {"resistivity": {"plots": [
            {"kind": KIND, "spec": {"lowt_inset": True, "annotation": True}}]}},
        "presets": [{"name": "all", "probe": "resistivity", "layout": {"plots": [
            {"kind": KIND, "spec": {"lowt_inset": True}}]}}],
    }))
    store = load_store(p)
    assert store.last_used["resistivity"].plots[0].spec.fit_inset is False
    assert store.presets[0].layout.plots[0].spec.fit_inset is False


# ---- drawn ------------------------------------------------------------------------------

def test_inset_drawn_when_on_and_fit_present():
    fig, seen, msgs = _render(_fl(), PlotSpec(fit_inset=True))
    ins = _insets(fig)
    assert len(ins) == 1, [a.get_label() for a in fig.axes]
    iax = ins[0]
    hi = max(b["rho_t2_linear"]["fit_range"][1] for b in _fl().data["bridges"])
    x0, x1 = iax.get_xlim()
    assert x0 == pytest.approx(0.0, abs=1e-9)
    assert x1 == pytest.approx((1.3 * hi) ** 2, rel=1e-6)
    fits = [ln for ln in iax.get_lines() if ln.get_gid() == "fit"]
    extr = [ln for ln in iax.get_lines() if ln.get_gid() == "fit-extrap"]
    data = [ln for ln in iax.get_lines() if ln.get_gid() not in ("fit", "fit-extrap")]
    assert len(fits) == 2 and len(extr) == 2 and data
    for ln in extr:                                  # reaches T^2 = 0: the intercept is rho0
        assert float(np.min(ln.get_xdata())) == pytest.approx(0.0, abs=1e-9)
    for ln in data:                                  # only points inside the inset range
        assert float(np.max(ln.get_xdata())) <= x1 + 1e-9
    assert "spec.fit_inset" in seen
    assert WARN not in msgs
    plt.close(fig)


def test_inset_uses_the_fit_values():
    fig, _, _ = _render(_fl(), PlotSpec(fit_inset=True))
    iax = _insets(fig)[0]
    b = _fl().data["bridges"][0]
    p = b["rho_t2_linear"]["params"]
    factor = getattr(iax, "_cryosweep_rho_factor")
    ext = [ln for ln in iax.get_lines() if ln.get_gid() == "fit-extrap"]
    y0 = sorted(float(np.asarray(ln.get_ydata())[np.argmin(ln.get_xdata())]) for ln in ext)
    want = sorted(bb["rho_t2_linear"]["params"]["rho0"] * factor
                  for bb in _fl().data["bridges"])
    assert y0 == pytest.approx(want, rel=1e-9)
    assert p["beta"] > 0
    plt.close(fig)


# ---- not drawn --------------------------------------------------------------------------

def test_declined_fit_draws_no_inset_and_warns():
    fig, seen, msgs = _render(_declined(), PlotSpec(fit_inset=True))
    assert _insets(fig) == []
    assert WARN in msgs
    assert "spec.fit_inset" not in seen
    plt.close(fig)


def test_absent_fit_draws_no_inset_and_warns():
    fig, seen, msgs = _render(_res(EX / "resistivity_semiconductor.dat"), PlotSpec(fit_inset=True))
    assert _insets(fig) == []
    assert WARN in msgs
    assert "spec.fit_inset" not in seen
    plt.close(fig)


def test_off_by_default_no_inset_no_warning_not_acted():
    fig, seen, msgs = _render(_fl(), PlotSpec())
    assert _insets(fig) == []
    assert WARN not in msgs
    assert "spec.fit_inset" not in seen
    plt.close(fig)


def test_style_insets_off_wins_and_is_not_acted():
    fig, seen, _ = _render(_fl(), PlotSpec(fit_inset=True),
                           BIG.model_copy(update={"insets": False}))
    assert _insets(fig) == []
    assert "spec.fit_inset" not in seen
    plt.close(fig)


def test_too_small_canvas_drops_with_note_and_is_not_acted():
    fig, seen, msgs = _render(_fl(), PlotSpec(fit_inset=True),
                              GlobalStyle(dpi=60, width_mm=40, height_mm=30))
    assert _insets(fig) == []
    notes = [t.get_text() for t in fig.axes[0].texts if t.get_gid() == "inset_note"]
    # said on the figure, or (r2: no room for the note either) in the warning
    assert ((notes and notes[0].startswith("fit inset omitted"))
            or any(m.startswith("fit_inset: inset omitted (too small for") for m in msgs)),         (notes, msgs)
    assert "spec.fit_inset" not in seen
    plt.close(fig)


# ---- default OFF changes nothing --------------------------------------------------------

@pytest.mark.parametrize("style", [GlobalStyle(dpi=60), BIG])
def test_default_off_is_pixel_identical(style):
    base = _png(render_kind([_fl()], KIND, PlotSpec(), style))
    off = _png(render_kind([_fl()], KIND, PlotSpec(fit_inset=False), style))
    gated = _png(render_kind([_fl()], KIND, PlotSpec(fit_inset=True),
                             style.model_copy(update={"insets": False})))
    assert base == off == gated


def test_inset_leaves_the_host_series_look_alone():
    # the shared inset placement settled the T-dependent role on the host before its x label
    # existed; on the T^2 axis (no role) that restyled the main points (open, larger markers)
    def look(fig):
        return [(ln.get_marker(), ln.get_markersize(), str(ln.get_markerfacecolor()),
                 ln.get_linestyle()) for ln in fig.axes[0].get_lines() if ln.get_gid() is None]
    off = render_kind([_fl()], KIND, PlotSpec(), BIG)
    on = render_kind([_fl()], KIND, PlotSpec(fit_inset=True), BIG)
    assert _insets(on) and look(on) == look(off)
    plt.close(off); plt.close(on)


def test_fit_line_switched_off_draws_no_inset_and_says_why():
    fig, seen, msgs = _render(_fl(), PlotSpec(fit_inset=True, fit_lines=("power_law",)))
    assert _insets(fig) == []
    assert any(m.startswith("fit_inset: the ρ = ρ₀ + βT² fit line is switched off") for m in msgs)
    assert WARN not in msgs and "spec.fit_inset" not in seen
    plt.close(fig)


def test_dropped_note_does_not_collapse_a_small_canvas():
    # one long note line ("fit inset omitted (too small for 7 pt text)") is wider than a
    # 50 mm canvas's axes and collapsed the layout; the note now keeps the reason on line 2
    one = _res(FIX / "bare_rho_synth.dat")
    st = GlobalStyle(dpi=60, width_mm=50, height_mm=40, font_family="DejaVu Serif")
    off = render_kind([one], KIND, PlotSpec(), st)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        on = render_kind([one], KIND, PlotSpec(fit_inset=True), st)
    assert not any("collapsed" in str(w.message) for w in rec)
    w_off = off.axes[0].get_position().width
    w_on = on.axes[0].get_position().width
    assert w_on >= 0.8 * w_off, (w_on, w_off)
    assert ([t.get_text() for t in on.axes[0].texts if t.get_gid() == "inset_note"]
            or any(str(w.message).startswith("fit_inset: inset omitted") for w in rec))
    plt.close(off); plt.close(on)


# ---- r2 (coordinator review of the sheet) -----------------------------------------------

def _shown_tick_boxes(fig, iax, axis):
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    out = []
    for tk in getattr(iax, f"{axis}axis").get_major_ticks():
        for lab in (tk.label1, tk.label2):
            if lab.get_visible() and lab.get_text():
                out.append(lab.get_window_extent(rend))
    return out


@pytest.mark.parametrize("style", [GlobalStyle(dpi=100),
                                   GlobalStyle(dpi=100, size_preset="paper-1col")],
                         ids=["default", "paper-1col"])
@pytest.mark.parametrize("fixture", ["act_synth.dat", "bare_rho_synth.dat"])
def test_inset_tick_labels_keep_apart(style, fixture):
    # the 1-channel sheet printed "250 500 750" with no gap between the labels
    fig = render_kind([_res(FIX / fixture)], KIND, PlotSpec(fit_inset=True), style)
    ins = _insets(fig)
    assert ins, "the fit inset must be drawn at default and paper-1col (verify D3)"
    gap = 2.0 * fig.dpi / 72.0        # at least 2 pt between neighbouring labels
    for axis in ("x", "y"):
        boxes = _shown_tick_boxes(fig, ins[0], axis)
        assert 2 <= len(boxes) <= 3 or axis == "y", (axis, len(boxes))
        for i, a in enumerate(boxes):
            for b in boxes[i + 1:]:
                if axis == "x":
                    sep = max(b.x0 - a.x1, a.x0 - b.x1)
                else:
                    sep = max(b.y0 - a.y1, a.y0 - b.y1)
                assert sep >= gap, (axis, a, b)
    # no y label on the row of the x labels ("50" beside "500" read as one number)
    xb, yb = _shown_tick_boxes(fig, ins[0], "x"), _shown_tick_boxes(fig, ins[0], "y")
    frame = ins[0].get_window_extent(fig.canvas.get_renderer())
    if xb and all(frame.y0 <= b.y0 for b in xb):          # x labels inside the frame
        top = max(b.y1 for b in xb)
        inner = [b for b in yb if frame.x0 <= b.x0 and b.x1 <= frame.x1]   # y labels inside
        assert all(b.y0 >= top for b in inner), (xb, inner)
    plt.close(fig)


@pytest.mark.parametrize("style", [
    GlobalStyle(dpi=100, width_mm=50, height_mm=40, font_family="DejaVu Serif"),
    GlobalStyle(dpi=100, width_mm=45, height_mm=35)], ids=["50x40-serif", "45x35"])
def test_small_canvas_note_never_squashes_the_plot(style):
    # K2's height guard: the on-figure "omitted" note may cost at most 1 - 0.75 of the plot
    # height; beyond that it is dropped and only the warning says the inset was left out
    from cryosweep_core.plotting.render import LEGEND_BELOW_KEEP_H
    one = _res(FIX / "bare_rho_synth.dat")
    off = render_kind([one], KIND, PlotSpec(), style)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        on = render_kind([one], KIND, PlotSpec(fit_inset=True), style)
    for f in (off, on):
        f.canvas.draw()
    rend_off, rend_on = off.canvas.get_renderer(), on.canvas.get_renderer()
    h_off = off.axes[0].get_window_extent(rend_off).height
    h_on = on.axes[0].get_window_extent(rend_on).height
    assert h_on >= LEGEND_BELOW_KEEP_H * h_off, (h_on, h_off)
    notes = [t for t in on.axes[0].texts if t.get_gid() == "inset_note" and t.get_visible()]
    msgs = [str(w.message) for w in rec]
    if not notes:
        assert any(m.startswith("fit_inset: inset omitted (too small for") for m in msgs), msgs
    assert _insets(on) == []
    plt.close(off); plt.close(on)



# ---- r3 (independent verify: D1 warnings reach the CLI and GUI; D2 no-inset = off) -----

SMALL = [("50x40-serif", dict(width_mm=50, height_mm=40, font_family="DejaVu Serif")),
         ("45x35", dict(width_mm=45, height_mm=35))]


def _png_saved(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    return buf.getvalue()


@pytest.mark.parametrize("dpi", [None, 100], ids=["dpi-default", "dpi100"])
@pytest.mark.parametrize("size,kw", SMALL, ids=[n for n, _ in SMALL])
@pytest.mark.parametrize("fixture", ["bare_rho_synth.dat", "act_synth.dat"], ids=["1ch", "2ch"])
def test_small_canvas_on_is_off_or_keeps_the_plot(fixture, size, kw, dpi):
    # D2: the inset not drawn and no note on the figure -> the PNG is byte-identical to the
    # fit_inset-off figure; the note kept -> the plot keeps >= 0.75 of its off height, measured
    # on the saved figure (as the verifier measured it)
    from cryosweep_core.plotting.render import LEGEND_BELOW_KEEP_H
    res = _res(FIX / fixture)
    st = GlobalStyle(**kw) if dpi is None else GlobalStyle(dpi=dpi, **kw)
    off = render_kind([res], KIND, PlotSpec(), st)
    on = render_kind([res], KIND, PlotSpec(fit_inset=True), st)
    b_off, b_on = _png_saved(off), _png_saved(on)
    assert _insets(on) == []
    note = [t for t in on.axes[0].texts if t.get_gid() == "inset_note" and t.get_visible()]
    if note:
        h_off = off.axes[0].get_window_extent(off.canvas.get_renderer()).height
        h_on = on.axes[0].get_window_extent(on.canvas.get_renderer()).height
        assert h_on >= LEGEND_BELOW_KEEP_H * h_off, (h_on / h_off)
    else:
        assert b_on == b_off
    plt.close(off); plt.close(on)


@pytest.mark.parametrize("case", ["declined", "absent", "line_off"])
def test_no_inset_cases_are_byte_identical_to_off(case):
    res = {"declined": _declined, "absent": lambda: _res(EX / "resistivity_semiconductor.dat"),
           "line_off": _fl}[case]()
    extra = {"fit_lines": ("power_law",)} if case == "line_off" else {}
    off = render_kind([res], KIND, PlotSpec(**extra), BIG)
    on = render_kind([res], KIND, PlotSpec(fit_inset=True, **extra), BIG)
    assert _png_saved(on) == _png_saved(off)
    plt.close(off); plt.close(on)


# D1: every "inset not drawn" case reaches the CLI warnings[] and the GUI card
_CASES = {
    "declined": ("fl", None, "fit_inset: no ρ = ρ₀ + βT² fit on this file"),
    "absent": ("semi", None, "fit_inset: no ρ = ρ₀ + βT² fit on this file"),
    "line_off": ("fl", None, "fit_inset: the ρ = ρ₀ + βT² fit line is switched off"),
    "too_small": ("fl1", {"width_mm": 60, "height_mm": 50}, "fit_inset: inset omitted (too small"),
    "note_dropped": ("fl1", {"width_mm": 45, "height_mm": 35},
                     "fit_inset: inset omitted (too small"),
}
_FILES = {"fl": FIX / "act_synth.dat", "fl1": FIX / "bare_rho_synth.dat",
          "semi": EX / "resistivity_semiconductor.dat"}


def _decline_every_t2_fit(monkeypatch):
    from cryosweep_core.analyzers import resistivity as R
    orig = R.RhoT2FermiLiquidModel.fit

    def fit(self, *a, **k):
        f = orig(self, *a, **k)
        f.quality_flags = list(f.quality_flags or []) + ["rho0_unresolved"]
        return f
    monkeypatch.setattr(R.RhoT2FermiLiquidModel, "fit", fit)


@pytest.mark.parametrize("case", list(_CASES))
def test_fit_inset_warning_reaches_the_cli_envelope(case, tmp_path, capsys, monkeypatch):
    from cryosweep_cli.__main__ import main
    fx, size, want = _CASES[case]
    if case == "declined":
        _decline_every_t2_fit(monkeypatch)
    spec = {"fit_inset": True}
    if case == "line_off":
        spec["fit_lines"] = ["power_law"]
    lay = tmp_path / "lay.json"
    lay.write_text(json.dumps({"plots": [{"kind": KIND, "spec": spec}]}), encoding="utf-8")
    argv = ["plot", str(_FILES[fx]), "--probe", "resistivity", "--plot-kind", KIND,
            "--layout-file", str(lay), "--out", str(tmp_path / "o")]
    if size:
        sty = tmp_path / "st.json"
        sty.write_text(json.dumps(size), encoding="utf-8")
        argv += ["--style-file", str(sty)]
    try:
        main(argv)
    except SystemExit:
        pass
    env = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert any(w.startswith(want) for w in env["warnings"]), env["warnings"]
    if case == "note_dropped":
        assert any("no room for the note" in w for w in env["warnings"]), env["warnings"]


def test_fit_inset_warnings_are_option_warnings():
    # the GUI card shows render warnings that start with OPTION_WARNING_PREFIXES
    from cryosweep_core.plotting.options import OPTION_WARNING_PREFIXES
    for _fx, _sz, want in _CASES.values():
        assert want.startswith(OPTION_WARNING_PREFIXES), want
