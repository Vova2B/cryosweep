"""Figure options (0.8.0): fit colour, the rho(T) inset's channel, channel labels, marker
thinning and axes from zero. Synthetic fixtures and examples only."""
import matplotlib; matplotlib.use("Agg")   # set at import time
import json
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_hex

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.analyzers.hall import HallAnalyzer
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.render import render_kind
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.registry import build_default_registry

FIX = pathlib.Path(__file__).parent / "fixtures"
EX = pathlib.Path(__file__).resolve().parents[2] / "examples"
RED = to_hex("red")


def _rho(path):
    return analyze_file(load_dat(str(path)), RunConfig.load(probe_override="resistivity"),
                        build_default_registry())


def _sc_example():
    return analyze_file(load_dat(str(EX / "resistivity_superconductor.dat")),
                        RunConfig.load(), build_default_registry())


def _hall(path):
    return HallAnalyzer().analyze(load_dat(str(path)),
                                  RunConfig(hall={"hall_channel": 1, "thickness_mm": 0.5}))


def _fits(ax, gids=("fit",)):
    return [ln for ln in ax.lines if ln.get_gid() in gids]


def _data(ax):
    return [ln for ln in ax.lines if ln.get_gid() is None]


def _legend_handle(ax, text):
    leg = ax.get_legend()
    assert leg is not None
    for h, t in zip(leg.legend_handles, leg.get_texts()):
        if t.get_text() == text:
            return h
    raise AssertionError(f"no legend entry {text!r}")


# ---- 1a: fit colour ----

def test_1a_fit_hidden_on_its_own_markers_turns_red():
    # the defect: bridge 2's power-law fit is dashed in the series colour over that series'
    # own dense open markers, and cannot be seen
    fig = render_kind(_sc_example(), "resistivity_rho_t", PlotSpec())
    ax = fig.axes[0]
    fits = _fits(ax)
    assert fits and all(to_hex(f.get_color()) == RED for f in fits)
    assert to_hex(_legend_handle(ax, "power-law fit").get_color()) == RED
    # the data keep their colours
    assert all(to_hex(d.get_color()) != RED for d in _data(ax))
    plt.close(fig)


def test_1a_extrapolation_follows_its_fit():
    fig = render_kind(_rho(FIX / "act_synth.dat"), "resistivity_rho_t", PlotSpec())
    ax = fig.axes[0]
    fits = _fits(ax)
    ext = _fits(ax, ("fit-extrap",))
    assert fits and ext
    assert {to_hex(e.get_color()) for e in ext} <= {to_hex(f.get_color()) for f in fits}
    plt.close(fig)


def _hall_mixed():
    return HallAnalyzer().analyze(load_dat(str(EX / "hall_mixed_sweeps.dat")),
                                  RunConfig(hall={"hall_channel": 1, "thickness_mm": 0.07,
                                                  "longitudinal_channel": 2}))


def test_1a_visible_fit_keeps_its_series_colour():
    # sparse filled markers along a long fit line: the line shows between the markers, so it
    # is not "hidden" and keeps the series colour that ties it to its temperature
    fig = render_kind(_hall_mixed(), "hall_asym_vs_B")
    ax = fig.axes[0]
    fits, data = _fits(ax), _data(ax)
    assert fits
    assert {to_hex(f.get_color()) for f in fits} <= {to_hex(d.get_color()) for d in data}
    assert all(to_hex(f.get_color()) != RED for f in fits)
    plt.close(fig)


def test_1a_fit_colour_string_applies_to_every_fit():
    style = GlobalStyle(fit_color="green", robust_view=True)
    fig = render_kind(_sc_example(), "resistivity_rho_t", PlotSpec(), style)
    G = to_hex("green")
    axes = [fig.axes[0], *[a for a in fig.axes if a.get_label() == "inset"]]
    lines = [ln for a in axes for ln in _fits(a, ("fit", "fit-extrap"))]
    assert lines and all(to_hex(ln.get_color()) == G for ln in lines)
    plt.close(fig)


def test_1a_fit_colour_string_reaches_a_fixed_colour_inset_fit():
    # the inset fit is drawn grey by its renderer; a chosen fit colour still reaches it
    fig = render_kind(_rho(FIX / "act_synth.dat"), "resistivity_rho_t", PlotSpec(),
                      GlobalStyle(fit_color="green", width_mm=160, height_mm=120))
    inset = [a for a in fig.axes if a.get_label() == "inset"]
    assert inset, "act_synth is expected to carry the low-T inset on a large canvas"
    inset_fits = [ln for ln in inset[0].lines if getattr(ln, "_cryosweep_fit", False)]
    assert inset_fits and all(to_hex(ln.get_color()) == to_hex("green") for ln in inset_fits)
    plt.close(fig)


def test_1a_red_series_falls_back_to_black():
    # a hidden fit whose series is already red would stay invisible in red
    style = GlobalStyle(palette=["red", "red"])
    fig = render_kind(_sc_example(), "resistivity_rho_t", PlotSpec(), style)
    fits = _fits(fig.axes[0])
    assert fits and all(to_hex(f.get_color()) == "#000000" for f in fits)
    plt.close(fig)


# ---- CLI ----

def _cli(args, capsys):
    from cryosweep_cli.__main__ import main
    code = main(args)
    return code, json.loads(capsys.readouterr().out)


def test_1a_cli_fit_color_flag(tmp_path, capsys, monkeypatch):
    seen = {}
    import cryosweep_core.plotting.render as R
    real = R.render_kind

    def spy(res, kind, spec=None, style=None, overlay=None):
        seen["style"] = style
        return real(res, kind, spec, style, overlay)
    monkeypatch.setattr(R, "render_kind", spy)
    code, env = _cli(["plot", str(FIX / "act_synth.dat"), "--probe", "resistivity",
                      "--fit-color", "purple", "--out", str(tmp_path / "p")], capsys)
    assert code == 0, env
    assert seen["style"].fit_color == "purple"


def test_1a_cli_bad_fit_color_is_an_error(tmp_path, capsys):
    code, env = _cli(["plot", str(FIX / "act_synth.dat"), "--probe", "resistivity",
                      "--fit-color", "notacolour", "--out", str(tmp_path / "p")], capsys)
    assert code == 2 and env["status"] == "error"
    assert any("--fit-color" in e for e in env["errors"])


def test_1a_auto_colour_avoids_a_red_series():
    # the multifield low-T panel already has a red (130 kOe) series: a red fit on the 0 Oe
    # markers would read as that field, so the hidden fit turns black instead
    from cryosweep_core.plotting.fitcolor import _reddish
    r = analyze_file(load_dat(str(EX / "heat_capacity_multifield.dat")), RunConfig.load(),
                     build_default_registry())
    fig = render_kind(r, "hc_lowt_multifield", PlotSpec())
    ax = fig.axes[0]
    recoloured = [ln for ln in ax.lines if hasattr(ln, "_cryosweep_series_color")]
    assert recoloured
    assert all(to_hex(ln.get_color()) == "#000000" for ln in recoloured)
    assert any(_reddish(ln.get_color()) for ln in ax.lines if ln.get_gid() is None)
    plt.close(fig)


# ---- 1b: the rho(T) low-T inset names its channel and shows the fitted bridge ----

def _inset(fig):
    ins = [a for a in fig.axes if a.get_label() == "inset"]
    assert ins, "inset expected"
    return ins[0]


def _inset_label(iax):
    t = [t.get_text() for t in iax.texts if t.get_gid() == "inset-channel"]
    assert len(t) == 1, t
    # R9 round 7: the channel label carries the rho unit, "Ch2 (µΩ·cm)"; compare the names
    assert t[0].endswith("cm)"), t
    return t[0].rsplit(" (", 1)[0]


def _inset_data(iax):
    return [ln for ln in iax.lines if not getattr(ln, "_cryosweep_fit", False)
            and ln.get_gid() is None and ln.get_marker() not in ("None", "", None)]


def test_1b_inset_shows_the_fitted_bridge_and_names_it():
    # rho_weak_synth: only bridge 2 carries a drawn power-law fit (the SC example drops its
    # inset at 90x70 mm since the figure review: no spot clear of its data)
    r = _rho(FIX / "rho_weak_synth.dat")
    br = {b["channel"]: b for b in r.data["bridges"]}
    fig = render_kind(r, "resistivity_rho_t", PlotSpec())
    iax = _inset(fig)
    assert _inset_label(iax) == "Ch2"
    data = _inset_data(iax)
    assert len(data) == 1
    c2 = max(br[2]["rho_t_curves"], key=lambda c: len(c["temperature"]))
    lo_t = sorted(t for t in c2["temperature"] if t <= iax.get_xlim()[1])
    assert np.allclose(sorted(data[0].get_xdata()), lo_t)
    assert [ln for ln in iax.lines if getattr(ln, "_cryosweep_fit", False)]
    plt.close(fig)


def test_1b_inset_label_comes_from_the_channel_label_map():
    style = GlobalStyle(channel_labels={2: "Bar B"})
    fig = render_kind(_rho(FIX / "rho_weak_synth.dat"), "resistivity_rho_t", PlotSpec(), style)
    assert _inset_label(_inset(fig)) == "Bar B"
    plt.close(fig)


def test_1b_inset_shows_all_bridges_when_several_have_a_fit():
    fig = render_kind(_rho(FIX / "act_synth.dat"), "resistivity_rho_t", PlotSpec(),
                      GlobalStyle(width_mm=160, height_mm=120))
    iax = _inset(fig)
    assert _inset_label(iax) == "Ch1, Ch2"
    assert len(_inset_data(iax)) == 2
    plt.close(fig)


def test_1b_inset_shows_all_bridges_when_none_has_a_fit():
    import types
    T = list(np.linspace(2.0, 300.0, 150))
    def curve(scale):
        return {"held_field_oe": 0.0, "direction": 0, "n_points": len(T),
                "classification": "metallic", "temperature": T,
                "rho": [scale * (1e-5 + 1e-9 * t * t) for t in T]}
    d = {"probe": "resistivity", "capabilities": [], "bridges": [
        {"channel": 1, "rho_t_curves": [curve(1.0)], "rho_h_curves": []},
        {"channel": 3, "rho_t_curves": [curve(2.0)], "rho_h_curves": []}]}
    fig = render_kind(types.SimpleNamespace(data=d), "resistivity_rho_t", PlotSpec(),
                      GlobalStyle(width_mm=160, height_mm=120))
    iax = _inset(fig)
    assert _inset_label(iax) == "Ch1, Ch3"
    assert len(_inset_data(iax)) == 2
    plt.close(fig)


def test_1b_single_bridge_inset_still_names_its_channel():
    fig = render_kind(_rho(FIX / "bare_rho_synth.dat"), "resistivity_rho_t", PlotSpec(),
                      GlobalStyle(width_mm=160, height_mm=120))
    iax = _inset(fig)
    assert _inset_label(iax) == "Ch1"
    plt.close(fig)


# ---- 2a: channel labels (display only) ----

LAB = {1: "Sample A", 2: "Sample B"}


def _legend_texts(fig):
    out = []
    for a in fig.axes:
        leg = a.get_legend()
        if leg is not None:
            out += [t.get_text() for t in leg.get_texts()]
    for leg in fig.legends:
        out += [t.get_text() for t in leg.get_texts()]
    return out


def test_2a_default_keeps_ch_prefix():
    fig = render_kind(_sc_example(), "resistivity_rho_t", PlotSpec())
    texts = _legend_texts(fig)
    assert "Ch1 0 Oe" in texts and "Ch2 0 Oe" in texts
    plt.close(fig)


def test_2a_rho_t_legend_uses_channel_labels_and_keeps_bridge_colours():
    r = _sc_example()
    fig = render_kind(r, "resistivity_rho_t", PlotSpec(), GlobalStyle(channel_labels=LAB))
    ax = fig.axes[0]
    texts = _legend_texts(fig)
    assert "Sample A 0 Oe" in texts and "Sample B 0 Oe" in texts
    assert not [t for t in texts if t.startswith("Ch")]
    data = {ln.get_label(): ln.get_color() for ln in _data(ax)}
    # the Tc line of bridge 1 and the fit of bridge 2 still find their bridge's colour
    tc = [ln for ln in ax.lines if ln.get_gid() == "refline"]
    assert tc and to_hex(tc[0].get_color()) == to_hex(data["Sample A 0 Oe"])
    fit = _fits(ax)[0]
    paired = getattr(fit, "_cryosweep_series_color", fit.get_color())
    assert to_hex(paired) == to_hex(data["Sample B 0 Oe"])
    plt.close(fig)


def test_2a_single_channel_gets_its_label_as_a_prefix():
    r = analyze_file(load_dat(str(EX / "hall_temperature_dependence.dat")), RunConfig.load(),
                     build_default_registry())
    ch = r.data["bridges"][0]["channel"]
    fig = render_kind(r, "resistivity_rho_t", PlotSpec(),
                      GlobalStyle(channel_labels={ch: "Bar"}))
    assert "Bar 0 Oe" in _legend_texts(fig)
    plt.close(fig)


def test_2a_rho_t2_fit_labels_use_channel_labels():
    fig = render_kind(_rho(FIX / "act_synth.dat"), "resistivity_rho_t2", PlotSpec(),
                      GlobalStyle(channel_labels=LAB))
    texts = _legend_texts(fig)
    assert any(t.startswith("Sample A ") and "fit" in t for t in texts), texts
    assert not [t for t in texts if t.startswith("Ch")]
    plt.close(fig)


def test_2a_mr_legend_uses_channel_labels():
    fig = render_kind(_rho(FIX / "hall_synth.dat"), "resistivity_mr_pct", PlotSpec(),
                      GlobalStyle(channel_labels=LAB))
    texts = _legend_texts(fig)
    assert texts and not [t for t in texts if t.startswith("Ch")]
    assert any(t.startswith("Sample") for t in texts)
    plt.close(fig)


def test_2a_ordered_family_survives_long_labels():
    # one bridge, 14 temperatures: an ordered family keyed by a colourbar. A channel label
    # longer than the ordered-label parse allows must not turn it back into a 14-entry legend
    temps = (2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0, 70.0, 100.0, 150.0, 200.0, 300.0)

    class R:
        data = {"probe": "resistivity", "bridges": [{"channel": 1, "rho_t_curves": [],
                "rho_h_curves": [{"held_temp_k": t, "direction": 0, "n_points": 3,
                                  "rho_zero_field": 1e-4, "mr_percent_at_max_field": 5.0,
                                  "max_abs_field_oe": 9e4, "low_confidence": False,
                                  "directions": [1], "field": [-9e4, 0.0, 9e4],
                                  "rho": [1.1e-4, 1e-4, 1.2e-4]} for t in temps]}]}
    plain = render_kind(R(), "resistivity_mr_pct", PlotSpec())
    assert getattr(plain, "_cryosweep_cbar", None) is not None
    fig = render_kind(R(), "resistivity_mr_pct", PlotSpec(),
                      GlobalStyle(channel_labels={1: "Long sample name"}))
    assert getattr(fig, "_cryosweep_cbar", None) is not None
    assert [ln.get_label() for ln in _data(fig.axes[0])][0] == "Long sample name 2.0 K"
    plt.close(plain); plt.close(fig)


def test_2a_hall_legend_uses_the_hall_channel_label():
    fig = render_kind(_hall_mixed(), "hall_asym_vs_B", PlotSpec(),
                      GlobalStyle(channel_labels=LAB))
    texts = _legend_texts(fig)
    # one channel: named once, as the first (text-only) entry; the temperatures stay short
    assert texts and texts[0] == "Sample A", texts
    assert not [t for t in texts[1:] if "Sample" in t]
    # the heading takes no slot of the colour cycle: the series keep their default colours
    plain = render_kind(_hall_mixed(), "hall_asym_vs_B", PlotSpec())
    assert [to_hex(d.get_color()) for d in _data(fig.axes[0])] ==         [to_hex(d.get_color()) for d in _data(plain.axes[0])]
    plt.close(fig); plt.close(plain)


def test_2a_cli_channel_label_is_display_only(tmp_path, capsys, monkeypatch):
    seen = {}
    import cryosweep_core.plotting.render as R
    real = R.render_kind

    def spy(res, kind, spec=None, style=None, overlay=None):
        seen["style"] = style
        return real(res, kind, spec, style, overlay)
    monkeypatch.setattr(R, "render_kind", spy)
    code, env = _cli(["plot", str(FIX / "act_synth.dat"), "--probe", "resistivity",
                      "--channel-label", "1=Zeta one", "--channel-label", "2=Zeta two",
                      "--out", str(tmp_path / "p")], capsys)
    assert code == 0, env
    assert seen["style"].channel_labels == {1: "Zeta one", 2: "Zeta two"}
    assert "Zeta" not in json.dumps(env)


def test_2a_cli_bad_channel_label_is_an_error(tmp_path, capsys):
    code, env = _cli(["plot", str(FIX / "act_synth.dat"), "--probe", "resistivity",
                      "--channel-label", "two=x", "--out", str(tmp_path / "p")], capsys)
    assert code == 2 and env["status"] == "error"


def test_2a_channel_labels_never_reach_exports(tmp_path):
    from cryosweep_core.io.export import export_result
    r = _rho(FIX / "act_synth.dat")
    plt.close(render_kind(r, "resistivity_rho_t", PlotSpec(),
                          GlobalStyle(channel_labels={1: "Zeta one"})))
    export_result(r, tmp_path / "run")
    for p in tmp_path.glob("run*"):
        assert b"Zeta" not in p.read_bytes()
    assert "Zeta" not in json.dumps(r.data, default=str)


# ---- 4a: marker thinning (markers only) ----

def _xy(ln):
    return np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)


def test_4a_thin_shows_every_nth_marker_and_keeps_all_data():
    r = _hall_mixed()
    base = render_kind(r, "hall_asym_vs_B", PlotSpec())
    thin = render_kind(r, "hall_asym_vs_B", PlotSpec(thin=3))
    bd, td = _data(base.axes[0]), _data(thin.axes[0])
    assert len(bd) == len(td) and td
    for b, t in zip(bd, td):
        assert t.get_markevery() == 3 and b.get_markevery() is None
        assert np.array_equal(_xy(b)[0], _xy(t)[0]) and np.array_equal(_xy(b)[1], _xy(t)[1])
    bf, tf = _fits(base.axes[0]), _fits(thin.axes[0])
    assert len(bf) == len(tf) and tf
    for b, t in zip(bf, tf):                       # fits: every point, no thinning
        assert t.get_markevery() is None
        assert np.allclose(_xy(b)[0], _xy(t)[0]) and np.allclose(_xy(b)[1], _xy(t)[1])
    plt.close(base); plt.close(thin)


def test_4a_thin_is_generic():
    fig = render_kind(_rho(FIX / "act_synth.dat"), "resistivity_rho_t", PlotSpec(thin=4))
    assert all(ln.get_markevery() == 4 for ln in _data(fig.axes[0]))
    plt.close(fig)


def test_4a_thin_must_be_at_least_two():
    with pytest.raises(Exception):
        PlotSpec(thin=1)


def test_4a_cli_flag_reaches_the_spec(tmp_path, capsys, monkeypatch):
    seen = {}
    import cryosweep_core.plotting.render as R
    real = R.render_kind

    def spy(res, kind, spec=None, style=None, overlay=None):
        seen["spec"] = spec
        return real(res, kind, spec, style, overlay)
    monkeypatch.setattr(R, "render_kind", spy)
    code, env = _cli(["plot", str(FIX / "act_synth.dat"), "--probe", "resistivity",
                      "--thin", "3", "--out", str(tmp_path / "p")], capsys)
    assert code == 0, env
    assert seen["spec"].thin == 3


def test_4a_cli_flag_applies_to_every_kind_with_all(tmp_path, capsys, monkeypatch):
    specs = []
    import cryosweep_core.plotting.export as E
    real = E.render_kind

    def spy(res, kind, spec=None, style=None, overlay=None):
        specs.append(spec)
        return real(res, kind, spec, style, overlay)
    monkeypatch.setattr(E, "render_kind", spy)
    code, env = _cli(["plot", str(FIX / "act_synth.dat"), "--probe", "resistivity", "--all",
                      "--thin", "2", "--out", str(tmp_path / "p")], capsys)
    assert code == 0, env
    assert specs and all(s.thin == 2 for s in specs)


# ---- 4b: axes from zero for one-signed data ----

def test_4b_default_leaves_limits_alone():
    r = _rho(FIX / "act_synth.dat")
    a = render_kind(r, "resistivity_rho_t", PlotSpec()).axes[0]
    assert a.get_ylim()[0] != 0.0 and a.get_xlim()[0] != 0.0


def test_4b_nonnegative_data_start_at_zero():
    r = _rho(FIX / "act_synth.dat")
    ax = render_kind(r, "resistivity_rho_t", PlotSpec(axes_from_zero="xy")).axes[0]
    assert ax.get_ylim()[0] == 0.0 and ax.get_xlim()[0] == 0.0
    ax = render_kind(r, "resistivity_rho_t", PlotSpec(axes_from_zero="y")).axes[0]
    assert ax.get_ylim()[0] == 0.0 and ax.get_xlim()[0] != 0.0


def test_4b_nonpositive_data_end_at_zero(hall_synth_path):
    ax = render_kind(_hall(hall_synth_path), "hall_asym_vs_B",
                     PlotSpec(axes_from_zero="xy")).axes[0]
    ys = np.concatenate([_xy(ln)[1] for ln in _data(ax)])
    assert (ys <= 0).all()
    assert ax.get_ylim()[1] == 0.0 and ax.get_xlim()[0] == 0.0


def test_4b_two_signed_data_are_untouched():
    r = _hall_mixed()
    a = render_kind(r, "hall_asym_vs_B", PlotSpec()).axes[0]
    b = render_kind(r, "hall_asym_vs_B", PlotSpec(axes_from_zero="y")).axes[0]
    ys = np.concatenate([_xy(ln)[1] for ln in _data(b)])
    assert ys.min() < 0 < ys.max()
    assert a.get_ylim() == b.get_ylim()


def test_4b_an_explicit_limit_wins():
    r = _rho(FIX / "act_synth.dat")
    ax = render_kind(r, "resistivity_rho_t", PlotSpec(axes_from_zero="xy", ymin=50.0,
                                                      xmin=5.0)).axes[0]
    assert ax.get_ylim()[0] == 50.0 and ax.get_xlim()[0] == 5.0


def test_4b_cli_flag_reaches_the_spec(tmp_path, capsys, monkeypatch):
    seen = {}
    import cryosweep_core.plotting.render as R
    real = R.render_kind

    def spy(res, kind, spec=None, style=None, overlay=None):
        seen["spec"] = spec
        return real(res, kind, spec, style, overlay)
    monkeypatch.setattr(R, "render_kind", spy)
    code, env = _cli(["plot", str(FIX / "act_synth.dat"), "--probe", "resistivity",
                      "--axes-from-zero", "xy",
                      "--out", str(tmp_path / "p")], capsys)
    assert code == 0, env
    assert seen["spec"].axes_from_zero == "xy"


def test_4b_cli_rejects_a_bad_value(tmp_path, capsys):
    from cryosweep_cli.__main__ import main
    with pytest.raises(SystemExit):
        main(["plot", str(FIX / "act_synth.dat"), "--axes-from-zero", "z",
              "--out", str(tmp_path / "p")])


# ---- figure review: the legend and the inset never sit on the data ----

def _points_under(fig):
    """Data points (display px) under the legend box and under the inset (frame plus its
    tick labels), measured on the drawn figure at its export size."""
    fig.canvas.draw()
    rd = fig.canvas.get_renderer()
    ax = fig.axes[0]
    pts = np.concatenate([ax.transData.transform(np.column_stack(
        [np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)]))
        for ln in _data(ax)])
    pts = pts[np.isfinite(pts).all(axis=1)]
    boxes = {}
    leg = ax.get_legend()
    if leg is not None and leg.get_visible():
        boxes["legend"] = leg.get_window_extent(rd)
    for a in fig.axes:
        if a.get_label() == "inset" and a.get_visible():
            boxes["inset"] = a.get_tightbbox(rd)
    return {k: int(((pts[:, 0] >= b.x0) & (pts[:, 0] <= b.x1)
                    & (pts[:, 1] >= b.y0) & (pts[:, 1] <= b.y1)).sum())
            for k, b in boxes.items()}


@pytest.mark.parametrize("style", [
    GlobalStyle(robust_view=True),
    GlobalStyle(robust_view=True, channel_labels={1: "Sample A", 2: "Sample B"}),
    GlobalStyle(),
], ids=["robust", "robust-labels", "default"])
def test_legend_and_inset_cover_no_data_on_the_sc_example(style):
    fig = render_kind(_sc_example(), "resistivity_rho_t", PlotSpec(), style)
    under = _points_under(fig)
    assert under.get("legend", 0) == 0, under
    assert under.get("inset", 0) == 0, under
    plt.close(fig)


def test_inset_has_no_ylabel_the_main_axis_carries_the_unit():
    fig = render_kind(_rho(FIX / "act_synth.dat"), "resistivity_rho_t", PlotSpec(),
                      GlobalStyle(width_mm=160, height_mm=120))
    assert _inset(fig).get_ylabel() == ""
    assert "Ω·cm" in fig.axes[0].get_ylabel()
    plt.close(fig)


def test_2a_hall_raw_vs_asym_grouped_legend_uses_the_channel_label():
    fig = render_kind(_hall_mixed(), "hall_raw_vs_asym", PlotSpec(),
                      GlobalStyle(channel_labels=LAB))
    texts = _legend_texts(fig)
    assert texts and texts[0] == "Sample A", texts
    assert not [t for t in texts[1:] if "Sample" in t]
    plain = _legend_texts(render_kind(_hall_mixed(), "hall_raw_vs_asym", PlotSpec()))
    assert not [t for t in plain if t.startswith("Sample")]
    plt.close(fig)


def test_dropped_inset_leaves_no_empty_headroom():
    # figure review 2: with the inset dropped, the axis must end near the data, not ~40 % above
    # it. (The headroom came from the robust view, whose per-line envelope reached past the
    # data; a robust view only ever narrows.)
    fig = render_kind(_sc_example(), "resistivity_rho_t", PlotSpec(),
                      GlobalStyle(robust_view=True))
    ax = fig.axes[0]
    assert not [a for a in fig.axes if a.get_label() == "inset"]
    ys = np.concatenate([_xy(ln)[1] for ln in _data(ax)])
    ys = ys[np.isfinite(ys)]
    lo, hi = ax.get_ylim()
    assert hi <= ys.max() + 0.10 * (hi - lo), (lo, hi, ys.max())
    plt.close(fig)


def test_1b_inset_follows_the_series_the_user_shows():
    """The inset names a channel, so that channel's checkbox owns it: with Ch2 unchecked the
    inset must not still draw and name Ch2 (GUI strip-ownership invariant, figure review)."""
    from cryosweep_core.plotting.catalog import get_kind
    res = _rho(EX / "resistivity_superconductor.dat")
    ser = [s for s in get_kind("resistivity_rho_t").series(res) if s.default_on]
    for hidden in ser:
        shown = [s.key for s in ser if s is not hidden]
        fig = render_kind(res, "resistivity_rho_t", PlotSpec(curves=shown), GlobalStyle())
        hidden_ch = hidden.group.split()[-1]
        for a in fig.axes:
            if a.get_label() == "inset":
                names = [t.get_text() for t in a.texts if t.get_gid() == "inset-channel"]
                assert all(f"Ch{hidden_ch}" not in n for n in names), (hidden.key, names)
        plt.close(fig)
