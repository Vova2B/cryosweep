"""O7f2 (review F4 + F5): readable axes on near-constant data, and fits / uncertainty drawn
honestly -- only what the result contains.

F4: a near-constant quantity (small but non-zero relative span) must look constant: no
offset header, a sensible tick count, a padded view; and the Hall R_H/n twin must not be
squeezed by its tick labels.
F5: unique legend labels (channel named when several), a fit drawn above its data with its
window shown, the kappa_ph power-law line on the kappa decomposition, sigma bars where the
result publishes a sigma, and the CW fit window + fitted field block on 1/chi."""
from functools import lru_cache
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

from cryosweep_core.io.loader import load_dat
from cryosweep_core.config import RunConfig
from cryosweep_core.registry import build_default_registry
from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.plotting.render import render_kind
from cryosweep_core.plotting.spec import GlobalStyle

EX = Path(__file__).resolve().parents[2] / "examples"
_REG = build_default_registry()
_HALL = {"hall_channel": 1, "thickness_mm": 0.5}


@lru_cache(maxsize=None)
def _res(fname, tag=""):
    kw = {}
    if tag == "hall":
        kw = {"probe_override": "hall", "hall": _HALL}
    elif tag == "hallL":
        kw = {"probe_override": "hall", "hall": {**_HALL, "longitudinal_channel": 2}}
    elif tag == "hall_tdep":
        kw = {"probe_override": "hall_tdep", "hall": _HALL}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return analyze_file(load_dat(str(EX / fname)), RunConfig.load(**kw) if kw else
                            RunConfig.load(), _REG)


def _render(fname, tag, kind):
    fig = render_kind(_res(fname, tag), kind, None, GlobalStyle())
    fig.canvas.draw()
    return fig


def _tick_labels(axis):
    lo, hi = sorted(axis.get_view_interval())
    out = []
    for minor in (False, True):
        out += [t.get_text() for t, v in zip(axis.get_ticklabels(minor=minor),
                                             axis.get_ticklocs(minor=minor))
                if t.get_text() and lo <= v <= hi]
    return out


# ---------------------------------------------------------------- F4 -----------------------
_NEAR_CONST = [("hall_field_sweeps.dat", "hallL", "hall_mobility_t"),
               ("hall_field_sweeps.dat", "hall", "hall_n_t"),
               ("hall_field_sweeps.dat", "hall", "hall_rh_t"),
               ("hall_field_sweeps.dat", "hall", "hall_rh_n_twin")]


@pytest.mark.parametrize("fname,tag,kind", _NEAR_CONST)
def test_near_constant_axis_is_readable(fname, tag, kind):
    fig = _render(fname, tag, kind)
    for ax in fig.axes:
        ya = ax.yaxis
        assert not getattr(ya.get_major_formatter(), "offset", 0), ya.get_offset_text().get_text()
        labels = _tick_labels(ya)
        assert 2 <= len(labels) <= 6, labels
        # no tick label longer than a readable number (the review saw '0.249996', '2.49664x10^25')
        for t in labels:
            core = t.replace("$", "").replace("\\mathdefault", "").replace("{", "").replace("}", "")
            digits = sum(c.isdigit() for c in core.split("times")[0].split("×")[0])
            assert digits <= 5, (kind, t)


def test_hall_twin_is_not_squeezed():
    fig = _render("hall_field_sweeps.dat", "hall", "hall_rh_n_twin")
    w = fig.axes[0].get_position().width
    assert w >= 0.5, w


@lru_cache(maxsize=None)
def _all_figs():
    jobs = [(f.name, "") for f in sorted(EX.glob("*.dat")) if "mpms" not in f.name]
    jobs += [("hall_field_sweeps.dat", "hall"), ("hall_mixed_sweeps.dat", "hallL"),
             ("hall_temperature_dependence.dat", "hall_tdep")]
    out = []
    for fname, tag in jobs:
        r = _res(fname, tag)
        probe = (r.data or {}).get("probe")
        for k in [k.key for k in _REG.plot_kinds_for(probe)]:
            out.append((fname, tag, k))
    return out


def test_no_axis_carries_an_additive_offset_header():
    """matplotlib's '1e-5+2.5e-1' style header: an additive offset nobody can read. A pure
    multiplier (x10^-7) is fine."""
    import matplotlib.pyplot as plt
    bad = []
    for fname, tag, k in _all_figs():
        try:
            fig = _render(fname, tag, k)
        except Exception:
            continue
        for ax in fig.axes:
            for axis in (ax.xaxis, ax.yaxis):
                fmt = axis.get_major_formatter()
                off = getattr(fmt, "offset", 0)
                if off:
                    bad.append((fname, k, axis.axis_name, axis.get_offset_text().get_text()))
        plt.close(fig)
    assert not bad, bad


# ---------------------------------------------------------------- F5 -----------------------
def _legend_texts(fig):
    out = []
    for ax in fig.axes:
        leg = ax.get_legend()
        if leg is not None:
            out += [t.get_text() for t in leg.get_texts()]
    return out


def test_rho_t2_legend_labels_are_unique_and_name_the_channel():
    fig = _render("resistivity_superconductor.dat", "", "resistivity_rho_t2")
    texts = _legend_texts(fig)
    assert len(texts) == len(set(texts)), texts
    fits = [t for t in texts if "fit" in t]
    assert fits and all("Ch" in t for t in fits), fits


def _window_xs(win):
    return np.concatenate([np.asarray(sg, float)[:, 0] for w in win for sg in w.get_segments()])


def test_rho_t2_fit_sits_above_the_data_and_shows_its_window():
    fig = _render("resistivity_superconductor.dat", "", "resistivity_rho_t2")
    ax = fig.axes[0]
    data_z = max(a.get_zorder() for a in ax.lines if a.get_gid() not in ("fit", "fit-extrap"))
    fits = [a for a in ax.lines if a.get_gid() == "fit"]
    assert fits and all(f.get_zorder() > data_z for f in fits)
    win = [a for a in ax.get_children() if a.get_gid() == "fit-window"]
    assert win, "the fitted window must be marked on the axis"
    for b in (_res("resistivity_superconductor.dat").data or {})["bridges"]:
        f = b.get("rho_t2_linear")
        if f:
            lo, hi = f["fit_range"]
            xs = _window_xs(win)
            assert np.any(np.isclose(xs, lo * lo)) and np.any(np.isclose(xs, hi * hi))


def test_tto_wf_draws_the_kappa_ph_power_law_over_its_window():
    d = _res("thermal_transport.dat").data
    kf = d["kappa_ph_fit"]
    fig = _render("thermal_transport.dat", "", "tto_wf_t")
    ax = fig.axes[0]
    fits = [a for a in ax.lines if a.get_gid() == "fit"]
    assert len(fits) == 1
    x = np.asarray(fits[0].get_xdata(), float); y = np.asarray(fits[0].get_ydata(), float)
    lo, hi = kf["window_k"]
    assert np.isclose(x.min(), lo) and np.isclose(x.max(), hi)
    assert np.allclose(y, kf["b"] * x ** kf["n"])
    assert any("ph" in t and "fit" in t for t in _legend_texts(fig))


def test_tto_wf_draws_no_kappa_ph_line_when_the_fit_declined():
    r = _res("thermal_transport.dat")
    data = dict(r.data); data["kappa_ph_fit"] = None
    r2 = r.model_copy(update={"data": data})
    fig = render_kind(r2, "tto_wf_t", None, GlobalStyle())
    assert not [a for a in fig.axes[0].lines if a.get_gid() == "fit"]


def _sigma_bars(ax):
    return [c for c in ax.collections if c.get_gid() == "sigma-bar"]


@pytest.mark.parametrize("kind,key", [("hall_rh_t", "R_H"), ("hall_n_t", "carrier_n")])
def test_hall_points_carry_their_published_sigma(kind, key):
    from cryosweep_core.analyzers.hall import resolved_sigma
    from types import SimpleNamespace
    r = _res("hall_mixed_sweeps.dat", "hall")
    fig = _render("hall_mixed_sweeps.dat", "hall", kind)
    bars = _sigma_bars(fig.axes[0])
    assert bars, "sigma published but not drawn"
    segs = [s for b in bars for s in b.get_segments()]
    pts = [p for p in r.data["points"] if p.get(key) is not None]
    assert len(segs) == len(pts)
    for p in pts:
        if key == "R_H":
            s = resolved_sigma(SimpleNamespace(**p))
            want = (p["R_H"] - s, p["R_H"] + s)
        else:
            want = (p["carrier_n_ci_low"], p["carrier_n_ci_high"])
        hit = [sg for sg in segs if np.isclose(sg[0][0], p["temperature"])
               and np.isclose(min(sg[0][1], sg[1][1]), min(want), rtol=1e-6)
               and np.isclose(max(sg[0][1], sg[1][1]), max(want), rtol=1e-6)]
        assert hit, (p["temperature"], want)
    assert any("σ" in t for t in _legend_texts(fig))


def test_inverse_chi_shows_cw_window_and_fitted_field_block():
    d = _res("magnetization_vsm_multifield.dat").data
    lo, hi = d["fit"]["fit_range"]
    fig = _render("magnetization_vsm_multifield.dat", "", "inverse_chi")
    ax = fig.axes[0]
    win = [a for a in ax.get_children() if a.get_gid() == "fit-window"]
    assert win
    # C1 (2026-11-22): a shaded band (PolyCollection) over the window, not a spine bracket
    xs = np.concatenate([p.vertices[:, 0] for w in win for p in w.get_paths()])
    assert np.isclose(xs.min(), lo) and np.isclose(xs.max(), hi)
    cw = [t for t in _legend_texts(fig) if t.startswith("Curie-Weiss fit")]
    assert cw and "Oe" in cw[0], cw


def test_single_field_inverse_chi_label_unchanged():
    fig = _render("magnetization_vsm.dat", "", "inverse_chi")
    assert "Curie-Weiss fit" in _legend_texts(fig)


def test_multifield_cw_fit_takes_the_fitted_block_colour():
    fig = _render("magnetization_vsm_multifield.dat", "", "inverse_chi")
    ax = fig.axes[0]
    fit = next(l for l in ax.lines if str(l.get_label()).startswith("Curie-Weiss fit ("))
    tag = fit.get_label()[len("Curie-Weiss fit ("):-1]
    data = [l for l in ax.lines if l.get_gid() is None and str(l.get_label()).startswith(tag + " ")]
    # figure request 1a: a fit its own markers hide is drawn red; it keeps the block colour as its pairing
    paired = getattr(fit, "_cryosweep_series_color", fit.get_color())
    assert data and paired == data[0].get_color()


# ---- verify follow-up: the widened view must contain every finite point ---------------------
@pytest.mark.parametrize("scale", ["linear", "log"])
@pytest.mark.parametrize("centre", [1e25, 2.4966e25, 1e-7, 3.0])   # 1e25 / 1e-7: straddle 10^k
@pytest.mark.parametrize("which", ["x", "y"])
def test_near_constant_view_contains_every_point(scale, centre, which):
    from matplotlib.figure import Figure
    from cryosweep_core.plotting.render import _pad_near_constant_axis
    fig = Figure(); ax = fig.add_subplot(111)
    v = centre * (1.0 + np.linspace(-1e-4, 1e-4, 12))
    t = np.linspace(1.0, 300.0, 12)
    x, y = (v, t) if which == "x" else (t, v)
    ax.plot(x, y, "o", ms=5)
    (ax.set_xscale if which == "x" else ax.set_yscale)(scale)
    assert _pad_near_constant_axis(ax, which)
    lo, hi = sorted(ax.get_xlim() if which == "x" else ax.get_ylim())
    # strictly inside, with room for half a marker either side
    if scale == "log":
        assert lo < v.min() / 1.01 and hi > v.max() * 1.01, (lo, hi, v.min(), v.max())
    else:
        pad = 1e-4 * abs(centre)
        assert lo < v.min() - pad and hi > v.max() + pad, (lo, hi)
