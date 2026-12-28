"""KNOWN-ISSUES #2 / #3 / #24 — Hall display defects, pinned against shipped examples.

#2  Two estimators (antisym + 0-field+1 fallback) drawn in one R_H(T) panel with no visual
    separation: the ~20% step at the method boundary reads as physics.
#3  Axis offset notation at Hall magnitudes: matplotlib concatenates scale and offset into
    an unreadable `1e-11-2.5e-7` header, so the headline R_H cannot be read off the plot.
#24 The summary's offset third spine carries its `J (A/m²)` label past the figure's right
    edge at the bare GlobalStyle default size.
"""
import pathlib
import pytest
from cryosweep_core.io.loader import load_dat
from cryosweep_core.config import RunConfig
from cryosweep_core.registry import build_default_registry
from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.plotting.render import render_kind

ROOT = pathlib.Path(__file__).resolve().parents[2]
FIX = pathlib.Path(__file__).resolve().parent / "fixtures"
_REG = build_default_registry()

# The shipped noiseless example publishes NO carrier density since the residual-sigma floor
# (hall.SIGMA_REL_FLOOR: a float-noise residual sigma is not an uncertainty estimate, and
# the file carries no instrument std column), so every kind that draws an n axis has nothing
# to plot on it. Tests of those kinds run on the std fixture instead -- the same geometry,
# so the same degenerate 3e-15 R_H span, plus the instrument sigma that resolves it.
STD_FIXTURE = "hall_tdep_std_synth.dat"


#: hall_mixed_sweeps.dat's +-9 T pair was measured cooling at +9 T and warming at -9 T, so
#: hall-tdep withholds every carrier density by default (pair_mixes_runs, KNOWN-ISSUES 57)
#: and the mobility axis these layout tests measure would have nothing on it. They are
#: about layout, so they accept the mixed pair explicitly.
_MIXED_PAIR_NOTE = "tdep_allow_mixed_pairs"


def _analyze(example, probe, width_mm=None, **hall):
    cfg = RunConfig.load(probe_override=probe)
    for k, v in hall.items():
        setattr(cfg.hall, k, v)
    if width_mm is not None:
        cfg.geometry.width_mm = width_mm
    path = (FIX / example) if example == STD_FIXTURE else (ROOT / "examples" / example)
    return analyze_file(load_dat(str(path)), cfg, _REG)


# ---------------- #2: estimator families must be visually separable -----------------------

def _tdep_result():
    return _analyze("hall_temperature_dependence.dat", "hall_tdep",
                    hall_channel=1, thickness_mm=0.5)


def test_fallback_estimator_is_drawn_open_and_dashed():
    fig = render_kind(_tdep_result(), "hall_tdep_RH_T")
    ax = fig.axes[0]
    by_label = {ln.get_label(): ln for ln in ax.lines if not ln.get_label().startswith("_")}
    anti = by_label["R_H (antisym)"]
    twop = by_label["R_H (0-field+1)"]
    # the fallback is visually secondary: open (hollow) markers vs the trusted estimator's
    # filled ones. Since O6i step 6 (owner, 2026-11-15) R_H(T) draws markers only by
    # default, so the fill alone carries it; with connect on, the dashed connector returns.
    assert twop.get_markerfacecolor() == "none"
    assert anti.get_markerfacecolor() != "none"
    assert twop.get_linestyle() == anti.get_linestyle() == "None"
    from cryosweep_core.plotting.spec import GlobalStyle
    fig = render_kind(_tdep_result(), "hall_tdep_RH_T", style=GlobalStyle(connect_lines=True))
    by_label = {ln.get_label(): ln for ln in fig.axes[0].lines if not ln.get_label().startswith("_")}
    assert by_label["R_H (0-field+1)"].get_linestyle() != by_label["R_H (antisym)"].get_linestyle()


@pytest.mark.parametrize("kind", ["hall_tdep_RH_T"])
def test_method_boundary_warning_appears_when_both_estimators_present(kind):
    # n_T matters separately: its wide log tick labels shift the axes (and the centred
    # title) right, so a raw-width fit can pass while the right edge still clips
    fig = render_kind(_tdep_result(), kind)
    ax = fig.axes[0]
    assert "method" in ax.get_title().lower()      # "…steps between estimators are method…"
    # and the warning is fully INSIDE the canvas — a note clipped at an edge warns no one
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    bb = ax.title.get_window_extent(rend)
    fw = fig.get_window_extent(rend)
    assert bb.x0 >= fw.x0 - 0.5 and bb.x1 <= fw.x1 + 0.5, (bb.x0, bb.x1, fw.x1)


def test_no_method_boundary_note_on_n_t_when_the_fallback_carries_no_n():
    """2026-09-10 (spec Sec 4.1): `_tdep_result`'s fixture carries no Std. Dev. column, so
    its 0-field+1 fallback points have neither a residual sigma (zero DOF by construction)
    nor an instrument one and are withheld (r_h_unresolved) -- carrier_n is null on every
    one of them. R_H(T) still shows a real boundary between the two fit methods (R_H is
    untouched by the decline), so hall_tdep_RH_T keeps the note (parametrized case above).
    n(T) does not: at the DEFAULT selection there is no "two_point"-role series plotted, so
    there is no boundary left to warn about on THIS panel, and the note correctly stays
    silent. This test used to be the "hall_tdep_n_T" arm of the parametrized case above; it
    moved here once that stopped being true for this fixture.

    2026-09-12 (task 9): the withheld carrier_n from these very points is now surfaced as
    its own "n_withheld" inspection series, so the RAW series list legitimately carries a
    "two_point" role again (KNOWN-ISSUES #2's hollow-marker convention, reused rather than
    invented a second one for a non-trusted estimator) -- it is just default_on=False, so
    render_kind's no-spec (default) call never selects it and the note stays silent."""
    from cryosweep_core.plotting.catalog import series_hall_tdep_n_t
    # std fixture (see STD_FIXTURE): the noiseless example now has no n series at all. Its
    # 2-point tail is still withheld here -- instrument sigma 3.5e-8 against |R_H| 2.5e-8.
    res = _analyze(STD_FIXTURE, "hall_tdep", hall_channel=1, thickness_mm=0.05)
    two_point_series = [s for s in series_hall_tdep_n_t(res) if s.role == "two_point"]
    assert two_point_series and all(s.default_on is False for s in two_point_series)
    fig = render_kind(res, "hall_tdep_n_T")
    assert fig.axes[0].get_title() == ""


def test_no_warning_when_only_one_estimator_family():
    # deselect the fallback series: with a single estimator family on the axes there is no
    # method boundary, so no warning to distract from a clean figure
    from cryosweep_core.plotting.spec import PlotSpec
    fig = render_kind(_tdep_result(), "hall_tdep_RH_T", PlotSpec(curves=["R_H_antisym"]))
    labels = [ln.get_label() for ln in fig.axes[0].lines]
    assert not any("0-field" in l for l in labels)
    assert fig.axes[0].get_title() == ""


# ---------------- #3: no concatenated scale+offset header ---------------------------------

@pytest.mark.parametrize("example,probe,kind,hall", [
    ("hall_field_sweeps.dat", "hall", "hall_rh_t",
     dict(hall_channel=1, thickness_mm=0.5, longitudinal_channel=2)),
    ("hall_temperature_dependence.dat", "hall_tdep", "hall_tdep_RH_T",
     dict(hall_channel=1, thickness_mm=0.5)),
    # Every kind that draws an R_H axis, not just the one the item named: the summary and
    # the twin were rendering a plain "1e-7" header while hall_tdep_RH_T carried mathtext,
    # i.e. the same quantity formatted two ways depending on which kind you opened.
    # (std fixture, not the example: these two kinds draw an n axis -- see STD_FIXTURE)
    (STD_FIXTURE, "hall_tdep", "hall_tdep_summary",
     dict(hall_channel=1, thickness_mm=0.5, longitudinal_channel=2)),
    (STD_FIXTURE, "hall_tdep", "hall_tdep_rh_n_twin",
     dict(hall_channel=1, thickness_mm=0.5)),
])
def test_r_h_axis_never_concatenates_scale_and_offset(example, probe, kind, hall):
    fig = render_kind(_analyze(example, probe, **hall), kind)
    ax = fig.axes[0]
    fmt = ax.yaxis.get_major_formatter()
    assert fmt.get_useOffset() is False            # offset off: ticks carry absolute values
    fig.canvas.draw()
    off = ax.yaxis.get_offset_text().get_text()
    # the header may carry ONE power of ten (the scale), never a second appended exponent
    assert off.count("10^") <= 1 and "e-" not in off, off


# ---------------- #24: the J label stays inside the figure --------------------------------

def test_summary_j_label_inside_figure_at_default_size():
    res = _analyze("hall_mixed_sweeps.dat", "hall_tdep",
                   hall_channel=1, thickness_mm=0.07, longitudinal_channel=2, width_mm=2.0,
                   tdep_allow_mixed_pairs=True)   # see _MIXED_PAIR_NOTE
    fig = render_kind(res, "hall_tdep_summary")
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    jax = next(a for a in fig.axes if a.yaxis.label.get_text() == "J (A/m²)")
    bb = jax.yaxis.label.get_window_extent(rend)
    fig_w = fig.get_window_extent(rend).x1
    assert bb.x1 <= fig_w + 0.5, (bb.x1, fig_w)    # label fully inside the canvas
    # and the mu axis decorations must still be clear of the J spine (the item-21 fix)
    mu = next(a for a in fig.axes if a.yaxis.label.get_text() == "μ (m²/V·s)")
    sp = jax.spines["right"].get_window_extent(rend)
    assert sp.x0 >= mu.yaxis.label.get_window_extent(rend).x1


# ---------------- the outside-right legend must not detach the third axis ------------------

def _summary_geometry(spec):
    """Realized pixel geometry of the summary figure: host axes, J spine/decorations, the
    mu axis label and the legend, all in display coords after a draw."""
    res = _analyze("hall_mixed_sweeps.dat", "hall_tdep",
                   hall_channel=1, thickness_mm=0.5, longitudinal_channel=2, width_mm=1.0,
                   tdep_allow_mixed_pairs=True)   # see _MIXED_PAIR_NOTE
    fig = render_kind(res, "hall_tdep_summary", spec)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    ax = fig.axes[0]
    jax = next(a for a in fig.axes if a.yaxis.label.get_text().startswith("J "))
    mu = next(a for a in fig.axes if a.yaxis.label.get_text().startswith("μ"))
    return dict(
        fig_w=fig.get_window_extent(rend).x1,
        ax=ax.get_window_extent(rend),
        spine_x0=jax.spines["right"].get_window_extent(rend).x0,
        mu_label_x1=mu.yaxis.label.get_window_extent(rend).x1,
        j_decor_x1=jax.yaxis.get_tightbbox(rend).x1,
        legend=ax.get_legend().get_window_extent(rend),
    )


def test_summary_outside_legend_keeps_third_axis_attached_and_legend_on_canvas():
    """An outside-right legend grows the canvas AFTER every axes-fraction position is fixed,
    so anything expressed in host-axes fraction is multiplied by the growth. Each assertion
    protects one thing that must survive that resize:

      1. the legend is a readable key -> it must be inside the canvas at all;
      2. the J spine is the third axis' frame -> it belongs against the plot, just clear of
         the mu axis' decorations, not floating in whitespace with its ticks orphaned;
      3. the legend is anchored just past those decorations -> a wide dead band between the
         J numbers and the legend means the anchor was scaled, not placed;
      4. the canvas must grow by about the legend, not by a multiple of the plot.
    """
    from cryosweep_core.plotting.spec import PlotSpec
    g = _summary_geometry(PlotSpec(legend_loc="outside"))
    inside = _summary_geometry(PlotSpec(legend_loc="upper right"))

    assert g["legend"].x1 <= g["fig_w"], (g["legend"].x1, g["fig_w"])
    assert g["spine_x0"] - g["mu_label_x1"] <= 0.15 * g["ax"].width, (
        g["spine_x0"], g["mu_label_x1"], g["ax"].width)
    assert g["legend"].x0 - g["j_decor_x1"] <= 0.15 * g["ax"].width, (
        g["legend"].x0, g["j_decor_x1"], g["ax"].width)
    assert g["fig_w"] <= inside["fig_w"] + g["legend"].width + 0.15 * inside["fig_w"], (
        g["fig_w"], inside["fig_w"], g["legend"].width)


def _hand_built_tdep(points):
    """A Result carrying exactly the points a test needs. The shipped fixtures cannot produce
    a RESOLVED 0-field+1 point (every one of theirs is withheld), so the case where a genuine
    fallback series and a declined series share one panel has to be constructed."""
    from cryosweep_core.result import Result, Provenance
    return Result(status="ok", confidence=1.0,
                  data={"probe": "hall_tdep", "points": points},
                  provenance=Provenance(file="x", sha256="", app_version="", config={}))


def test_the_declined_series_alone_does_not_claim_a_fallback_estimator():
    """The method-boundary note says "open = 0-field+1 fallback estimator; steps between
    estimators are method, not physics". Declined points are drawn hollow through the SAME
    role -- there is no second hollow convention available to a catalog series -- but they are
    not an estimator family: they are points with no published value at all. Measured on the
    real file, 71 of the 72 open markers this note would describe were fitted by `antisym`,
    so the sentence is false for them, and its second clause re-publishes them as measurements
    by another method. The note is therefore gated on a FALLBACK series being present, not
    merely on the hollow role."""
    from cryosweep_core.plotting.spec import PlotSpec
    from cryosweep_core.plotting.catalog import series_hall_tdep_n_t
    res = _tdep_result()
    keys = {s.key for s in series_hall_tdep_n_t(res)}
    assert "n_withheld" in keys and "n_2point" not in keys, "fixture must hold only declined open points"
    fig = render_kind(res, "hall_tdep_n_T", PlotSpec(curves=["n_antisym", "n_withheld"]))
    assert fig.axes[0].get_title() == ""


def test_a_genuine_fallback_still_warns_even_beside_a_declined_series():
    """The gate above must not silence the real case. When a 0-field+1 point actually carries
    a value, the handover between estimators is real physics-vs-method and the reader still
    needs telling -- the presence of a declined series alongside must not suppress it."""
    from cryosweep_core.plotting.spec import PlotSpec
    from cryosweep_core.plotting.catalog import series_hall_tdep_n_t
    res = _hand_built_tdep([
        {"temperature": 10.0, "carrier_n": 1e28, "withheld": None, "r_h_method": "antisym"},
        {"temperature": 20.0, "carrier_n": 2e28, "withheld": None, "r_h_method": "2point"},
        {"temperature": 30.0, "carrier_n": None, "r_h_method": "antisym",
         "withheld": {"carrier_n": 5e28, "carrier_type": "holes", "mobility": 2e-3}},
    ])
    assert {s.key for s in series_hall_tdep_n_t(res)} == {"n_antisym", "n_2point", "n_withheld"}
    fig = render_kind(res, "hall_tdep_n_T",
                      PlotSpec(curves=["n_antisym", "n_2point", "n_withheld"]))
    assert "method" in fig.axes[0].get_title()
