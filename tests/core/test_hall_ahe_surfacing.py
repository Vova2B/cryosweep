"""Branch-resolved AHE surfaced in plots and the report (HallCfg.ahe_branch).

Three plot kinds read point["ahe"]: the paired down curve with its fit (hall_ahe_loop), the
two estimators vs T (hall_ahe_t) and the coercive field vs T (hall_ahe_hc_t). The report gets
an AHE table. The rules of the analysis carry over: a declined value is never drawn or
printed as a number, sigma and the window spread stay in separate places, and fit and step
are separate series, never merged. Ground truth from fixtures/make_hall_ahe.py."""
import pytest

import tests.core.fixtures.make_hall_ahe as mk
from cryosweep_core.analyzers.hall import HallAnalyzer
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.catalog import get_kind
from cryosweep_core.reports import build_report

AHE_KINDS = ("hall_ahe_loop", "hall_ahe_t", "hall_ahe_hc_t")
UOHM_CM = 1e8           # 1 Ohm*m = 1e8 uOhm*cm


def _analyze(path, thickness=True, **hall):
    h = {"hall_channel": 1, **hall}
    if thickness:
        h["thickness_mm"] = mk.THICK_M * 1e3
    return HallAnalyzer().analyze(load_dat(str(path)), RunConfig(hall=h))


@pytest.fixture(scope="module")
def loop_file(tmp_path_factory):
    p = tmp_path_factory.mktemp("ahe") / "ahe_loop.dat"
    return p, mk.write_hall_ahe(p, protocol="loop")


@pytest.fixture(scope="module")
def ahe_res(loop_file):
    return _analyze(loop_file[0], ahe_branch=True)


def test_ahe_kinds_follow_the_existing_hall_kinds():
    from cryosweep_core.registry import build_default_registry
    keys = [k.key for k in build_default_registry().plot_kinds_for("hall")]
    assert keys[-3:] == list(AHE_KINDS)


def test_ahe_kinds_are_unavailable_without_the_opt_in(loop_file):
    res = _analyze(loop_file[0])
    for k in AHE_KINDS:
        assert get_kind(k).series(res) == []


def test_loop_series_is_the_paired_down_curve(ahe_res):
    ss = get_kind("hall_ahe_loop").series(ahe_res)
    down = [s for s in ss if s.key.startswith("down:")]
    assert len(down) == len(ahe_res.data["points"])
    for s in down:
        T = float(s.group[:-1])
        a = next(p for p in ahe_res.data["points"] if p["temperature"] == T)["ahe"]["down"]
        assert s.x == a["field_T"] and s.y == a["R_xy_asym_ohm"]
        assert s.open_mask == a["virgin_derived"]           # virgin-derived readings hollow
        assert s.default_on
    mirror = [s for s in ss if s.key.startswith("up_mirror:")]
    assert mirror and not any(s.default_on for s in mirror)  # derived, not independent data


def test_ahe_vs_t_plots_both_estimators_with_sigma_in_uohm_cm(ahe_res, loop_file):
    _, truth = loop_file
    ss = {s.key: s for s in get_kind("hall_ahe_t").series(ahe_res)}
    fit, step = ss["fit"], ss["step"]
    assert fit.default_on and step.default_on
    assert fit.y == pytest.approx([truth["rho_ahe"] * UOHM_CM] * len(fit.y), rel=0.05)
    assert step.y == pytest.approx([truth["rho_ahe"] * UOHM_CM] * len(step.y), rel=0.05)
    pts = sorted(ahe_res.data["points"], key=lambda p: p["temperature"])
    assert fit.yerr == pytest.approx([p["ahe"]["rho_ahe_sigma_ohm_m"] * UOHM_CM for p in pts])
    assert "scan" in ss and not ss["scan"].default_on       # a diagnostic, off by default


def test_ahe_vs_t_falls_back_to_ohm_without_a_thickness(loop_file):
    res = _analyze(loop_file[0], thickness=False, ahe_branch=True)
    ss = {s.key: s for s in get_kind("hall_ahe_t").series(res)}
    pts = sorted(res.data["points"], key=lambda p: p["temperature"])
    assert ss["fit"].y == pytest.approx([p["ahe"]["R_ahe_ohm"] for p in pts])
    assert ss["fit"].label.startswith("R_AHE")


def test_a_declined_value_is_never_drawn(tmp_path):
    p = tmp_path / "zero.dat"
    mk.write_hall_ahe(p, protocol="loop", rho_ahe=0.0)
    res = _analyze(p, ahe_branch=True)
    declined = [pt["temperature"] for pt in res.data["points"]
                if pt["ahe"]["rho_ahe_ohm_m"] is None]
    assert declined                                          # the fixture declines somewhere
    for s in get_kind("hall_ahe_t").series(res):
        if s.key == "fit":
            assert not set(declined) & set(s.x)


def test_coercive_field_vs_t_is_positive_magnitude_with_sigma(ahe_res, loop_file):
    _, truth = loop_file
    ss = {s.key: s for s in get_kind("hall_ahe_hc_t").series(ahe_res)}
    cf = ss["coercive_field"]
    pts = sorted(ahe_res.data["points"], key=lambda p: p["temperature"])
    want = [-p["ahe"]["down"]["coercive_field_T"] for p in pts
            if p["ahe"]["down"]["coercive_field_T"] is not None]
    assert cf.y == pytest.approx(want) and all(v > 0 for v in cf.y)
    assert cf.yerr is not None and len(cf.yerr) == len(cf.y)
    assert "hc_detected" in ss


@pytest.mark.parametrize("kind", AHE_KINDS)
def test_ahe_kinds_render(ahe_res, kind):
    from cryosweep_core.plotting.render import render_kind
    fig = render_kind(ahe_res, kind)
    ax = fig.axes[0]
    assert ax.get_xlabel() and ax.get_ylabel()
    if kind == "hall_ahe_loop":
        fits = [ln for ln in ax.lines if ln.get_gid() == "fit"]
        assert len(fits) >= 2 * len(ahe_res.data["points"])  # one per field sign per T
        assert "B" in ax.get_xlabel()
    if kind == "hall_ahe_t":
        assert "µΩ·cm" in ax.get_ylabel()


def test_report_has_an_ahe_table_with_sigma_and_spread_apart(ahe_res):
    rep = build_report(ahe_res)
    md = rep["markdown"]
    assert "## Anomalous Hall (branch-resolved)" in md
    sec = md.split("## Anomalous Hall (branch-resolved)")[1].split("\n## ")[0]
    rows = [ln for ln in sec.splitlines() if ln.startswith("| ") and ln[2:3].isdigit()]
    assert len(rows) == len(ahe_res.data["points"])
    assert "σ_stat" in sec and "spread" in sec and "not an error bar" in sec
    assert rep["json"]["ahe"] and len(rep["json"]["ahe"]) == len(rows)


def test_report_prints_a_declined_value_as_its_reason(tmp_path):
    p = tmp_path / "zero.dat"
    mk.write_hall_ahe(p, protocol="loop", rho_ahe=0.0)
    md = build_report(_analyze(p, ahe_branch=True))["markdown"]
    sec = md.split("## Anomalous Hall (branch-resolved)")[1].split("\n## ")[0]
    assert "declined" in sec


def test_report_has_no_ahe_section_without_the_opt_in(loop_file):
    rep = build_report(_analyze(loop_file[0]))
    assert "Anomalous Hall" not in rep["markdown"]
    assert "ahe" not in rep["json"]


def test_coercive_field_axis_starts_at_zero(ahe_res):
    """|H_c| is a magnitude: autoscale on two values 1 mT apart read as a strong T
    dependence on real data. The axis is anchored at 0 unless the user sets limits."""
    from cryosweep_core.plotting.render import render_kind
    from cryosweep_core.plotting.spec import PlotSpec
    assert render_kind(ahe_res, "hall_ahe_hc_t").axes[0].get_ylim()[0] == 0.0
    ax = render_kind(ahe_res, "hall_ahe_hc_t", PlotSpec(ymin=0.05, ymax=0.3)).axes[0]
    assert ax.get_ylim() == pytest.approx((0.05, 0.3))
