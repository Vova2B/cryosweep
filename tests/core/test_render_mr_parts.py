"""MR figures with and without the odd part (figure requests 2b and 3b, 0.8.0).

`PlotSpec.mr_parts` ("even" | "raw" | "both" | "odd"; None = "even") chooses which part of a
field loop the resistivity_mr_pct and resistivity_mr_pct_t figures draw. "even" draws the
branch-paired even part where the loop was separated and the raw loop (tagged "raw") where it
was not; "both" draws even and raw (raw hollow, both tagged); the figure says which. The MR(T)
figure uses the MR at the common field by default and names that field. Synthetic data only.
"""
import json
import pathlib
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import pytest

from cryosweep_core.plotting.catalog import BUILTIN_PLOTKINDS, select_series
from cryosweep_core.plotting.render import render_kind
from cryosweep_core.plotting.spec import PlotSpec
from tests.core.test_resistivity_mr_common_field import LOOPS, _analyze, write_loops

ROOT = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def mixed(tmp_path_factory):
    p = write_loops(tmp_path_factory.mktemp("mrp") / "mr_mixed_synth.dat", LOOPS)
    return p, _analyze(p)


def _kind(key):
    return next(k for k in BUILTIN_PLOTKINDS if k.key == key)


def _sel(res, key, mode=None, curves=None):
    return select_series(_kind(key).series(res), PlotSpec(mr_parts=mode, curves=curves))


def test_default_draws_the_even_part_where_separated(mixed):
    _p, res = mixed
    got = _sel(res, "resistivity_mr_pct")
    assert len(got) == len(LOOPS)
    assert all(s.key.endswith(":even") for s in got), [s.key for s in got]
    assert all(not s.label.startswith("raw") for s in got)


def test_both_draws_raw_hollow_and_tags_each(mixed):
    _p, res = mixed
    got = _sel(res, "resistivity_mr_pct", "both")
    assert len(got) == 2 * len(LOOPS)
    raw = [s for s in got if not s.key.endswith(":even")]
    even = [s for s in got if s.key.endswith(":even")]
    assert all(s.label.startswith("raw ") and s.role == "two_point" for s in raw)
    assert all(s.label.startswith("even ") for s in even)


def test_raw_and_odd_modes(mixed):
    _p, res = mixed
    raw = _sel(res, "resistivity_mr_pct", "raw")
    assert len(raw) == len(LOOPS)
    assert not any(s.key.endswith((":even", ":odd")) for s in raw)
    odd = _sel(res, "resistivity_mr_pct", "odd")
    assert len(odd) == len(LOOPS) and all(s.key.endswith(":odd") for s in odd)
    # the odd part is the pickup: ALPHA*(R0H*B + RS*M), M saturated at +B_max
    from tests.core.test_resistivity_mr_common_field import ALPHA, R0H, RS
    for s in odd:
        i = max(range(len(s.x)), key=lambda j: s.x[j])
        bmax_t = s.x[i] / 1e4
        assert s.y[i] == pytest.approx(100 * ALPHA * (R0H * bmax_t + RS), abs=0.05)


def test_unseparated_loops_fall_back_to_raw_unchanged(tmp_path):
    p = write_loops(tmp_path / "mr_off_synth.dat", LOOPS)
    res = _analyze(p, mr_symmetrization=False)
    got = _sel(res, "resistivity_mr_pct")
    assert len(got) == len(LOOPS)
    assert all(not s.key.endswith((":even", ":odd")) for s in got)
    assert all(not s.label.startswith("raw") for s in got)     # nothing to tell apart


def test_explicit_curves_are_honoured(mixed):
    _p, res = mixed
    keys = [s.key for s in _kind("resistivity_mr_pct").series(res)]
    raw_key = next(k for k in keys if not k.endswith((":even", ":odd")))
    # R9 round 6: a base key selects the loop, mr_parts picks the part (default even)
    assert [s.key for s in _sel(res, "resistivity_mr_pct", curves=[raw_key])] == [raw_key + ":even"]
    assert [s.key for s in _sel(res, "resistivity_mr_pct", "raw", curves=[raw_key])] == [raw_key]


def test_mr_t_uses_the_common_field_and_names_it(mixed):
    _p, res = mixed
    got = _sel(res, "resistivity_mr_pct_t")
    assert len(got) == 1
    pts = {round(c["held_temp_k"]): c["mr_percent_at_common_field"]
           for c in res.data["bridges"][0]["rho_h_curves"]}
    assert dict(zip([round(x) for x in got[0].x], got[0].y)) == pytest.approx(pts)
    fig = render_kind(res, "resistivity_mr_pct_t", PlotSpec(), None)
    ax = fig.axes[0]
    assert "5 T" in ax.get_ylabel(), ax.get_ylabel()


def test_mr_t_both_shows_raw_and_even(mixed):
    _p, res = mixed
    got = _sel(res, "resistivity_mr_pct_t", "both")
    assert {s.key for s in got} == {"b1:mrT:even", "b1:mrT:raw"}
    fig = render_kind(res, "resistivity_mr_pct_t", PlotSpec(mr_parts="both"), None)
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert any("raw" in t for t in labels) and any("even" in t for t in labels)


def test_cli_mr_parts_flag(mixed, tmp_path):
    p, _res = mixed
    out = subprocess.run([sys.executable, "-m", "cryosweep_cli", "plot", str(p),
                          "--plot-kind", "resistivity_mr_pct", "--mr-parts", "both",
                          "--out", str(tmp_path / "f")], cwd=ROOT, capture_output=True,
                         text=True, encoding="utf-8")
    env = json.loads(out.stdout)
    assert env["status"] != "error", env
    assert env["data"]["plot"], env


# ---- R9: the figure names the rho(0) baseline ------------------------------------------------

def _note_variants(fig):
    note = __import__('cryosweep_core.plotting.render', fromlist=['figure_caption']).figure_caption(fig)  # T1: the caption below the figure
    return note._variants


@pytest.mark.parametrize("key", ["resistivity_mr_pct", "resistivity_mr_pct_t"])
@pytest.mark.parametrize("parts", [None, "both", "odd"])
def test_note_names_the_rho0_baseline(mixed, key, parts):
    _p, res = mixed
    fig = render_kind(res, key, PlotSpec(mr_parts=parts), None)
    v = _note_variants(fig)
    # T1: the rho(0) clause of the one caption: full first, short on narrow canvases, and
    # dropped (optional) only after the mode wording is at its shortest
    assert " · ρ(0): remanent pair, down(0) interpolated" in v[0], v
    assert any(" · ρ(0): rem. pair, interp." in x for x in v), v
    assert "ρ(0)" not in v[-1].split(" · ", 1)[-1] or len(v[-1].split(" · ")) == 1, v


def test_note_names_the_main_post_mean_option(tmp_path):
    p = write_loops(tmp_path / "mr_mpm_synth.dat", LOOPS)
    res = _analyze(p, mr_rho0_baseline="main_post_mean")
    v = _note_variants(render_kind(res, "resistivity_mr_pct", PlotSpec(), None))
    assert " · ρ(0): main/post mean" in v[0], v


def test_note_names_the_nearest_down_option(tmp_path):
    p = write_loops(tmp_path / "mr_near_synth.dat", LOOPS)
    res = _analyze(p, mr_rho0_down="nearest")
    v = _note_variants(render_kind(res, "resistivity_mr_pct", PlotSpec(), None))
    assert " · ρ(0): remanent pair, down(0) nearest" in v[0], v


def test_raw_note_has_no_rho0_baseline(mixed):
    _p, res = mixed
    fig = render_kind(res, "resistivity_mr_pct", PlotSpec(mr_parts="raw"), None)
    assert not any("ρ(0):" in x for x in _note_variants(fig))


def test_cli_plot_mr_rho0_flag(mixed, tmp_path):
    p, _res = mixed
    out = subprocess.run([sys.executable, "-m", "cryosweep_cli", "plot", str(p),
                          "--plot-kind", "resistivity_mr_pct", "--mr-rho0", "main_post_mean",
                          "--out", str(tmp_path / "f")], cwd=ROOT, capture_output=True,
                         text=True, encoding="utf-8")
    env = json.loads(out.stdout)
    assert env["status"] != "error", env
    assert env["data"]["plot"], env
    bases = {c["symmetrization"]["rho0_baseline"] for b in env["data"]["bridges"]
             for c in b["rho_h_curves"]}
    assert bases == {"main_post_mean"}
