"""MR figures on a two-bridge file (R9 round 6, synthetic data only).

1. PlotSpec.curves combines with PlotSpec.mr_parts: curves filter by BASE loop key (a part
   series maps to its base via part_of), then mr_parts picks the part; explicit part keys
   are honoured as listed.
2. Raw and even never mix silently: in "even" mode a loop without an even part is not drawn
   and a note outside the axes names it; PlotSpec.mr_raw_fallback draws it hollow + dashed
   with a "raw, no even part" legend entry. Same on MR(T).
3. One MR family, one style role per figure: sparse only when every series is sparse.
"""
import json
import pathlib
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

from cryosweep_core.analyzers.resistivity import ResistivityAnalyzer
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.catalog import BUILTIN_PLOTKINDS, select_series
from cryosweep_core.plotting.render import render_kind
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec

ROOT = pathlib.Path(__file__).resolve().parents[2]
ALPHA, RS, R0H, HC, W = -1.0, 0.04, 0.001, 0.3, 0.1
DT_S = 60.0

_HEADER = """[Header]
TITLE,{title}
BYAPP, Resistivity, 2.0, 1.0
INFO, , Sample1 Name
INFO, 1, Sample1 Cross Section
INFO, 1, Sample1 Length
INFO, 1, Sample2 Cross Section
INFO, 1, Sample2 Length
[Data]
Comment,Time Stamp (sec),Status (code),Temperature (K),Magnetic Field (Oe),Sample Position (degrees),Bridge 1 Resistivity (Ohm-m),Bridge 2 Resistivity (Ohm-m),Number of Readings,Bridge 1 Resistance (Ohms),Bridge 2 Resistance (Ohms)
"""


def _grid(a, b, step):
    n = int(round(abs(b - a) / step))
    return np.round(np.linspace(a, b, n + 1), 6)


def _m(B, br):
    return (np.tanh((B + HC) / W) if br == "down" else
            np.tanh((B - HC) / W) if br == "up" else np.tanh(B / W))


def write_two_bridge(path, loops, seed=3):
    """loops = [(T_K, B_max_T, step_T, return_end_T[, virgin_start_T])]: virgin
    virgin_start (default 0) -> +B, down +B -> -B, return -B -> return_end. Bridge 1:
    hysteretic pickup, MR = 0.004 B^2; Bridge 2: no pickup, MR = -0.002 B^2."""
    rng = np.random.default_rng(seed)
    lines, t = [_HEADER.format(title=path.stem)], 0.0
    for T, bmax, step, rend, *v0 in loops:
        for B, br in ((_grid(v0[0] if v0 else 0.0, bmax, step), "virgin"), (_grid(bmax, -bmax, step), "down"),
                      (_grid(-bmax, rend, step), "up")):
            r1 = (1.0 + 0.004 * B ** 2 + ALPHA * (R0H * B + RS * _m(B, br))
                  + 1e-6 * rng.standard_normal(B.size))
            r2 = 2.0 * (1.0 - 0.002 * B ** 2) + 1e-6 * rng.standard_normal(B.size)
            for b, a, c in zip(B, r1, r2):
                lines.append(f",{t:.1f},0,{T + 0.005 * rng.standard_normal():.4f},"
                             f"{b * 1e4:.4f},90.0,{a:.8e},{c:.8e},25,{a:.8e},{c:.8e}\n")
                t += DT_S
    path.write_text("".join(lines), encoding="utf-8")
    return path


def _analyze(path, **rcfg):
    cfg = RunConfig.load(resistivity={"exclude_hall_channel": False, **rcfg})
    return ResistivityAnalyzer().analyze(load_dat(str(path)), cfg)


#: 2 K: the return stops at -1 T and the loop starts at +0.25 T, so there is neither a
#: remanent pair nor a zero-field reading before the loop (no even part); 10 K at 8 T dense
#: (0.05 T steps); 50 K at 5 T sparse (0.25 T steps)
LOOPS = [(2.0, 5.0, 0.25, -1.0, 0.25), (10.0, 8.0, 0.05, 0.0), (50.0, 5.0, 0.25, 0.0)]


@pytest.fixture(scope="module")
def two(tmp_path_factory):
    p = write_two_bridge(tmp_path_factory.mktemp("r6") / "mr_two_bridge_synth.dat", LOOPS)
    return p, _analyze(p)


def _kind(key):
    return next(k for k in BUILTIN_PLOTKINDS if k.key == key)


def _sel(res, key, **spec):
    return select_series(_kind(key).series(res), PlotSpec(**spec))


def _base_keys(res, ch):
    return [s.key for s in _kind("resistivity_mr_pct").series(res)
            if s.part == "raw" and s.key.startswith(f"b{ch}:")]


# ---- 1. curves x mr_parts -------------------------------------------------------------------

def test_fixture_has_two_bridges_and_a_loop_without_even_part(two):
    _p, res = two
    assert {b["channel"] for b in res.data["bridges"]} == {1, 2}
    for b in res.data["bridges"]:
        c2 = next(c for c in b["rho_h_curves"] if round(c["held_temp_k"]) == 2)
        assert c2["symmetrization"]["mr_percent"] == []


@pytest.mark.parametrize("mode,parts", [("even", {"even"}), ("raw", {"raw"}),
                                        ("both", {"even", "raw"}), (None, {"even"})])
def test_base_keys_filter_then_mr_parts_picks_the_part(two, mode, parts):
    _p, res = two
    bases = [k for k in _base_keys(res, 1) if ":2.0:" not in k]     # separated loops only
    got = _sel(res, "resistivity_mr_pct", curves=bases, mr_parts=mode)
    assert got and all(s.key.startswith("b1:") for s in got), [s.key for s in got]
    assert {s.part for s in got} == parts
    assert {s.part_of for s in got} == set(bases)


def test_explicit_part_keys_are_honoured_as_listed(two):
    _p, res = two
    keys = [k + ":even" for k in _base_keys(res, 1) if ":2.0:" not in k]
    got = _sel(res, "resistivity_mr_pct", curves=keys, mr_parts="even")
    assert [s.key for s in got] == keys


def test_mr_t_curves_filter_by_bridge(two):
    _p, res = two
    got = _sel(res, "resistivity_mr_pct_t", curves=["b2:mrT"], mr_parts="both")
    assert got and all(s.key.startswith("b2:") for s in got)
    assert {s.part for s in got} == {"even", "raw"}


# ---- 2. raw never mixed silently into an even figure ---------------------------------------

def _note(fig):
    return __import__('cryosweep_core.plotting.render', fromlist=['figure_caption']).figure_caption(fig)  # T1: the MR note is the caption below the figure


def test_even_mode_omits_loops_without_even_part(two):
    _p, res = two
    got = _sel(res, "resistivity_mr_pct")
    assert got and all(s.part == "even" for s in got)
    assert not any(":2.0:" in s.key for s in got)


def test_even_figure_names_the_omitted_loops(two):
    _p, res = two
    for key in ("resistivity_mr_pct", "resistivity_mr_pct_t"):
        fig = render_kind(res, key, PlotSpec(), None)
        v = _note(fig)._variants
        assert all("no even part" in x for x in v), v
        assert "2 K (return branch does not reach 0 T)" in v[0], v


def test_mr_t_even_excludes_raw_basis_points(two):
    _p, res = two
    got = _sel(res, "resistivity_mr_pct_t")
    xs = [x for s in got for x in s.x]
    assert xs and 2.0 not in [round(x) for x in xs]


@pytest.mark.parametrize("key", ["resistivity_mr_pct", "resistivity_mr_pct_t"])
def test_raw_fallback_is_opt_in_and_distinct(two, key):
    _p, res = two
    got = _sel(res, key, mr_raw_fallback=True)
    fb = [s for s in got if s.label.startswith("raw, no even part")]
    assert fb, [s.label for s in got]
    assert all(s.role == "two_point" and s.linestyle == "--" for s in fb)
    fig = render_kind(res, key, PlotSpec(mr_raw_fallback=True), None)
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert any(t.startswith("raw, no even part") for t in labels), labels


def test_note_survives_without_legend(two):
    _p, res = two
    fig = render_kind(res, "resistivity_mr_pct", PlotSpec(legend_on=False), None)
    fig.canvas.draw()
    n = _note(fig)
    assert n is not None and "no even part" in n.get_text()


@pytest.mark.parametrize("width_px", [240, 337])
def test_note_on_a_gui_card_is_idempotent_and_visible(two, width_px):
    _p, res = two
    fig = render_kind(res, "resistivity_mr_pct", PlotSpec(), GlobalStyle(dpi=100))
    fig.canvas.draw()
    fig.set_size_inches(width_px / fig.dpi, 280 / fig.dpi)
    boxes = []
    for _ in range(3):
        fig.canvas.draw()
        boxes.append(tuple(round(v, 1) for v in fig.axes[0].get_window_extent().bounds))
    assert boxes[0] == boxes[1] == boxes[2], boxes
    assert boxes[-1][2] >= 0.5 * width_px * 0.9
    assert "no even part" in _note(fig).get_text()


@pytest.mark.parametrize("preset", ["paper-1col", "report", "slide"])
def test_note_with_presets(two, preset):
    _p, res = two
    fig = render_kind(res, "resistivity_mr_pct", PlotSpec(), GlobalStyle(size_preset=preset))
    fig.canvas.draw()
    assert "no even part" in _note(fig).get_text()


def test_cli_raw_fallback_flag(two, tmp_path):
    p, _res = two
    out = subprocess.run([sys.executable, "-m", "cryosweep_cli", "plot", str(p),
                          "--plot-kind", "resistivity_mr_pct", "--mr-raw-fallback",
                          "--out", str(tmp_path / "f")], cwd=ROOT, capture_output=True,
                         text=True, encoding="utf-8")
    env = json.loads(out.stdout)
    assert env["status"] != "error", env
    assert env["data"]["plot"], env


# ---- 3. one style role per MR family --------------------------------------------------------

def _data_lines(fig):
    return [ln for ln in fig.axes[0].get_lines()
            if ln.get_marker() not in (None, "None", "", " ") or
            (ln.get_label() and not ln.get_label().startswith("_"))]


def test_dense_and_sparse_loops_share_one_role(two):
    _p, res = two
    fig = render_kind(res, "resistivity_mr_pct", PlotSpec(), None)
    lines = [ln for ln in fig.axes[0].get_lines() if not ln.get_label().startswith("_")]
    assert len(lines) >= 4                                # 10 K and 50 K, two bridges
    looks = {(str(ln.get_marker()), ln.get_linestyle()) for ln in lines}
    assert len(looks) == 1, looks


# ---- follow-ups found on the PNGs -----------------------------------------------------------

def test_note_is_drawn_on_a_curves_filtered_figure(two):
    _p, res = two
    bases = _base_keys(res, 1)
    fig = render_kind(res, "resistivity_mr_pct", PlotSpec(curves=bases), None)
    n = _note(fig)
    assert n is not None
    assert "Ch1 2 K" in n._variants[0] and "Ch2" not in n._variants[0]


def test_note_keeps_the_reason_before_dropping_it(two):
    _p, res = two
    v = _note(render_kind(res, "resistivity_mr_pct", PlotSpec(), None))._variants
    i_reason = max(i for i, x in enumerate(v) if "(return branch does not reach 0 T)" in x)
    assert "ρ(0)" not in v[i_reason]          # a variant with the reason but without rho(0)


def test_raw_fallback_keeps_the_even_loops_look(two):
    _p, res = two
    plain = render_kind(res, "resistivity_mr_pct", PlotSpec(), None)
    fb = render_kind(res, "resistivity_mr_pct", PlotSpec(mr_raw_fallback=True), None)

    def looks(fig, dashed):
        return {(str(ln.get_marker()), ln.get_linestyle()) for ln in fig.axes[0].get_lines()
                if not ln.get_label().startswith("_") and (ln.get_linestyle() == "--") == dashed}
    assert looks(fb, False) == looks(plain, False)
    hollow = [ln for ln in fb.axes[0].get_lines() if ln.get_linestyle() == "--"]
    assert hollow and all(str(ln.get_markerfacecolor()) == "none" for ln in hollow)
