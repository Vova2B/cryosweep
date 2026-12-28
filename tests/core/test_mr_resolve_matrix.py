"""Gate G5 (consolidation stage B): the MR knob matrix.

Every (WHAT, HOW, LAYOUT, kind) cell either renders a figure or is DECLINED with its exact
reason (no figure, plot null, the reason in warnings). The expected reasons are written out
here, independently of cryosweep_core/plotting/mrmodel.py, from the plan's matrix: valid cells
are exactly those with a code path before the consolidation. Also: each knob alone (the others
at auto) renders, the old spellings reached through model_copy (the CLI/GUI path, which skips
validators) render exactly like their new spelling, files migrate through the before-validator,
and the CLI reports a deprecated spelling. Synthetic data only.
"""
import io
import json
import pathlib
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.mrmodel import MRDeclined
from cryosweep_core.plotting.render import _plotted_data_lines, render_kind
from cryosweep_core.plotting.spec import PlotLayout, PlotSpec
from cryosweep_core.registry import build_default_registry

FIXT = pathlib.Path(__file__).resolve().parent / "fixtures"
ROOT = pathlib.Path(__file__).resolve().parents[2]
LOOP, MRT, KOH = "resistivity_mr_pct", "resistivity_mr_pct_t", "resistivity_kohler"
P = "MR figure declined: "


@pytest.fixture(scope="module")
def fm():
    cfg = RunConfig.load(resistivity={"exclude_hall_channel": False})
    return analyze_file(load_dat(FIXT / "rho_mr_fm_synth.dat"), cfg, build_default_registry())


# WHAT = (mr_parts, raw_style); HOW = mr_display; LAYOUT = mr_layout. None = auto.
WHATS = [(None, None), ("even", None), ("raw", None), ("odd", None), ("even+raw", None),
         ("even+raw", "lines"), ("even+raw", "markers")]
HOWS = [None, "mirrored", "measured", "paired", "half", "both_pairs"]
LAYOUTS = [None, "stacked"]
KINDS = [LOOP, MRT, KOH]

_LOOP = {
    ("raw", "mirrored"): "a raw branch of a hysteretic loop is not symmetric; mirroring would "
                         "invent a -B branch that was never measured",
    ("raw", "half"): "half would crop away the -B branch and the loop's asymmetry (use "
                     "xmin/xmax to zoom)",
    ("raw", "both_pairs"): "both_pairs needs time-reversal pairs; a raw branch has none",
    ("raw", "paired"): "paired draws genuine time-reversal pairs; a raw branch is not a pair "
                       "(use mr_parts even+raw with mr_display paired)",
    ("odd", "mirrored"): "the odd part is antisymmetric in B; a copy at -B with the same sign "
                         "would be an invented point",
    ("odd", "both_pairs"): "both_pairs is a diagnostic of the even part only",
    ("odd", "half"): "no figure draws the odd part on B >= 0 yet (use mr_display measured)",
    ("odd", "paired"): "the odd part at genuine pairs is drawn only in the stacked layout "
                       "(mr_layout stacked with mr_parts even)",
    ("even", "paired"): "no figure draws the even part alone at genuine pairs yet (use mr_parts "
                        "even+raw, or mr_layout stacked)",
    ("even+raw", "mirrored"): "no figure mirrors the even part with the raw loop yet; the raw "
                              "loop is never mirrored (use mr_display measured or paired)",
    ("even+raw", "half"): "no figure crops the even part with the raw loop to B >= 0 yet (use "
                          "mr_display measured or paired)",
    ("even+raw", "both_pairs"): "both_pairs is a diagnostic of the even part only",
}
_STACKED = {
    "mirrored": "the odd panel cannot be mirrored (odd is antisymmetric) and both panels share "
                "one field axis",
    "both_pairs": "both_pairs is a single-panel diagnostic of the even part",
    "half": "no stacked figure on B >= 0 yet (use mr_display paired)",
    "measured": "the stacked figure draws the genuine pairs at their own sign (use mr_display "
                "paired)",
}


def expected(parts, style, how, layout, kind):
    """The exact decline text of a cell, or None when it must render."""
    if kind == KOH:
        p = parts or "even"
        return None if p == "even" else (
            f"{P}{kind} with mr_parts {p}: the Kohler plot is the even part only (Kohler's "
            "rule scales the symmetric MR)")
    if kind == MRT:
        if parts == "even+raw" and style == "lines":
            return (f"{P}{kind} with mr_parts even+raw, raw_style lines: MR(T) draws the raw "
                    "points as hollow markers only (raw_style markers)")
        return None
    if layout == "stacked":
        p = parts or "even"
        if p != "even":
            return (f"{P}mr_layout stacked with mr_parts {p}: the stacked layout draws the even "
                    "part over the odd part (use mr_parts even)")
        if how in _STACKED:
            return f"{P}mr_layout stacked with mr_display {how}: {_STACKED[how]}"
        return None
    p = parts or ("even+raw" if how == "paired" else "even")
    eff = how or ("paired" if (p == "even+raw" and style == "lines") else "measured")
    if (p, eff) in _LOOP:
        return f"{P}mr_parts {p} with mr_display {how or 'auto'}: {_LOOP[(p, eff)]}"
    if p == "even+raw":
        st = style or ("lines" if eff == "paired" else "markers")
        if eff == "measured" and st == "lines":
            return (f"{P}mr_parts even+raw, raw_style lines with mr_display {how}: with "
                    "mr_display measured the raw loop is drawn as hollow markers only "
                    "(raw_style markers); raw lines go with mr_display paired")
        if eff == "paired" and st == "markers":
            return (f"{P}mr_parts even+raw, raw_style markers with mr_display {how}: with "
                    "mr_display paired the raw loop is drawn as thin lines only (raw_style "
                    "lines); raw markers go with mr_display measured")
    return None


CELLS = [(w, h, lay, k) for k in KINDS for w in WHATS for h in HOWS for lay in LAYOUTS]


def _ident(c):
    (parts, style), how, lay, kind = c
    return f"{kind}|{parts or 'auto'}/{style or 'auto'}|{how or 'auto'}|{lay or 'single'}"


@pytest.mark.parametrize("cell", CELLS, ids=[_ident(c) for c in CELLS])
def test_g5_matrix_cell(fm, cell):
    (parts, style), how, lay, kind = cell
    spec = PlotSpec(mr_parts=parts, raw_style=style, mr_display=how, mr_layout=lay)
    want = expected(parts, style, how, lay, kind)
    if want is not None:
        with pytest.raises(MRDeclined) as e:
            render_kind(fm, kind, spec)
        assert str(e.value) == want
        return
    fig = render_kind(fm, kind, spec)
    try:
        assert any(len(_plotted_data_lines(ax)) for ax in fig.axes), "a valid cell drew nothing"
    finally:
        plt.close(fig)


def test_g5_counts():
    declined = sum(expected(w[0], w[1], h, lay, k) is not None for (w, h, lay, k) in CELLS)
    # 3 kinds x 7 WHAT x 6 HOW x 2 LAYOUT; the loop kind carries most declines
    assert len(CELLS) == 252
    assert 0 < declined < len(CELLS)


def test_declined_cell_is_plot_null_with_reason_in_cli(tmp_path):
    r = subprocess.run([sys.executable, "-m", "cryosweep_cli", "plot",
                        str(FIXT / "rho_mr_fm_synth.dat"), "--plot-kind", LOOP,
                        "--mr-parts", "odd", "--mr-display", "mirrored", "--out",
                        str(tmp_path / "f")], capture_output=True, text=True, encoding="utf-8",
                       cwd=ROOT)
    env = json.loads(r.stdout)
    assert r.returncode in (0, 11)
    assert env["data"]["plot"] is None
    assert any(w.endswith(expected("odd", None, "mirrored", None, LOOP))
               for w in env["warnings"]), env["warnings"]
    assert not list(tmp_path.glob("*.png"))


# ---- each knob alone, the others at auto, renders (R3) -------------------------------------
ALONE = ([{"mr_parts": v} for v in ("even", "raw", "odd", "even+raw")]
         + [{"raw_style": v} for v in ("auto", "lines", "markers")]
         + [{"mr_display": v} for v in ("auto", "mirrored", "measured", "paired", "half",
                                        "both_pairs")]
         + [{"mr_layout": v} for v in ("single", "stacked")])


@pytest.mark.parametrize("knob", ALONE, ids=[f"{k}={v}" for d in ALONE for k, v in d.items()])
def test_each_knob_alone_renders(fm, knob):
    fig = render_kind(fm, LOOP, PlotSpec(**knob))
    try:
        assert any(len(_plotted_data_lines(ax)) for ax in fig.axes)
    finally:
        plt.close(fig)


# ---- old spellings through model_copy (no validator) == the new spelling -------------------
def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=80)
    plt.close(fig)
    buf.seek(0)
    return plt.imread(buf)


OLD_NEW = [
    ({"mr_display": "lines_even"},
     {"mr_parts": "even+raw", "raw_style": "lines", "mr_display": "paired"}),
    ({"mr_display": "stacked"}, {"mr_layout": "stacked", "mr_display": "paired"}),
    ({"mr_parts": "both"}, {"mr_parts": "even+raw", "raw_style": "markers"}),
    ({"mr_parts": "both", "mr_display": "measured"},
     {"mr_parts": "even+raw", "raw_style": "markers", "mr_display": "measured"}),
    ({"mr_parts": "odd", "mr_display": "lines_even"},
     {"mr_parts": "even+raw", "raw_style": "lines", "mr_display": "paired"}),
]


@pytest.mark.parametrize("old,new", OLD_NEW, ids=[json.dumps(o) for o, _n in OLD_NEW])
def test_model_copy_old_spelling_renders_like_the_alias(fm, old, new):
    a = _png(render_kind(fm, LOOP, PlotSpec().model_copy(update=old)))
    b = _png(render_kind(fm, LOOP, PlotSpec(**new)))
    assert a.shape == b.shape and np.array_equal(a, b)


# ---- the display aliases are scoped to the kinds that honour mr_display ------------------------
# At P0 mr_display was a silent no-op on MR(T) and Kohler, so `plot --all --mr-display lines_even`
# still drew them. The display alias (lines_even / stacked) is therefore dropped there, never
# expanded into mr_parts even+raw / raw_style lines (which MR(T) and Kohler decline). The mr_parts
# alias (both) stays unconditional: MR(T) honoured mr_parts at P0.
SCOPED = [
    (MRT, {"mr_display": "lines_even"}, {}),
    (MRT, {"mr_display": "stacked"}, {}),
    (MRT, {"mr_parts": "even", "mr_display": "lines_even"}, {"mr_parts": "even"}),
    (MRT, {"mr_parts": "both", "mr_display": "lines_even"},
     {"mr_parts": "even+raw", "raw_style": "markers"}),
    (MRT, {"mr_parts": "raw", "mr_display": "stacked"}, {"mr_parts": "raw"}),
    (KOH, {"mr_display": "lines_even"}, {}),
    (KOH, {"mr_display": "stacked"}, {}),
    (KOH, {"mr_parts": "even", "mr_display": "lines_even"}, {"mr_parts": "even"}),
]


@pytest.mark.parametrize("kind,old,new", SCOPED,
                         ids=[f"{k}|{json.dumps(o)}" for k, o, _n in SCOPED])
def test_display_alias_is_ignored_on_mr_t_and_kohler(fm, kind, old, new):
    a = _png(render_kind(fm, kind, PlotSpec().model_copy(update=old)))   # CLI / GUI path
    b = _png(render_kind(fm, kind, PlotSpec(**new)))
    assert a.shape == b.shape and np.array_equal(a, b)


def test_layout_file_drops_display_alias_on_mr_t_and_kohler_only():
    lay = PlotLayout.model_validate({"plots": [
        {"kind": k, "spec": {"mr_display": "lines_even"}} for k in (LOOP, MRT, KOH)]})
    by = {e.kind: e.spec for e in lay.plots}
    assert (by[LOOP].mr_parts, by[LOOP].raw_style, by[LOOP].mr_display) == \
        ("even+raw", "lines", "paired")
    for k in (MRT, KOH):
        assert (by[k].mr_parts, by[k].raw_style, by[k].mr_display) == (None, None, None), k
    lay = PlotLayout.model_validate({"plots": [
        {"kind": MRT, "spec": {"mr_parts": "both", "mr_display": "stacked"}}]})
    s = lay.plots[0].spec
    assert (s.mr_parts, s.raw_style, s.mr_layout, s.mr_display) == \
        ("even+raw", "markers", None, None)


def test_cli_all_with_old_display_still_draws_mr_t(tmp_path):
    r = subprocess.run([sys.executable, "-m", "cryosweep_cli", "plot",
                        str(FIXT / "rho_mr_fm_synth.dat"), "--all", "--mr-parts", "even",
                        "--mr-display", "lines_even", "--out", str(tmp_path / "fig")],
                       capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    env = json.loads(r.stdout)
    assert not [w for w in env["warnings"] if "MR figure declined" in w], env["warnings"]
    for k in (LOOP, MRT, KOH):
        assert (tmp_path / f"fig_{k}.png").exists(), k


def test_file_spelling_is_migrated_by_the_before_validator():
    s = PlotSpec.model_validate({"mr_display": "lines_even"})
    assert (s.mr_parts, s.raw_style, s.mr_display) == ("even+raw", "lines", "paired")
    s = PlotSpec.model_validate({"mr_display": "stacked", "mr_parts": "odd"})
    assert (s.mr_layout, s.mr_display, s.mr_parts) == ("stacked", "paired", "odd")
    s = PlotSpec.model_validate({"mr_parts": "both", "raw_style": "lines"})
    assert (s.mr_parts, s.raw_style) == ("even+raw", "lines")    # explicit raw_style kept
    lay = PlotLayout.model_validate({"plots": [{"kind": LOOP, "spec": {"mr_parts": "both"}}]})
    assert lay.plots[0].spec.raw_style == "markers"


def test_store_migrates_old_spellings(tmp_path):
    from cryosweep_core.plotting.presets import load_store
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"version": 4, "presets": [{"name": "x", "probe": "resistivity",
                 "layout": {"plots": [{"kind": LOOP, "spec": {"mr_display": "lines_even"}}]}}]}),
                 encoding="utf-8")
    spec = load_store(p).presets[0].layout.plots[0].spec
    assert (spec.mr_parts, spec.raw_style, spec.mr_display) == ("even+raw", "lines", "paired")


def test_cli_reports_deprecated_spelling(tmp_path):
    lay = tmp_path / "lay.json"
    lay.write_text(json.dumps({"plots": [{"kind": LOOP, "spec": {"mr_display": "lines_even"}}]}),
                   encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "cryosweep_cli", "plot",
                        str(FIXT / "rho_mr_fm_synth.dat"), "--plot-kind", LOOP, "--mr-parts",
                        "both", "--layout-file", str(lay), "--out",
                        str(tmp_path / "f")], capture_output=True, text=True, encoding="utf-8",
                       cwd=ROOT)
    env = json.loads(r.stdout)
    deps = env["data"]["deprecations"]
    assert {(d["option"], d["value"], d["where"]) for d in deps} == {
        ("spec.mr_parts", "both", "flag"), ("spec.mr_display", "lines_even", "--layout-file")}
    assert all(d["since"] == "0.8.0" and d["removed_in"] == "0.10.0"
               and d["tier"] == "deprecated" for d in deps)
    assert sum(w.startswith("deprecated: ") for w in env["warnings"]) == 2
    assert env["data"]["plot"] is not None


def test_options_list_deprecated_values():
    from cryosweep_core.plotting.options import BY_NAME, deprecated_values
    vals = {(d["option"], d["value"]) for d in deprecated_values()}
    assert vals == {("spec.mr_parts", "both"), ("spec.mr_display", "lines_even"),
                    ("spec.mr_display", "stacked")}
    assert BY_NAME["spec.raw_style"].cli == ("--raw-style",)
    assert BY_NAME["spec.mr_layout"].cli == ("--mr-layout",)
