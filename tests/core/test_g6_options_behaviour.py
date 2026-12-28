"""Consolidation gate G6 (stage C): every CLI figure option does something or says so.

Table-driven over OPTIONS: for each (option, kind, fixture) row, the figure drawn with the
option differs from the default figure OR the D4 no-effect warning for it is emitted. Every
OPTIONS entry with a CLI flag has at least one row (the table is checked against OPTIONS), so a
new flag without a row fails here. Rows marked `acts` must change the figure (the option is
claimed to act there); rows marked `warns` must warn (the option does not apply there).

Only examples/ and committed fixtures (or a committed fixture maker writing into tmp): the CI
skip ceiling has no room for local data.
"""
from __future__ import annotations

import dataclasses
import functools
import io
import json
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting import options as O
from cryosweep_core.plotting.acted import track
from cryosweep_core.plotting.export import save_figure
from cryosweep_core.plotting.render import render_kind
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec, RoleStyle
from cryosweep_core.registry import build_default_registry

matplotlib.use("Agg")
ROOT = pathlib.Path(__file__).resolve().parents[2]
EX = ROOT / "examples"
FIX = pathlib.Path(__file__).parent / "fixtures"

VSM, RHO, SEMI, HC = (EX / "magnetization_vsm.dat", EX / "resistivity_superconductor.dat",
                      EX / "resistivity_semiconductor.dat", EX / "heat_capacity.dat")
MR = FIX / "rho_mr_fm_synth.dat"
VSMMF = EX / "magnetization_vsm_multifield.dat"
HALL = FIX / "hall_synth.dat"
HALLT = FIX / "hall_tdep_synth.dat"
# written into a tmp dir by committed fixture makers
AHE = "ahe"                          # fixtures/make_hall_ahe.py
REPEAT = "repeat"                    # fixtures/make_hall_repeat_loops.py, two agreeing loops
MR4 = "mr4"                          # test_resistivity_mr_common_field.write_loops, 4 loops
BASE = GlobalStyle(dpi=40)


@dataclasses.dataclass(frozen=True)
class Row:
    name: str            # OPTIONS name
    flag: str            # as typed
    path: object
    kind: str
    expect: str          # "acts" (the figure changes) | "warns" (the no-effect warning)
    spec: tuple = ()     # PlotSpec updates
    style: tuple = ()    # GlobalStyle updates
    cfg: str = "{}"      # RunConfig overrides (JSON)
    base_cfg: str = "{}"  # the default figure's RunConfig (e.g. --ahe-branch on)
    tight: bool = False


def S(name, flag, value, path, kind, expect="acts"):
    return Row(name, flag, path, kind, expect, spec=((name.split(".", 1)[1], value),))


def St(name, flag, value, path, kind, expect="acts"):
    return Row(name, flag, path, kind, expect, style=((name.split(".", 1)[1], value),))


def C(name, flag, cfg, path, kind, expect="acts", base="{}"):
    return Row(name, flag, path, kind, expect, cfg=json.dumps(cfg), base_cfg=base)


def _h(extra=None, probe="hall"):
    """A Hall RunConfig: wiring and thickness (sample inputs) plus `extra`."""
    h = {"hall_channel": 1, "thickness_mm": 0.05}
    if probe == "hall_tdep":
        h["longitudinal_channel"] = 2
    return {"probe_override": probe, "hall": {**h, **(extra or {})}}


_AHE_ON = _h({"ahe_branch": True})


def _ahe(extra):
    return json.dumps(_h({"ahe_branch": True, **extra}))


GRID = [[2.0, 0.5], [9.0, 1.0]]
ROWS = [
    # ---- PlotSpec
    S("spec.mr_parts", "--mr-parts raw", "raw", MR, "resistivity_mr_pct"),
    S("spec.mr_parts", "--mr-parts odd", "odd", MR, "resistivity_mr_pct_t"),
    S("spec.mr_parts", "--mr-parts odd", "odd", RHO, "resistivity_rho_t", "warns"),
    Row("spec.raw_style", "--raw-style markers", MR, "resistivity_mr_pct", "acts",
        spec=(("mr_parts", "even+raw"), ("mr_display", "paired"), ("raw_style", "lines"))),
    S("spec.raw_style", "--raw-style lines", "lines", MR, "resistivity_mr_pct", "warns"),
    S("spec.mr_display", "--mr-display half", "half", MR, "resistivity_mr_pct"),
    S("spec.mr_display", "--mr-display half", "half", MR, "resistivity_kohler", "warns"),
    S("spec.mr_layout", "--mr-layout stacked", "stacked", MR, "resistivity_mr_pct"),
    S("spec.mr_layout", "--mr-layout stacked", "stacked", MR, "resistivity_mr_pct_t", "warns"),
    S("spec.mr_fields_T", "--mr-fields 1", [1.0], MR, "resistivity_mr_pct_t"),
    S("spec.mr_fields_T", "--mr-fields 1", [1.0], MR, "resistivity_mr_pct", "warns"),
    S("spec.mr_raw_fallback", "--mr-raw-fallback", True, RHO, "resistivity_rho_t", "warns"),
    S("spec.mr_loops_T", "--mr-loops-t 0:1000", (0.0, 1000.0), MR, "resistivity_mr_pct"),
    S("spec.mr_loops_T", "--mr-loops-t 0:1000", (0.0, 1000.0), RHO, "resistivity_rho_t",
      "warns"),
    S("spec.loop_lines_only", "--lines-only", True, MR, "resistivity_mr"),
    S("spec.loop_lines_only", "--lines-only", True, MR, "resistivity_mr_pct_t", "warns"),
    S("spec.mr_exclude_loops", "--mr-exclude-loops 0", [0], MR4, "resistivity_kohler"),
    S("spec.mr_exclude_loops", "--mr-exclude-loops 0", [0], VSM, "inverse_chi", "warns"),
    S("spec.thin", "--thin 3", 3, RHO, "resistivity_rho_t"),
    S("spec.thin", "--thin 3", 3, MR, "resistivity_mr_pct"),
    S("spec.axes_from_zero", "--axes-from-zero xy", "xy", RHO, "resistivity_rho_t"),
    S("spec.field_grid", "--field-grid 2:0.5,9:1", GRID, MR, "resistivity_mr"),
    S("spec.field_grid", "--field-grid 2:0.5,9:1", GRID, RHO, "resistivity_rho_t", "warns"),
    S("spec.split_t_K", "--mr-split-t 0", 0.0, MR, "resistivity_mr_pct"),
    S("spec.split_t_K", "--mr-split-t 20", 20.0, VSM, "inverse_chi", "warns"),
    S("spec.cp_fits", "--cp-fits all", "all", HC, "cp_over_t"),
    S("spec.cp_fits", "--cp-fits all", "all", HC, "hc_full_cp_t", "warns"),
    S("spec.fit_line", "--no-fit-lines", False, VSM, "inverse_chi"),
    S("spec.fit_line", "--no-fit-lines", False, HC, "cp_over_t"),
    S("spec.fit_line", "--no-fit-lines", False, MR, "resistivity_mr", "warns"),
    S("spec.title", "--title G6", "G6", RHO, "resistivity_rho_t"),
    S("spec.title", "--title G6", "G6", MR, "resistivity_mr_pct"),
    S("spec.legend_on", "--no-legend", False, MR, "resistivity_mr_pct"),
    S("spec.legend_on", "--no-legend", False, HC, "cp_over_t"),
    S("spec.annotation", "--no-annotation", False, HC, "cp_over_t"),
    S("spec.annotation", "--no-annotation", False, SEMI, "resistivity_arrhenius"),
    S("spec.annotation", "--no-annotation", False, MR, "resistivity_mr_pct", "warns"),
    # ---- GlobalStyle / the tdep role
    St("style.dpi", "--dpi 30", 30, RHO, "resistivity_rho_t"),
    St("style.fit_color", "--fit-color red", "red", VSM, "inverse_chi"),
    St("style.fit_color", "--fit-color red", "red", MR, "resistivity_mr", "warns"),
    St("style.channel_labels", "--channel-label 2=A", {2: "A"}, MR, "resistivity_mr_pct"),
    St("style.channel_labels", "--channel-label 1=A", {1: "A"}, HC, "cp_over_t", "warns"),
    St("style.size_preset", "--figure-preset paper-1col", "paper-1col", HC, "cp_over_t"),
    St("style.style_preset", "--style-preset project", "project", MR, "resistivity_mr_pct"),
    Row("style.tdep.bin_segments", "--bin-segments 2:20:0.5,20:400:20", RHO,
        "resistivity_rho_t", "acts",
        style=(("tdep", RoleStyle(**{**GlobalStyle().tdep.model_dump(),
                                    "bin_segments": [(2.0, 20.0, 0.5), (20.0, 400.0, 20.0)]})),)),
    Row("style.tdep.bin_segments", "--bin-segments 2:20:0.5,20:400:20", MR,
        "resistivity_mr_pct", "warns",
        style=(("tdep", RoleStyle(**{**GlobalStyle().tdep.model_dump(),
                                    "bin_segments": [(2.0, 20.0, 0.5), (20.0, 400.0, 20.0)]})),)),
    Row("style.tdep.bin_fine", "--bin-fine 8:3:0.1", RHO, "resistivity_rho_t", "acts",
        style=(("tdep", RoleStyle(**{**GlobalStyle().tdep.model_dump(),
                                    "bin_fine_center_K": 8.0, "bin_fine_halfwidth_K": 3.0,
                                    "bin_fine_width_K": 0.1})),)),
    Row("save.tight", "--tight", RHO, "resistivity_rho_t", "acts", tight=True),
    # ---- RunConfig (analysis options that change figures)
    C("config.unit_system", "--unit-system SI", {"unit_system": "SI"}, VSM, "inverse_chi"),
    C("config.stability.max_gap_s", "--max-gap-s 0", {**_h(), "stability": {"max_gap_s": None}},
      REPEAT, "hall_rh_t", base=json.dumps(_h())),
    C("config.resistivity.power_law_fit_min_k", "--rho-fit-tmin 12",
      {"resistivity": {"power_law_fit_min_k": 12.0}}, RHO, "resistivity_rho_t"),
    C("config.resistivity.power_law_fit_max_k", "--rho-fit-tmax 15",
      {"resistivity": {"power_law_fit_max_k": 15.0}}, RHO, "resistivity_rho_t"),
    C("config.resistivity.mr_field_T", "--mr-field 1", {"resistivity": {"mr_field_T": 1.0}}, MR,
      "resistivity_mr_pct_t"),
    C("config.resistivity.mr_symmetrization", "--no-mr-symmetrization",
      {"resistivity": {"mr_symmetrization": False}}, MR, "resistivity_mr_pct"),
    C("config.resistivity.mr_rho0_baseline", "--mr-rho0 main_post_mean",
      {"resistivity": {"mr_rho0_baseline": "main_post_mean"}}, MR, "resistivity_mr_pct"),
    C("config.resistivity.mr_rho0_down", "--mr-rho0-down nearest",
      {"resistivity": {"mr_rho0_down": "nearest"}}, MR, "resistivity_mr_pct"),
    C("config.resistivity.mr_rho0_down", "--mr-rho0-down nearest",
      {"resistivity": {"mr_rho0_down": "nearest"}}, VSM, "inverse_chi", "warns"),
    C("config.vsm.cw_fit_min_k", "--cw-tmin 60", {"vsm": {"cw_fit_min_k": 60.0}}, VSM,
      "inverse_chi"),
    C("config.vsm.cw_fit_max_k", "--cw-tmax 150", {"vsm": {"cw_fit_max_k": 150.0}}, VSM,
      "inverse_chi"),
    C("config.vsm.cw_mod_fit_min_k", "--cw-mod-tmin 50", {"vsm": {"cw_mod_fit_min_k": 50.0}},
      VSMMF, "inverse_chi"),
    C("config.vsm.cw_mod_fit_max_k", "--cw-mod-tmax 150", {"vsm": {"cw_mod_fit_max_k": 150.0}},
      VSM, "inverse_chi"),
    # the T_max ladder changes the window spread in the RESULT; the figure shows it only when
    # it flips the window-sensitive tag (no committed fixture does): checked on the JSON
    C("config.vsm.cw_ladder_tmax_k", "--cw-ladder-tmax 100,200",
      {"vsm": {"cw_ladder_tmax_k": [100.0, 200.0]}}, VSM, "inverse_chi", "result"),
    C("config.vsm.cw_curve_max_k", "--cw-curve-max 500", {"vsm": {"cw_curve_max_k": 500.0}},
      VSM, "inverse_chi"),
    C("config.vsm.cw_curve_max_k", "--cw-curve-max 120", {"vsm": {"cw_curve_max_k": 120.0}},
      RHO, "resistivity_rho_t", "warns"),
    C("config.hall.combine_repeat_loops", "--combine-repeat-loops",
      _h({"combine_repeat_loops": True}), REPEAT, "hall_rh_t", base=json.dumps(_h())),
    C("config.hall.temp_interval", "--temp-interval 30",
      _h({"temp_interval": 30.0}, "hall_tdep"), HALLT, "hall_tdep_RH_T",
      base=json.dumps(_h(None, "hall_tdep"))),
    # item 57: without the flag the mixed cooling/warming +-B pairs publish no density
    C("config.hall.tdep_allow_mixed_pairs", "--allow-mixed-pairs",
      _h({"tdep_allow_mixed_pairs": True}, "hall_tdep"), EX / "hall_mixed_sweeps.dat",
      "hall_tdep_n_T", base=json.dumps(_h(None, "hall_tdep"))),
    C("config.hall.skip_rows", "--skip-rows 40", _h({"skip_rows": 40}), HALL,
      "hall_rxy_vs_B", base=json.dumps(_h())),
    C("config.hall.fit_bmax_T", "--hall-fit-bmax 1", _h({"fit_bmax_T": 1.0}), HALL,
      "hall_rh_t", base=json.dumps(_h())),
    C("config.hall.fit_through_origin", "--hall-fit-through-origin",
      _h({"fit_through_origin": True}), HALL, "hall_rh_t", base=json.dumps(_h())),
    C("config.hall.ahe_branch", "--ahe-branch", _AHE_ON, AHE, "hall_ahe_t",
      base=json.dumps(_h())),
    C("config.hall.ahe_b_min_T", "--ahe-bmin 2", json.loads(_ahe({"ahe_b_min_T": 2.0})), AHE,
      "hall_ahe_t", base=json.dumps(_AHE_ON)),
    C("config.hall.ahe_drift", "--no-ahe-drift", json.loads(_ahe({"ahe_drift": False})), AHE,
      "hall_ahe_t", base=json.dumps(_AHE_ON)),
    C("config.hall.ahe_coercive_field_T", "--ahe-hc 150:0.5,200:0.5",
      json.loads(_ahe({"ahe_coercive_field_T": {"150": 0.5, "200": 0.5}})), AHE,
      "hall_ahe_t", base=json.dumps(_AHE_ON)),
    C("config.hall.ahe_hc_margin_T", "--ahe-hc-margin 1.5",
      json.loads(_ahe({"ahe_hc_margin_T": 1.5})), AHE, "hall_ahe_t",
      base=json.dumps(_AHE_ON)),
    C("config.hall.ahe_drop_first", "--ahe-keep-first",
      json.loads(_ahe({"ahe_drop_first": False})), AHE, "hall_ahe_t",
      base=json.dumps(_AHE_ON)),
]


@functools.lru_cache(maxsize=None)
def _made(key):
    """A fixture written by a committed maker into a tmp dir."""
    import tempfile
    d = pathlib.Path(tempfile.mkdtemp(prefix="g6_"))
    if key == AHE:
        import tests.core.fixtures.make_hall_ahe as mk
        mk.write_hall_ahe(d / "ahe_synth.dat")
        return d / "ahe_synth.dat"
    if key == REPEAT:
        from tests.core.fixtures.make_hall_repeat_loops import write_hall_repeat_loops
        p = d / "repeat_synth.dat"
        write_hall_repeat_loops(p, series_temps=((200.0,), (200.0,)),
                                series=({"slope": 4.0e-4, "offset": 1.0e-3},))
        return p
    from tests.core.test_resistivity_mr_common_field import LOOPS, write_loops
    return write_loops(d / "mr4_synth.dat", LOOPS)


@functools.lru_cache(maxsize=None)
def _res(path, cfg_json):
    if isinstance(path, str):
        path = _made(path)
    cfg = json.loads(cfg_json)
    rc = RunConfig.load(**cfg) if cfg else RunConfig.load()
    return analyze_file(load_dat(str(path)), rc, build_default_registry())


def _pixels(res, kind, spec, style, tight=False):
    fig = render_kind(res, kind, spec, style)
    buf = io.BytesIO()
    import tempfile
    d = pathlib.Path(tempfile.mkdtemp(prefix="g6px_"))
    out = save_figure(fig, d / "f", style, spec=spec, fmt="png", tight=tight)
    plt.close(fig)
    import matplotlib.image as mpimg
    return mpimg.imread(out)


def run_row(r: Row):
    """(changed, warnings) for one row."""
    base_res = _res(r.path, r.base_cfg)
    res = _res(r.path, r.cfg) if r.cfg != "{}" else base_res
    spec = PlotSpec().model_copy(update=dict(r.spec))          # the CLI path (model_copy)
    style = BASE.model_copy(update=dict(r.style))
    try:
        a = _pixels(base_res, r.kind, PlotSpec(), BASE)
    except (ValueError, KeyError):
        a = None                                              # the default draws nothing
    with track() as seen:
        try:
            b = _pixels(res, r.kind, spec, style, tight=r.tight)
        except (ValueError, KeyError):
            b = None                                          # declined / not drawable
    probe = (res.data or {}).get("probe")
    w = O.no_effect_warnings([(r.name, r.flag)], [(r.kind, probe, seen)])
    changed = b is not None and (a is None or a.shape != b.shape or not np.array_equal(a, b))
    return changed, w


def test_every_cli_option_has_a_row():
    covered = {r.name for r in ROWS}
    missing = [o.name for o in O.OPTIONS if o.cli and o.tier != "deprecated"
               and o.name not in covered]
    assert not missing, f"G6: CLI options without a behaviour row: {missing}"


@pytest.mark.parametrize("row", ROWS, ids=[f"{r.flag}@{r.kind}" for r in ROWS])
def test_g6_option_changes_the_figure_or_warns(row):
    if row.expect == "result":
        a, b = _res(row.path, row.base_cfg), _res(row.path, row.cfg)
        assert json.dumps(a.data, sort_keys=True, default=str) != json.dumps(
            b.data, sort_keys=True, default=str), f"{row.flag}: the result did not change"
        return
    changed, w = run_row(row)
    assert changed or w, f"{row.flag} on {row.kind}: the figure did not change and no warning"
    if row.expect == "acts":
        assert changed and not w, (row.flag, row.kind, changed, w)
    else:
        assert w and row.kind in w[0], (row.flag, row.kind, w)
