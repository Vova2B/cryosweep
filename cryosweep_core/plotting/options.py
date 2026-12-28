"""OPTIONS: the registry of figure options (consolidation D3/D8, stage A). METADATA ONLY.

One entry per figure-affecting option -- every PlotSpec, GlobalStyle and RoleStyle field -- and
per analysis option (RunConfig) that changes what a figure shows. It describes; it generates
nothing in argparse: cryosweep_cli/__main__.py:build_parser stays hand-written (its bespoke
parsing of the field grid, LO:HI, N=TEXT and T:H:W, and its None = "only overridden when typed"
defaults are deliberate). tests/core/test_options_gates.py keeps the two in step:
  G1  parser options <-> OPTIONS cli flags (plus CLI_NOT_OPTIONS) is a bijection, choices equal
      the model's Literal values, every PlotSpec/GlobalStyle/RoleStyle field is covered;
  G1b every key a named preset sets is an OPTIONS name;
  G2  the options block in skill/cryosweep/SKILL.md equals skill_block().
Consumers: `cryosweep options [--kind KEY] [--json]`, `cryosweep plots <file>` (per-kind
`options`), tools/gen_skill_options.py.

Entry fields:
  name      the key's path from the root of the file that holds it: "spec.<field>" (a
            --layout-file's plots[].spec), "style.<field>" / "style.<role>.<field>" (a
            --style-file), "config.<section>.<field>" (a --config RunConfig). Unique.
  target    spec | style | style.tdep | role (style.loop / style.sparse) | config
  fields    the model fields the option writes (several for --bin-fine)
  cli       the flag(s), or () when the key is layout/style/config-file only; then
            layout_only says why (the waiver G1 requires)
  dest      the argparse dest of the flag, or None
  type, choices  from the model annotation (choices = its Literal values)
  default   the EFFECTIVE default (what is drawn when nothing is set); default_note says what a
            None/auto means where the value alone does not
  kinds     "*" (every kind), "probe:<probe>" (every kind of that probe) or kind keys
  tier      general | advanced | deprecated;  since / removed_in: versions (since "0.8.0" =
            present in the first release that carries this registry)
Qt-free (core invariant).
"""
from __future__ import annotations

import dataclasses
import typing

ALL = "*"
_SINCE = "0.8.0"
TARGETS = {
    "spec": "per plot: plots[].spec in a --layout-file (PlotSpec)",
    "style": "global: a --style-file (GlobalStyle)",
    "style.tdep": "global: the tdep role, style file key \"tdep\" (RoleStyle)",
    "role": "global: the loop / sparse roles, style file keys \"loop\" / \"sparse\" (RoleStyle)",
    "config": "analysis: a --config RunConfig; changes the result JSON/CSV and every figure drawn from it",
    "save": "save time: how the plot command writes the file (no model field)",
}
TIERS = ("general", "advanced", "deprecated")

_DERIVE = object()

# waiver reasons for keys without a CLI flag (G1: every such entry carries one)
_LAYOUT = "layout file only (plots[].spec); no CLI flag yet"
_LAYOUT_GUI = "layout file and GUI; no CLI flag yet"
_STYLE = "style file only; no CLI flag"
_STYLE_GUI = "style file and GUI; no CLI flag"
_ROLE = "style file only (role block); no CLI flag"

# kind groups (render.py / split.py hold the sets the renderer reads)
_MR_PARTS = ("resistivity_mr_pct", "resistivity_mr_pct_t")
_MR_FILTER = ("resistivity_mr", "resistivity_mr_pct", "resistivity_mr_pct_t", "resistivity_kohler")
_MR_LOOPS_KOHLER = ("resistivity_mr", "resistivity_mr_pct", "resistivity_kohler")
_FIELD_LOOPS = ("hall_ahe_loop", "hall_asym_vs_B", "hall_raw_vs_asym", "hall_rxy_vs_B",
                "hall_tdep_asym_vs_B", "hall_two_panel", "resistivity_kohler", "resistivity_mr",
                "resistivity_mr_pct", "vsm_mh")
_TTO_BAND = ("tto_kappa_t", "tto_seebeck_t", "tto_summary_t", "tto_zt_t")
#: T2: the kinds that draw a fit/value text block (spec.annotation hides every one of them)
_ANNOTATION = ("cp_over_t", "hc_c_over_t_linear", "hc_entropy_vs_t", "inverse_chi",
               "resistivity_arrhenius", "resistivity_rho_t")


@dataclasses.dataclass(frozen=True)
class Option:
    name: str
    target: str
    fields: tuple
    cli: tuple = ()
    kinds: tuple = (ALL,)
    tier: str = "advanced"
    help: str = ""
    layout_only: str | None = None
    default: typing.Any = _DERIVE
    default_note: str | None = None
    type: str | None = None
    since: str = _SINCE
    removed_in: str | None = None
    # deprecated VALUES of this option (consolidation D1 aliases): see DEPRECATED_VALUES
    deprecated_values: tuple = ()
    # the argparse dest when it is not derived from the first flag (--fit-lines -> fit_line)
    argdest: str | None = None

    @property
    def dest(self):
        if self.argdest:
            return self.argdest
        return self.cli[0].lstrip("-").replace("-", "_") if self.cli else None


def _o(name, target, fields=None, **kw):
    if fields is None:
        fields = (name.rsplit(".", 1)[-1],)
    elif isinstance(fields, str):
        fields = (fields,)
    if isinstance(kw.get("cli"), str):
        kw["cli"] = (kw["cli"],)
    if isinstance(kw.get("kinds"), str):
        kw["kinds"] = (kw["kinds"],)
    return Option(name=name, target=target, fields=tuple(fields), **kw)


def _spec(f, **kw):
    kw.setdefault("layout_only", None if kw.get("cli") else _LAYOUT)
    return _o(f"spec.{f}", "spec", **kw)


def _style(f, **kw):
    kw.setdefault("layout_only", None if kw.get("cli") else _STYLE)
    return _o(f"style.{f}", "style", **kw)


def _role(role, f, **kw):
    kw.setdefault("layout_only", None if kw.get("cli") else _ROLE)
    return _o(f"style.{role}.{f}", "style.tdep" if role == "tdep" else "role",
              fields=kw.pop("fields", f), **kw)


def _cfg(path, **kw):
    kw.setdefault("tier", "advanced")
    return _o(f"config.{path}", "config", **kw)


_ROLE_HELP = {
    "marker_fill": "open or filled markers for this role's data series",
    "markers": "draw markers on this role's data series",
    "marker_size": "marker size (pt) for this role",
    "line": "join this role's points with a line",
    "line_width": "line width (pt) for this role",
    "edge_width": "marker edge width (pt) for this role; None = as drawn",
}


def _role_entries():
    out = []
    for role, kinds in (("tdep", (ALL,)), ("loop", (ALL,)), ("sparse", (ALL,))):
        for f, h in _ROLE_HELP.items():
            out.append(_role(role, f, kinds=kinds, help=h))
    out += [
        _role("tdep", "bin_k", help="average the drawn temperature-axis points in bins this wide (K); "
              "not on a series spanning fewer than 40 bins"),
        _role("tdep", "bin_segments", cli="--bin-segments", default_note="None = bin_k",
              help="adaptive temperature bins T_LO:T_HI:WIDTH,...; replaces bin_k; display only"),
        _role("tdep", "bin_fine", cli="--bin-fine",
              fields=("bin_fine_center_K", "bin_fine_halfwidth_K", "bin_fine_width_K"),
              type="T_C:HALFWIDTH:WIDTH", default_note="None = off",
              help="one fine temperature-bin segment centred on T_C (tdep role)"),
    ]
    return out


def _deprecated_of(field):
    from cryosweep_core.plotting.mrmodel import ALIASES
    return tuple(v for (f, v) in ALIASES if f == field)


def _replacement_text(field, value) -> str:
    from cryosweep_core.plotting.mrmodel import ALIASES
    return ", ".join(f"{k} {v}" for k, v in ALIASES[(field, value)].items())


def deprecated_values() -> list:
    """The deprecated option VALUES (consolidation D1 aliases), each with what it stands for."""
    from cryosweep_core.plotting.mrmodel import (ALIASES, DEPRECATED_REMOVED_IN,
                                                 DEPRECATED_SINCE)
    out = []
    for (field, value), repl in ALIASES.items():
        o = BY_NAME[f"spec.{field}"]
        out.append({"option": o.name, "flag": o.cli[0] if o.cli else None, "value": value,
                    "replacement": dict(repl), "replacement_text": _replacement_text(field, value),
                    "tier": "deprecated", "since": DEPRECATED_SINCE,
                    "removed_in": DEPRECATED_REMOVED_IN})
    return out


def deprecation_for(field, value) -> dict | None:
    """The DEPRECATED_VALUES entry for spec.<field> = value, or None."""
    return next((d for d in deprecated_values()
                 if d["option"] == f"spec.{field}" and d["value"] == value), None)


def deprecation_warning(d) -> str:
    """The warnings[] line for one deprecated value."""
    return (f"deprecated: {d['flag'] or d['option']} {d['value']} (since {d['since']}, removed "
            f"in {d['removed_in']}); use {d['replacement_text']}")


def _build():
    S = _spec
    St = _style
    opts = [
        # ---- PlotSpec (per plot) ----
        S("xmin", tier="general", help="x-axis lower limit (data units); None = auto"),
        S("xmax", tier="general", help="x-axis upper limit; None = auto"),
        S("ymin", tier="general", help="y-axis lower limit; None = auto"),
        S("ymax", tier="general", help="y-axis upper limit; None = auto"),
        S("xscale", tier="general", default_note="None = the kind's default scale",
          help="linear or log x axis"),
        S("yscale", tier="general", default_note="None = the kind's default scale",
          help="linear or log y axis"),
        S("curves", tier="general", default_note="None = the kind's default series; [] = none",
          help="exact series keys to draw (`cryosweep plots <file>` lists them per kind)"),
        S("fit_line", cli=("--fit-lines", "--no-fit-lines"), argdest="fit_line", tier="general",
          help="draw the fit curves (--no-fit-lines: none; the fit values stay in the "
               "JSON/CSV and the fit block)"),
        S("fit_lines", kinds=("cp_over_t", "hc_lowt_multifield", "inverse_chi",
                              "resistivity_rho_t", "resistivity_rho_t2"),
          default_note="None = every fit; () = none", help="per-fit toggle by fit id"),
        S("title", cli="--title", tier="general", help="figure title; None = none"),
        S("robust_view", default_note="None = style.robust_view",
          help="per-plot robust axis view (clip outliers from the view only)"),
        S("grid", default_note="None = style.grid", help="per-plot grid"),
        S("connect_lines", default_note="None = the global style's connect_lines",
          help="per-plot: join data points with lines"),
        S("width_mm", default_note="None = style.width_mm (keeps canvas mode when set)",
          help="per-plot export width (mm)"),
        S("height_mm", default_note="None = style.height_mm", help="per-plot export height (mm)"),
        S("legend_on", cli=("--legend", "--no-legend"), tier="general",
          default_note="None = style.legend_on", help="per-plot legend on/off"),
        S("legend_loc", default_note="None = style.legend_loc", help="per-plot legend position"),
        S("reference_lines", help="labelled horizontal/vertical reference lines"),
        S("annotation", cli=("--annotation", "--no-annotation"), kinds=_ANNOTATION,
          tier="general",
          help="the fit/value text block on every kind that draws one (Cp/T gamma/beta/"
               "theta_D, Curie-Weiss, Arrhenius, rho(T) values, entropy), its window-"
               "sensitive spread lines included; the values stay in the JSON/CSV"),
        S("tc_marker", kinds=("acms_chi_dprime_t", "acms_chi_t", "resistivity_rho_t"),
          help="dashed vertical transition markers"),
        S("lowt_inset", kinds=("hc_full_cp_t", "resistivity_rho_t", "tto_kappa_t"),
          help="low-temperature inset (AND-ed with style.insets)"),
        S("fit_inset", kinds=("resistivity_rho_t2",),
          help="opt-in inset: rho vs T^2 near T = 0 with the rho0 + beta T^2 fit and its "
               "extrapolation to the intercept rho0 (AND-ed with style.insets)"),
        S("channel_markers", kinds="probe:resistivity", help="one marker shape per bridge channel"),
        S("direction_arrows", kinds="probe:resistivity",
          help="up/down arrows on sweep-direction legend labels"),
        S("error_band", kinds=_TTO_BAND, layout_only=_LAYOUT_GUI,
          help="+-1 sigma shaded band on thermal-transport kinds"),
        S("fit_window_shade", kinds=("cp_over_t", "hc_c_over_t_linear", "resistivity_rho_t"),
          layout_only=_LAYOUT_GUI, help="grey shade over the fitted window"),
        S("mr_parts", cli="--mr-parts", kinds=_MR_PARTS + ("resistivity_kohler",),
          tier="general", default="even",
          default_note="even where the loop was separated, raw where not",
          deprecated_values=_deprecated_of("mr_parts"),
          help="WHAT: which part of each MR field loop is drawn: even, raw, odd, even+raw "
               "(Kohler: even only; other parts are declined)"),
        S("raw_style", cli="--raw-style", kinds=_MR_PARTS, tier="general",
          default_note="None = auto: the style of the display (measured: hollow markers, "
                       "paired: thin lines)",
          help="how mr_parts even+raw draws the raw loop: lines or markers (MR(T): markers)"),
        S("mr_display", cli="--mr-display", kinds="resistivity_mr_pct", tier="general",
          default_note="None = auto: mirrored where a loop was separated (mr_parts even, "
                       "no curves), else measured; stacked layout: paired",
          deprecated_values=_deprecated_of("mr_display"),
          help="HOW: measured, mirrored, half, both_pairs (diagnostic), paired (genuine pairs "
               "at their own sign); combinations without a figure are declined"),
        S("mr_layout", cli="--mr-layout", kinds="resistivity_mr_pct", tier="general",
          default="single", help="LAYOUT: single, or stacked (even MR over the odd part)"),
        S("mr_fields_T", cli="--mr-fields", kinds="resistivity_mr_pct_t", tier="general",
          default_note="None = MR at the common field",
          help="MR(T) at these fields (T), one series per field, from the even part"),
        S("mr_raw_fallback", cli=("--mr-raw-fallback", "--no-mr-raw-fallback"), kinds=_MR_PARTS,
          help="even MR figure: draw a loop without an even part as its raw loop (hollow, dashed)"),
        S("mr_loops_T", cli="--mr-loops-t", kinds=_MR_FILTER, default_note="None = every loop",
          help="keep only the loops whose held temperature lies in LO:HI (K)"),
        S("loop_lines_only", cli=("--lines-only", "--no-lines-only"), kinds=_MR_LOOPS_KOHLER,
          help="MR field loops and Kohler as lines without markers"),
        S("mr_exclude_loops", cli="--mr-exclude-loops", kinds=_MR_FILTER,
          default_note="None = every loop",
          help="leave out loops by 0-based position in each bridge's rho_h_curves"),
        S("thin", cli="--thin", tier="general", default_note="None = every marker",
          help="draw every Nth marker (N >= 2); lines, fits and exports keep every point"),
        S("axes_from_zero", cli="--axes-from-zero", tier="general", default_note="None = off",
          help="start a one-signed linear axis at 0: y, x or xy"),
        S("field_grid", cli="--field-grid", kinds=_FIELD_LOOPS, tier="general",
          default_note="None = style.field_grid (itself None = every reading)",
          help="symmetric field grid BMAX:STEP,... (T) for loop plots; display only"),
        S("split_t_K", cli="--mr-split-t", kinds=_MR_LOOPS_KOHLER, tier="general",
          default_note="None = one panel",
          help="two side-by-side panels: loops with held T <= T and > T (K)"),
        S("cp_fits", cli="--cp-fits", kinds="cp_over_t", tier="general",
          help="low-T fits drawn on Cp/T: best (the analysis's selection), all, none"),
        # ---- GlobalStyle (global) ----
        St("width_mm", tier="general", layout_only=_STYLE_GUI, help="canvas width (mm), canvas mode"),
        St("height_mm", tier="general", layout_only=_STYLE_GUI, help="canvas height (mm), canvas mode"),
        St("dpi", cli="--dpi", tier="general", help="raster resolution (PNG)"),
        St("font_pt", tier="general", layout_only=_STYLE_GUI, help="base font size (pt)"),
        St("font_family", tier="general", layout_only=_STYLE_GUI,
           default_note="None = matplotlib's default", help="font family"),
        St("marker", help="marker symbol off the style roles"),
        St("marker_size", default_note="None = auto: the role decides; 3.0 pt off-role",
           help="absolute marker size (pt) for every series"),
        St("marker_fill", default_note="None = the role/renderer decides",
           help="open or filled markers for every series"),
        St("line_width", help="line width (pt)"),
        St("palette", tier="general", default_note="None = matplotlib's colour cycle",
           help="colour cycle (list of colours)"),
        St("color", help="colour used when exactly one series is drawn"),
        St("label_size", default_note="None = font_pt", help="axis label size (pt)"),
        St("title_size", default_note="None = font_pt", help="title size (pt)"),
        St("tick_size", default_note="None = font_pt - 1", help="tick label size (pt)"),
        St("legend_size", default_note="None = font_pt - 1", help="legend text size (pt)"),
        St("edge_color", default_note="None = matplotlib's default", help="marker edge colour"),
        St("edge_width", default_note="None = matplotlib's default", help="marker edge width (pt)"),
        St("colormap", default_note="None = palette / color / default",
           help="colormap-based colour cycle"),
        St("colormap_reverse", help="reverse the colormap"),
        St("robust_view", help="robust axis view (clip outliers from the view only)"),
        St("robust_k", help="robust view threshold (MAD multiples)"),
        St("spine_width", default_note="None = matplotlib's default", help="frame line width (pt)"),
        St("tick_direction", help="tick direction: in, out, inout"),
        St("minor_ticks", help="minor ticks"),
        St("ticks_top", help="ticks on the top axis"),
        St("ticks_right", help="ticks on the right axis"),
        St("grid", help="grid lines"),
        St("grid_style", help="grid line style"),
        St("grid_alpha", help="grid opacity"),
        St("connect_lines", default_note="None = auto: the role decides; True off-role",
           help="join data points with lines"),
        St("legend_on", help="legends on/off"),
        St("legend_loc", help="legend position: best, inside, outside or a matplotlib position"),
        St("legend_frame", help="frame around legends"),
        St("fit_color", cli="--fit-color", tier="general",
           default_note="None = auto: a fit keeps its series colour, red where its markers hide it",
           help="one colour for every fit line"),
        St("fit_linestyle", help="fit line style"),
        St("thousands_sep", help="thousands separator in tick labels"),
        St("field_unit", layout_only="style file and GUI toolbar; no CLI flag",
           help="display unit of field axes and values: Oe or T"),
        St("style_roles", help="style roles on (tdep / loop / sparse); False = the global look"),
        St("sparse_max_points", help="a field sweep with fewer points is the sparse role"),
        St("inset_font_pt", default_note="None = max(font_pt - 2, 7)", help="inset text size (pt)"),
        St("size_preset", cli="--figure-preset", tier="general",
           help="figure size preset; any but custom sizes every data panel equally"),
        St("size_mode", help="canvas: fixed canvas; panel: fixed panels, derived canvas"),
        St("panel_w_mm", default_note="None = the preset's (66 mm)", help="panel width (mm), panel mode"),
        St("panel_h_mm", default_note="None = the preset's (50 mm)", help="panel height (mm), panel mode"),
        St("max_width_mm", default_note="None = the preset's column width",
           help="canvas width cap (mm), panel mode"),
        St("multi_panel", kinds="vsm_mh", help="multi-panel arrangement: auto, row, stack"),
        St("insets", kinds=("hc_full_cp_t", "resistivity_rho_t", "resistivity_rho_t2"),
           help="insets on (AND-ed with spec.lowt_inset and spec.fit_inset)"),
        St("channel_labels", cli="--channel-label", kinds=("probe:hall", "probe:resistivity"),
           tier="general", type="dict[int,str]",
           help="display name per bridge channel (N=TEXT); never in exports or JSON"),
        St("field_grid", kinds=_FIELD_LOOPS, default_note="None = every reading",
           help="symmetric field grid for every loop plot; spec.field_grid wins"),
        St("style_preset", cli="--style-preset", tier="general",
           help="named style preset: default or project (a value set elsewhere wins)"),
        # ---- RunConfig (analysis options that change figures) ----
        _cfg("unit_system", cli="--unit-system", tier="general", help="CGS or SI"),
        _cfg("stability.max_gap_s", cli="--max-gap-s",
             default_note="0 on the CLI = None = the guard off",
             help="never join sweeps, blocks or loops across a pause this long (s)"),
        _cfg("resistivity.power_law_fit_min_k", cli="--rho-fit-tmin", kinds="probe:resistivity",
             tier="general", default_note="None = automatic window",
             help="lowest temperature of the rho(T) power-law fit (K)"),
        _cfg("resistivity.power_law_fit_max_k", cli="--rho-fit-tmax", kinds="probe:resistivity",
             tier="general", default_note="None = 30 K",
             help="highest temperature of the rho(T) power-law fit (K)"),
        _cfg("resistivity.mr_field_T", cli="--mr-field", kinds="probe:resistivity", tier="general",
             default_note="None = the smallest |B|max among the loops",
             help="evaluate every loop's MR at this |B| (T)"),
        _cfg("resistivity.mr_symmetrization", cli="--no-mr-symmetrization",
             kinds="probe:resistivity", help="branch-paired odd/even separation of field loops "
             "(the flag turns it off)"),
        _cfg("resistivity.mr_rho0_baseline", cli="--mr-rho0", kinds="probe:resistivity",
             tier="general", help="zero-field baseline rho(0) of the even MR"),
        _cfg("resistivity.mr_rho0_down", cli="--mr-rho0-down", kinds="probe:resistivity",
             help="down(0) of the remanent-pair rho(0): interpolate or nearest"),
        _cfg("vsm.cw_fit_min_k", cli="--cw-tmin", kinds="probe:vsm", tier="general",
             default_note="None = automatic", help="Curie-Weiss fit: lowest temperature (K)"),
        _cfg("vsm.cw_fit_max_k", cli="--cw-tmax", kinds="probe:vsm", tier="general",
             default_note="None = automatic", help="Curie-Weiss fit: highest temperature (K)"),
        _cfg("vsm.cw_mod_fit_min_k", cli="--cw-mod-tmin", kinds="probe:vsm",
             default_note="None = automatic", help="modified Curie-Weiss fit: lowest temperature (K)"),
        _cfg("vsm.cw_mod_fit_max_k", cli="--cw-mod-tmax", kinds="probe:vsm",
             default_note="None = automatic", help="modified Curie-Weiss fit: highest temperature (K)"),
        _cfg("vsm.cw_ladder_tmax_k", cli="--cw-ladder-tmax", kinds="probe:vsm",
             default_note="None = the T >= 25..200 K ladder",
             help="Curie-Weiss window ladder on the upper edge (K,K,...)"),
        _cfg("vsm.cw_curve_max_k", cli="--cw-curve-max", kinds="probe:vsm",
             default_note="None = highest data temperature",
             help="upper end of the drawn Curie-Weiss curves (K)"),
        _cfg("hall.combine_repeat_loops", cli=("--combine-repeat-loops", "--no-combine-repeat-loops"),
             kinds="probe:hall",
             help="combine loops repeated at one temperature into one point (flagged)"),
        _cfg("hall.tdep_allow_mixed_pairs", cli="--allow-mixed-pairs", kinds="probe:hall_tdep",
             help="publish carrier densities from +/-B pairs that mix runs (pair flags kept)"),
        _cfg("hall.temp_interval", cli="--temp-interval", kinds="probe:hall_tdep",
             help="temperature match interval (K)"),
        _cfg("hall.skip_rows", cli="--skip-rows", kinds=("probe:hall", "probe:hall_tdep"),
             type="auto|int", help="leading data rows dropped before Hall analysis"),
        _cfg("hall.ahe_branch", cli=("--ahe-branch", "--no-ahe-branch"), kinds="probe:hall",
             help="branch-resolved anomalous-Hall antisymmetrisation"),
        _cfg("hall.ahe_b_min_T", cli="--ahe-bmin", kinds="probe:hall",
             help="--ahe-branch: |B| above which M is saturated (T)"),
        _cfg("hall.ahe_drift", cli="--no-ahe-drift", kinds="probe:hall",
             help="--ahe-branch: linear time-drift removal (the flag turns it off)"),
        _cfg("hall.ahe_coercive_field_T", cli="--ahe-hc", kinds="probe:hall", type="dict[float,float]",
             help="--ahe-branch: |H_c| (T) per temperature, T:HC,..."),
        _cfg("hall.ahe_hc_margin_T", cli="--ahe-hc-margin", kinds="probe:hall",
             help="--ahe-branch: fit/drift window starts at H_c + this (T)"),
        _cfg("hall.ahe_drop_first", cli="--ahe-keep-first", kinds="probe:hall",
             help="--ahe-branch: drop the first reading after a temperature change "
                  "(the flag keeps it)"),
        _cfg("hall.fit_bmax_T", cli="--hall-fit-bmax", kinds="probe:hall",
             default_note="None = each loop's own B_max", help="fit R_H over |B| <= this (T)"),
        _cfg("hall.fit_through_origin",
             cli=("--hall-fit-through-origin", "--no-hall-fit-through-origin"), kinds="probe:hall",
             help="fit the antisymmetrised R_xy through the origin"),
        # ---- save time (the plot command; no model field) ----
        _o("save.tight", "save", fields=(), cli=("--tight", "--no-tight"), type="bool",
           default=False, tier="advanced",
           help="tight-crop the written file's bounding box (overrides the exact mm size)"),
    ]
    return opts + _role_entries()


#: Parser options that are deliberately NOT figure options (G1: OPTIONS cli flags and these keys
#: together are exactly the parser's option strings).
CLI_NOT_OPTIONS = {
    "-h": "help", "--help": "help", "--version": "version",
    "--out": "output path", "--format": "output file format", "--legacy-names": "export column names",
    "--config": "input file (its keys are the config.* entries)",
    "--style-file": "input file (its keys are the style.* entries)",
    "--layout-file": "input file (its keys are the spec.* entries)",
    "--plot-kind": "selects the kind drawn", "--all": "selects every kind",
    "--probe": "selects the analyzer",
    "--molar-mass": "sample input", "--mass-mg": "sample input", "--width-mm": "sample input",
    "--thickness-mm": "sample input", "--length-mm": "sample input", "--area-mm2": "sample input",
    "--hall-channel": "sample input (wiring)", "--long-channel": "sample input (wiring)",
    "--long-file": "sample input (file)", "--thickness": "sample input",
    "--thickness-unit": "sample input unit", "--geometry-sign": "sample input (wiring)",
}

#: Model fields that are not OPTIONS entries, with the reason (G1).
MODEL_WAIVERS = {
    "GlobalStyle.tdep": "container: its fields are the style.tdep.* entries",
    "GlobalStyle.loop": "container: its fields are the style.loop.* entries",
    "GlobalStyle.sparse": "container: its fields are the style.sparse.* entries",
}

OPTIONS: tuple = tuple(sorted(_build(), key=lambda o: o.name))
BY_NAME = {o.name: o for o in OPTIONS}


# ---------------------------------------------------------------- model introspection
def _model_for(o):
    from cryosweep_core.plotting.spec import PlotSpec, GlobalStyle, RoleStyle
    if o.target == "save":
        return None, None
    if o.target == "spec":
        return PlotSpec, o.fields[0]
    if o.target == "style":
        return GlobalStyle, o.fields[0]
    if o.target in ("style.tdep", "role"):
        return RoleStyle, o.fields[0]
    from cryosweep_core.config import RunConfig
    parts = o.name.split(".")[1:]
    m = RunConfig
    for p in parts[:-1]:
        m = m.model_fields[p].annotation
    return m, parts[-1]


def model_field(o):
    m, f = _model_for(o)
    return m.model_fields[f]


def _strip_none(ann):
    if typing.get_origin(ann) in (typing.Union, getattr(__import__("types"), "UnionType", None)):
        args = [a for a in typing.get_args(ann) if a is not type(None)]
        if len(args) == 1:
            return args[0]
        return typing.Union[tuple(args)]
    return ann


def literal_values(o):
    """The Literal values of the option's (first) model field, or None."""
    if o.target == "save":
        return None
    ann = _strip_none(model_field(o).annotation)
    if typing.get_origin(ann) is typing.Literal:
        return list(typing.get_args(ann))
    return None


def _type_name(ann) -> str:
    ann = _strip_none(ann)
    origin = typing.get_origin(ann)
    if origin is typing.Literal:
        return "enum"
    if origin in (list, tuple, dict):
        args = [a for a in typing.get_args(ann) if a is not Ellipsis]
        inner = ",".join(_type_name(a) for a in args)
        return f"{origin.__name__}[{inner}]" if inner else origin.__name__
    if origin is not None:          # a remaining Union
        return "|".join(_type_name(a) for a in typing.get_args(ann))
    return getattr(ann, "__name__", str(ann))


def _jsonable(v):
    if hasattr(v, "model_dump"):
        return v.model_dump(mode="json")
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    return v


def effective_default(o):
    if o.default is not _DERIVE:
        return _jsonable(o.default)
    f = model_field(o)
    v = f.default_factory() if f.default_factory is not None else f.default
    if o.target == "style.tdep":                       # the tdep role's own defaults
        from cryosweep_core.plotting.spec import GlobalStyle
        v = getattr(GlobalStyle().tdep, o.fields[0])
    elif o.target == "role":
        from cryosweep_core.plotting.spec import GlobalStyle
        role = o.name.split(".")[1]
        v = getattr(getattr(GlobalStyle(), role), o.fields[0])
    return _jsonable(v)


def as_dict(o) -> dict:
    lv = literal_values(o)
    return {
        "name": o.name, "target": o.target, "fields": list(o.fields), "cli": list(o.cli),
        "dest": o.dest,
        "type": o.type or _type_name(model_field(o).annotation),
        "choices": lv, "default": effective_default(o), "default_note": o.default_note,
        "kinds": list(o.kinds), "tier": o.tier, "since": o.since, "removed_in": o.removed_in,
        "help": o.help, "layout_only": o.layout_only,
        "deprecated_values": list(o.deprecated_values),
    }


# ---------------------------------------------------------------- kinds
def _kind_probes() -> dict:
    from cryosweep_core.registry import build_default_registry
    return {k.key: k.probe for k in build_default_registry()._plotkinds.values()}


def applies(o, kind_key: str, probe: str | None) -> bool:
    return ALL in o.kinds or kind_key in o.kinds or (probe is not None and f"probe:{probe}" in o.kinds)


def names_for_kind(kind_key: str, probe: str | None = None) -> list:
    """The OPTIONS names that apply to one plot kind (sorted)."""
    if probe is None:
        probe = _kind_probes().get(kind_key)
    return [o.name for o in OPTIONS if applies(o, kind_key, probe)]


# ---------------------------------------------------------------- no silent no-ops (D4)
NO_EFFECT_PREFIX = "no effect: "
#: render-time warnings about what a figure option did (S1/S4, verify round 1): the CLI
#: lists them in warnings[], the GUI card shows them under the title
OPTION_WARNING_PREFIXES = ("split at ", "--bin-segments ", "--bin-fine ", "fit_inset: ")


def acted_on(name: str, kind_key: str, probe: str | None, seen) -> bool:
    """Did option `name` act on one drawn kind? A TRACKED option (plotting/acted.py) acted
    when the render marked it; any other when the kind is in its static kinds list."""
    from cryosweep_core.plotting.acted import TRACKED
    if name in TRACKED:
        return name in (seen or ())
    o = BY_NAME[name]
    return applies(o, kind_key, probe) or name in (seen or ())


def no_effect_warnings(used, drawn) -> list:
    """D4: one warning per option the user set that acted on NONE of the drawn kinds, naming
    each kind and why (not applicable to it / nothing to act on in it); none when it acted on
    at least one. `used` = [(OPTIONS name, the flag as typed)], `drawn` = [(kind, probe, the
    set plotting.acted.track() collected for that kind)]. Nothing drawn: no warning (the
    failure to draw is reported on its own)."""
    if not drawn:
        return []
    out = []
    for name, label in used:
        if name not in BY_NAME:
            continue
        o = BY_NAME[name]
        na, nothing = [], []
        for kind, probe, seen in drawn:
            if acted_on(name, kind, probe, seen):
                break
            (nothing if applies(o, kind, probe) else na).append(kind)
        else:
            why = []
            if na:
                why.append("not applicable to " + ", ".join(dict.fromkeys(na)))
            if nothing:
                why.append("nothing to act on in " + ", ".join(dict.fromkeys(nothing)))
            out.append(f"{NO_EFFECT_PREFIX}{label} changed no figure ({'; '.join(why)})")
    return out


def typed_options(args, parser) -> list:
    """The OPTIONS a parsed command line set: [(name, the flag as typed)] for every option
    whose value differs from the parser default (twins: --no-x for False)."""
    out = []
    for o in OPTIONS:
        if not o.cli or o.dest is None or not hasattr(args, o.dest):
            continue
        v = getattr(args, o.dest)
        if v == parser.get_default(o.dest) or v is None:
            continue
        if v is True or v is False:
            neg = next((f for f in o.cli if f.startswith("--no-")), None)
            label = neg if (v is False and neg) else next(
                (f for f in o.cli if not f.startswith("--no-")), o.cli[0])
        elif isinstance(v, list):
            label = f"{o.cli[0]} " + " ".join(map(str, v))
        else:
            label = f"{o.cli[0]} {v}"
        out.append((o.name, label))
    return out


def spec_options_set(spec) -> list:
    """The PlotSpec OPTIONS a spec sets away from the model default (the GUI's "flags"):
    [(name, "field = value")]."""
    if spec is None:
        return []
    from cryosweep_core.plotting.spec import PlotSpec
    d0 = PlotSpec()
    out = []
    for o in OPTIONS:
        if o.target != "spec":
            continue
        f = o.fields[0]
        v = getattr(spec, f, None)
        if v != getattr(d0, f, None):
            out.append((o.name, f"{f} = {v}"))
    return out


def style_options_set(style) -> list:
    """The GlobalStyle OPTIONS (style.* and style.tdep.*) a style sets away from the model
    default: [(name, "field = value")] (verify round 1, N3: the GUI card names them too)."""
    if style is None:
        return []
    from cryosweep_core.plotting.spec import GlobalStyle
    d0 = GlobalStyle()
    out = []
    for o in OPTIONS:
        if o.target == "style":
            cur, ref = style, d0
        elif o.target == "style.tdep":
            cur, ref = style.tdep, d0.tdep
        else:
            continue
        f = o.fields[0]
        v = getattr(cur, f, None)
        if v != getattr(ref, f, None):
            out.append((o.name, f"{f} = {v}"))
    return out


# ---------------------------------------------------------------- presets (D8)
def preset_table() -> dict:
    """Every named preset with the OPTIONS keys it sets and their values."""
    from cryosweep_core.plotting import sizing, stylepreset
    size = {}
    for name, p in sizing.PRESETS.items():
        if p is None:
            size[name] = {"keys": [], "values": {}, "note": "width_mm x height_mm as set"}
            continue
        vals = {f"style.{f.name}": getattr(p, f.name) for f in dataclasses.fields(p)
                if f.name != "note"}
        vals["style.size_mode"] = "panel"
        size[name] = {"keys": sorted(vals), "values": vals, "note": p.note}
    style = {"default": {"keys": [], "values": {}, "note": "today's look"}}
    vals = {}
    for k, v in stylepreset._project_values().items():
        if hasattr(v, "model_fields_set"):          # a RoleStyle: the fields it sets
            for f in sorted(v.model_fields_set):
                vals[f"style.{k}.{f}"] = _jsonable(getattr(v, f))
        else:
            vals[f"style.{k}"] = _jsonable(v)
    vals["spec.field_grid"] = _jsonable(stylepreset.PROJECT_FIELD_GRID)
    style["project"] = {"keys": sorted(vals), "values": vals,
                        "kinds": {"spec.field_grid": sorted(stylepreset.PROJECT_GRID_KINDS)},
                        "note": "a field still at its default takes the preset's value"}
    return {"size": size, "style": style}


# ---------------------------------------------------------------- outputs
def options_payload(kind: str | None = None) -> dict:
    """The `cryosweep options --json` body (sorted keys are applied by the emitter)."""
    opts = OPTIONS
    probe = None
    if kind is not None:
        probe = _kind_probes()[kind]
        opts = [o for o in OPTIONS if applies(o, kind, probe)]
    return {"status": "ok", "errors": [], "kind": kind, "probe": probe,
            "count": len(opts), "options": [as_dict(o) for o in opts],
            "presets": preset_table(), "targets": dict(TARGETS),
            "deprecated_values": deprecated_values(),
            "cli_not_options": dict(CLI_NOT_OPTIONS)}


def _fmt_default(o) -> str:
    import json
    d = effective_default(o)
    if d is None and o.default_note:
        return o.default_note
    return json.dumps(d, separators=(",", ":"))


def _fmt_kinds(o) -> str:
    if ALL in o.kinds:
        return "all"
    return ", ".join(k.replace("probe:", "") + " kinds" if k.startswith("probe:") else k
                     for k in o.kinds)


def human_table(kind: str | None = None) -> str:
    opts = OPTIONS if kind is None else [o for o in OPTIONS
                                         if applies(o, kind, _kind_probes()[kind])]
    rows = [(o.name, ", ".join(o.cli) or "-", o.tier, _fmt_default(o)[:60]) for o in opts]
    w = [max(len(r[i]) for r in rows + [("name", "flag", "tier", "default")]) for i in range(3)]
    head = ("name".ljust(w[0]), "flag".ljust(w[1]), "tier".ljust(w[2]), "default")
    lines = ["  ".join(head)] + ["  ".join((r[0].ljust(w[0]), r[1].ljust(w[1]), r[2].ljust(w[2]),
                                            r[3])) for r in rows]
    tail = (f"{len(rows)} options" + (f" for {kind}" if kind else "")
            + ". `cryosweep options --json` adds type, choices, kinds, help and the presets.")
    return "\n".join(lines + ["", tail])


SKILL_BEGIN = "<!-- BEGIN options -->"
SKILL_END = "<!-- END options -->"


def _fmt_values(o, syntax) -> str:
    """The value column: the CLI syntax (choices, metavar or `switch`), else the type."""
    deprecated = set(o.deprecated_values)
    v = (syntax or {}).get(o.cli[0])
    if isinstance(v, (list, tuple)):
        return " ".join(f"`{c}`" for c in v if c not in deprecated)
    if v:
        return f"`{v}`"
    lv = literal_values(o)
    if lv:
        return " ".join(f"`{c}`" for c in lv if c not in deprecated)
    return o.type or _type_name(model_field(o).annotation)


def skill_block(syntax: dict | None = None) -> str:
    """The generated options block for skill/cryosweep/SKILL.md, markers included.

    `syntax` maps a flag to its CLI value syntax (a choices list, a metavar string or
    "switch"); cryosweep_cli.__main__.option_syntax() builds it from the parser, so the
    core never imports the CLI."""
    cli = [o for o in OPTIONS if o.cli and o.tier != "deprecated"]
    out = [SKILL_BEGIN,
           "<!-- generated from cryosweep_core/plotting/options.py by "
           "`python tools/gen_skill_options.py`; do not edit (gate G2) -->",
           "",
           "Figure and analysis flags (`cryosweep options --json` is the full list, with "
           "choices, help and the layout/style-file-only keys):",
           "",
           "| flag | values | key | default | kinds | tier |",
           "|---|---|---|---|---|---|"]
    for o in sorted(cli, key=lambda o: (o.target != "spec", o.target, o.cli[0])):
        flags = " / ".join(f"`{f}`" for f in o.cli)
        cells = (_fmt_values(o, syntax), f"`{_fmt_default(o)}`")
        vals, dflt = (c.replace("|", r"\|") for c in cells)   # a bare | splits a table cell
        out.append(f"| {flags} | {vals} | `{o.name}` | {dflt} | {_fmt_kinds(o)} | {o.tier} |")
    nfile = sum(1 for o in OPTIONS if not o.cli)
    out += ["", f"{nfile} more keys are layout-file (`spec.*`) or style-file (`style.*`) only.",
            "Presets set these keys: "
            + "; ".join(f"`{n}` {len(v['keys'])}" for grp in ("size", "style")
                        for n, v in preset_table()[grp].items() if v["keys"])
            + " (`cryosweep options --json` -> presets).",
            "",
            "Deprecated spellings (still accepted, with a `deprecated: ...` warning and a "
            "`data.deprecations` entry):",
            "",
            "| deprecated | use instead | since | removed in |",
            "|---|---|---|---|"]
    for d in deprecated_values():
        out.append(f"| `{d['flag']} {d['value']}` | {d['replacement_text']} | {d['since']} "
                   f"| {d['removed_in'] or '-'} |")
    out += [SKILL_END]
    return "\n".join(out)
