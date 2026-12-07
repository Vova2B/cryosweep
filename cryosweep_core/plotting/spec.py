from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, Field, field_validator, model_validator

#: Legend placement vocabulary. Three modes plus the nine explicit matplotlib positions:
#:  - "best":    occupancy auto — clearest inside position, relocated outside when none is clear
#:  - "inside":  clearest inside position, never relocated
#:  - "outside": forced outside-right (canvas grows so the axes keep their size)
#:  - explicit positions pass to matplotlib verbatim — the user who can see the right spot wins
LegendLoc = Literal["best", "inside", "outside",
                    "upper right", "upper left", "lower right", "lower left",
                    "upper center", "lower center", "center left", "center right", "center"]

#: Figure size presets (plotting/sizing.PRESETS holds the numbers).
SizePresetName = Literal["paper-1col", "paper-2col", "report", "slide", "custom"]

#: Style presets (plotting/stylepreset.py holds the values). "default" = today's look.
StylePresetName = Literal["default", "project"]


class RoleStyle(BaseModel):
    """How the data series of one plot ROLE are drawn (2026-11-14, owner decision: the
    owner's style is the shipped default). Applied after rendering to marker-bearing data
    lines only -- fit curves, reference lines and insets are untouched. Display only: the
    binning averages what is DRAWN; fits, exports and the JSON keep every row."""
    marker_fill: Literal["open", "filled"] = "open"
    markers: bool = True
    marker_size: float = Field(5.0, gt=0)
    line: bool = False                     # join the points with a line
    line_width: float = Field(1.0, gt=0)
    bin_k: float | None = Field(None, gt=0)    # average the drawn points in bins this wide
                                              # (x units, temperature axes only); None = off
    # R12 adaptive bins (tdep role; append-only). bin_segments = [[t_lo, t_hi, width_K], ...]
    # replaces bin_k with piecewise widths (readings outside every segment are drawn as
    # measured); bin_fine_center_K + bin_fine_halfwidth_K + bin_fine_width_K add a fine
    # segment centred on one temperature (one bin centred on it), over bin_segments or bin_k.
    # None = today's bin_k. roles._bin_edges
    bin_segments: list[tuple[float, float, float]] | None = None
    bin_fine_center_K: float | None = None
    bin_fine_halfwidth_K: float | None = Field(None, gt=0)
    bin_fine_width_K: float | None = Field(None, gt=0)
    # D1 (append-only): marker edge width of this role's markers; None = as drawn (today)
    edge_width: float | None = Field(None, gt=0)

    @field_validator("bin_segments")
    @classmethod
    def _check_bin_segments(cls, v):
        if v is not None:
            from cryosweep_core.plotting.roles import validate_bin_segments
            validate_bin_segments(v)
        return v

    @model_validator(mode="after")
    def _check_fine(self):
        if self.bin_fine_center_K is not None and (self.bin_fine_halfwidth_K is None
                                                   or self.bin_fine_width_K is None):
            raise ValueError("bin_fine_center_K needs bin_fine_halfwidth_K and "
                             "bin_fine_width_K")
        return self


def _tdep_role():
    return RoleStyle(marker_fill="open", marker_size=5.0, line=False, bin_k=2.0)


def _loop_role():
    return RoleStyle(markers=False, line=True, line_width=1.0)


def _sparse_role():
    return RoleStyle(marker_fill="open", marker_size=4.0, line=True, line_width=0.5)


class GlobalStyle(BaseModel):
    """Global plot styling applied to all cards in a layout."""
    width_mm: float = Field(90.0, gt=0)
    height_mm: float = Field(70.0, gt=0)
    dpi: int = Field(300, gt=0)
    font_pt: float = Field(9.0, gt=0)
    font_family: str | None = None
    marker: str = "o"
    # None = auto (2026-11-15, O6i G1): the style role decides, and the non-role path draws
    # 3.0 pt. A number is an absolute size for every series. Read it via eff_marker_size().
    marker_size: float | None = Field(None, gt=0)
    # Global marker fill (O6i G3). None = the role/renderer decides; "open"/"filled" applies
    # to role-styled and non-role series alike, but never to an axes whose fill carries
    # meaning (hollow = not identifiable / fallback estimator). roles.apply_marker_fill.
    marker_fill: Literal["open", "filled"] | None = None
    line_width: float = Field(1.0, gt=0)
    palette: list[str] | None = None      # None -> matplotlib default colour cycle
    color: str | None = None              # applied iff exactly 1 series rendered
    # per-element font sizes; None -> fall back to font_pt / font_pt-1 (render.py)
    label_size: float | None = Field(None, gt=0)
    title_size: float | None = Field(None, gt=0)
    tick_size: float | None = Field(None, gt=0)
    legend_size: float | None = Field(None, gt=0)
    # marker edge; None -> matplotlib default
    edge_color: str | None = None
    edge_width: float | None = Field(None, gt=0)
    # colormap-based colour cycle; None -> palette/color/default
    colormap: str | None = None
    colormap_reverse: bool = False
    # Off by default since 2026-11-14 (review F1, owner): on the flagship examples it
    # clipped measured physics -- chi at 2 K, the zero-resistance state, the semiconductor
    # below 118 K -- off the axis. Opt in per style file or per plot (PlotSpec.robust_view).
    robust_view: bool = False
    robust_k: float = Field(8.0, gt=0)     # global only (no per-plot k)
    # --- PQ-1 journal frame (defaults = journal look; all overridable) ---
    spine_width: float | None = Field(None, gt=0)
    tick_direction: Literal["in", "out", "inout"] = "in"
    minor_ticks: bool = True
    ticks_top: bool = True
    ticks_right: bool = True
    grid: bool = False
    grid_style: str = "--"
    grid_alpha: float = Field(0.4, ge=0, le=1)
    connect_lines: bool | None = None     # None = auto (role decides; True off-role). eff_connect()
    legend_on: bool = True
    legend_loc: LegendLoc = "best"
    legend_frame: bool = False
    # None = auto (figure request 1a): a fit keeps its series colour, and turns red where that series'
    # own markers hide it. A colour = every fit line, its extrapolation and legend entry.
    fit_color: str | None = None
    fit_linestyle: str = "-"
    thousands_sep: bool = False
    # display unit for TOGGLE-GOVERNED field values/axes; storage stays Oe (append-only)
    field_unit: Literal["Oe", "T"] = "Oe"
    # --- 2026-11-14 style roles (review F2; append-only). A data series on a temperature
    # axis is `tdep`; on a field axis it is a `loop` when dense (>= sparse_max_points) and
    # `sparse` otherwise. Defaults are the owner's style. style_roles=False restores the
    # global marker/marker_size/connect_lines look for every series.
    style_roles: bool = True
    tdep: RoleStyle = Field(default_factory=_tdep_role)
    loop: RoleStyle = Field(default_factory=_loop_role)
    sparse: RoleStyle = Field(default_factory=_sparse_role)
    # 120 since 2026-11-15 (O6i step 6, owner pick from the preview): a 61-120 point field
    # sweep reads as points + thin line, not as a bare curve
    sparse_max_points: int = Field(120, gt=0)
    # --- figure request 5 (figure sizes; append-only) ---
    # inset text (ticks + labels); None = max(font_pt - 2, 7) pt (render.inset_font_pt)
    inset_font_pt: float | None = Field(None, gt=0)
    # Size preset (plotting/sizing.PRESETS). "custom" = width_mm x height_mm as set (today);
    # any other preset implies size_mode="panel" and fixes font_pt and the panel box P.
    size_preset: SizePresetName = "custom"
    # "canvas": the canvas is width_mm x height_mm (default; never grows). "panel": every main
    # panel is panel_w_mm x panel_h_mm and the canvas is derived (it may grow for legends and
    # twin axes, within max_width_mm). docs/export-contract.md
    size_mode: Literal["canvas", "panel"] = "canvas"
    panel_w_mm: float | None = Field(None, gt=0)     # None = the preset's (66 mm)
    panel_h_mm: float | None = Field(None, gt=0)     # None = the preset's (50 mm)
    max_width_mm: float | None = Field(None, gt=0)   # None = the preset's column width
    multi_panel: Literal["auto", "row", "stack"] = "auto"   # multi-panel kinds (vsm_mh)
    insets: bool = True              # AND-ed with PlotSpec.lowt_inset
    # figure request 2a: display names for bridge channels, e.g. {2: "sample B"}. Display only: the
    # resistivity and Hall legends and the rho(T) inset use them; exports and the JSON never.
    channel_labels: dict[int, str] = Field(default_factory=dict)
    # R11 (display only): symmetric field grid for loop plots, [[bmax_T, step_T], ...];
    # PlotSpec.field_grid wins. None = off (every reading drawn). plotting/fieldgrid.py
    field_grid: list[tuple[float, float]] | None = None
    # D1 named style preset (plotting/stylepreset.py; append-only). "default" = today's look.
    # "project": Okabe-Ito + legend for <= 7 curves (viridis + colour bar above), no minor
    # ticks, open markers, 0.8 lines, field in T, the symmetric field grid, whole-kelvin legend
    # labels sorted by T. A field still at its GlobalStyle default takes the preset's value;
    # a field the user changed keeps the user's value. Resolved at render time.
    style_preset: StylePresetName = "default"

    @field_validator("field_grid")
    @classmethod
    def _check_field_grid(cls, v):
        if v is not None:
            from cryosweep_core.plotting.fieldgrid import validate_field_grid
            validate_field_grid(v)
        return v

#: GlobalStyle values that meant "nothing chosen" before style schema 2 (O6i G1). A store or
#: style file older than schema 2 always carried them, so they migrate to None (auto) once.
#: Schema 3 (figure request 5) only appended the sizing fields; their defaults reproduce schema 2.
#: Schema 4 (consolidation S1, 0.8.0): GlobalStyle.style_preset (D1, appended earlier without a
#: bump) and the PlotSpec MR knobs (mr_parts even+raw, raw_style, mr_display auto/paired,
#: mr_layout). The store moved to a new file for it (cryosweep_gui/presets_io.py). Every
#: GlobalStyle field added since schema 3 defaults to the schema-3 look, so nothing migrates;
#: the PlotSpec aliases are value-based and run on EVERY load (migrate_spec_dict), never gated
#: on a version (an older build re-saving a store can carry old spellings under any number).
STYLE_SCHEMA = 4
_PRE_V2_DEFAULTS = {"marker_size": 3.0, "connect_lines": True}
_OFF_ROLE_MARKER_SIZE = 3.0


def migrate_style_dict(raw: dict, schema: int | None = None) -> dict:
    """Return a GlobalStyle dict migrated to STYLE_SCHEMA. `schema` is the version the
    container declares (PresetStore.version); else the dict's own `style_schema` key; else 1.
    A deliberately chosen 3.0 pt / connect=True in an old file is lost once (owner, B2a)."""
    out = dict(raw or {})
    declared = out.pop("style_schema", None)
    v = schema if schema is not None else declared
    if not isinstance(v, int) or v < 2:
        for k, old in _PRE_V2_DEFAULTS.items():
            if k in out and out[k] == old and type(out[k]) is type(old):
                del out[k]
    return out


def migrate_spec_dict(raw: dict, kind: str | None = None) -> dict:
    """The value-based alias hook for a PlotSpec dict (consolidation S1/D1): old spellings ->
    the new knobs. Runs on every load (store, layout file, GUI import) whatever the declared
    version; idempotent. Returns a new dict; non-dicts are returned unchanged."""
    if not isinstance(raw, dict):
        return raw
    from cryosweep_core.plotting.mrmodel import expand_aliases
    keys = ("mr_parts", "raw_style", "mr_display", "mr_layout")
    if not any(k in raw for k in keys):
        return dict(raw)
    # with the entry's kind: on MR(T) / Kohler an mr_display alias is dropped, not expanded
    new, _used = expand_aliases({k: raw.get(k) for k in keys}, kind)
    out = dict(raw)
    out.update({k: v for k, v in new.items() if v is not None or k in raw})
    return out


def migrate_layout_dict(raw: dict) -> dict:
    """migrate_spec_dict over every plots[].spec of a PlotLayout dict."""
    if not isinstance(raw, dict) or not isinstance(raw.get("plots"), list):
        return raw
    out = dict(raw)
    out["plots"] = [({**e, "spec": migrate_spec_dict(e["spec"], e.get("kind"))}
                     if isinstance(e, dict) and isinstance(e.get("spec"), dict) else e)
                    for e in raw["plots"]]
    return out


def eff_marker_size(style) -> float:
    """The marker size the renderer draws with: the set size, or 3.0 when auto."""
    v = getattr(style, "marker_size", None)
    return float(v) if v is not None else _OFF_ROLE_MARKER_SIZE


def connect_is_auto(style, spec=None) -> bool:
    """True when neither the plot nor the global style chose connect_lines (None = auto)."""
    return ((spec is None or getattr(spec, "connect_lines", None) is None)
            and getattr(style, "connect_lines", None) is None)


def eff_connect(style, spec=None) -> bool:
    """Per-plot override, else the global choice, else True (auto: roles restyle later)."""
    if spec is not None and getattr(spec, "connect_lines", None) is not None:
        return bool(spec.connect_lines)
    v = getattr(style, "connect_lines", None)
    return True if v is None else bool(v)


class ReferenceLine(BaseModel):
    """A labeled reference line (axhline/axvline)."""
    axis: Literal["h", "v"]
    value: float
    label: str | None = None
    color: str = "black"
    linestyle: str = "-"
    linewidth: float = Field(0.8, gt=0)

class PlotSpec(BaseModel):
    """Per-plot settings: axis + curve selection + title."""
    xmin: float | None = None
    xmax: float | None = None
    ymin: float | None = None
    ymax: float | None = None
    xscale: Literal["linear", "log"] | None = None   # None -> PlotKind default
    yscale: Literal["linear", "log"] | None = None
    curves: list[str] | None = None       # None -> kind's default_on set; [] -> none; else exact keys
    fit_line: bool = True
    fit_lines: tuple[str, ...] | None = None   # per-fit toggle (ρ-T² only): None=all, ()=none, subset=those
    title: str | None = None
    robust_view: bool | None = None        # None -> use GlobalStyle.robust_view
    # --- PQ-1 per-plot overrides (None -> use GlobalStyle) ---
    grid: bool | None = None
    connect_lines: bool | None = None
    # --- PQ-1 2b per-plot export size (None -> GlobalStyle.width_mm/height_mm) ---
    width_mm: float | None = Field(None, gt=0)
    height_mm: float | None = Field(None, gt=0)
    legend_on: bool | None = None
    legend_loc: LegendLoc | None = None
    reference_lines: list[ReferenceLine] | None = None
    annotation: bool = True      # rho0/n/RRR/Tc text box on resistivity_rho_t (PQ-4)
    tc_marker: bool = True       # vertical dashed Tc line on resistivity_rho_t (PQ-4)
    lowt_inset: bool = True      # low-T inset on resistivity_rho_t (PQ-4)
    fit_inset: bool = False      # opt-in rho vs T^2 fit inset on resistivity_rho_t2 (P4);
                                 # default OFF keeps every existing render as it was
    channel_markers: bool = True   # channel->marker shape on MR kinds (PQ-4)
    direction_arrows: bool = True  # legend up/down arrows on MR kinds (PQ-4)
    error_band: bool = False       # opt-in ±1σ shaded band on TTO kinds (default OFF keeps
                                   # every existing render byte-identical; E2)
    # MR figures (resistivity_mr_pct, resistivity_mr_pct_t, Kohler), 0.8.0. Four knobs, ONE
    # resolver (plotting/mrmodel.py: resolve_mr; the renderer calls it, so the CLI's
    # model_copy and the GUI's setattr paths are resolved too; the before-validator below
    # migrates files). None = auto everywhere.
    # WHAT  mr_parts: "even" (the branch-paired even part where the loop was separated, the
    #       raw loop, tagged, where not), "raw" (one branch: may carry Hall pickup), "odd" (the
    #       odd part / rho(0)), "even+raw" (both, each tagged). "both" = deprecated alias of
    #       even+raw with raw_style markers.
    mr_parts: Literal["even", "raw", "odd", "even+raw", "both"] | None = None
    #       raw_style: how even+raw draws the raw loop: "lines" (thin lines under the even
    #       symbols) or "markers" (hollow). auto = the style of the chosen display (measured:
    #       markers, paired: lines).
    raw_style: Literal["auto", "lines", "markers"] | None = None
    # HOW   mr_display (resistivity_mr_pct): auto (owner 2026-11-21) = "mirrored" where a loop
    #       was separated and the parts are even with no curves, else "measured"; stacked ->
    #       "paired". "measured": every main-branch point of the part at its own sign.
    #       "mirrored": the even part at the fields with a genuine time-reversal pair (down(+B),
    #       return(-B)), drawn at +B and mirrored to -B, with a caption under the figure. "half":
    #       the same points on B >= 0 only. "both_pairs": a closed loop's even part on both
    #       signs as measured (both pairs exist), else mirrored + a flag. "paired": genuine pairs
    #       only, at their own sign, plus the B = 0 vertex. Deprecated aliases: "lines_even" =
    #       even+raw / raw_style lines / paired; "stacked" = mr_layout stacked / paired.
    mr_display: Literal["auto", "mirrored", "measured", "paired", "half", "both_pairs",
                        "lines_even", "stacked"] | None = None
    # LAYOUT mr_layout (resistivity_mr_pct): "single" (None) or "stacked" = even MR over the
    #       odd part, sharing B. Combinations without a figure are declined with a reason
    #       (mrmodel.py), never drawn as something else.
    mr_layout: Literal["single", "stacked"] | None = None
    # R14: MR(T) at fixed fields (tesla) on resistivity_mr_pct_t, one series per field, from
    # the even part (common-field interpolation; a loop short of a field is declined).
    # None = today's MR at the common field.
    mr_fields_T: list[float] | None = None
    # R9 round 6: in "even" mode a loop WITHOUT an even part is not drawn (a note above the
    # frame names it). True draws its raw loop instead, hollow + dashed, legend "raw, no even
    # part" -- never in the even style.
    mr_raw_fallback: bool = False
    # R15 loop filter (MR loop kinds, MR(T), Kohler; display only). mr_loops_T: keep only the
    # loops whose held temperature lies in [lo, hi] K. mr_exclude_loops: leave out the loops at
    # these 0-based positions of each bridge's rho_h_curves (the JSON order). Loops left out
    # are named in the note above the figure and in a warning. None = every loop.
    mr_loops_T: tuple[float, float] | None = None
    # R16: the MR field loops and Kohler drawn as lines only, no markers (dense loops). Display
    # only; default False = markers as before.
    loop_lines_only: bool = False
    mr_exclude_loops: list[int] | None = None
    fit_window_shade: bool = False # opt-in grey shade over the fitted x-window on
                                   # cp_over_t / hc_c_over_t_linear / resistivity_rho_t —
                                   # owner 2026-09-05: "useful, but switched off by default"
    # figure request 4a: draw every Nth marker of each data series (dense sweeps). Markers only: the
    # data, a connecting line, every fit and every export keep all points. None = all markers.
    thin: int | None = Field(None, ge=2)
    # figure request 4b: start an axis at 0 when everything plotted on it is one-signed (y, x or both;
    # non-negative -> lower limit 0, non-positive -> upper limit 0). Linear axes only; an
    # explicit limit on that side wins. None = off.
    axes_from_zero: Literal["y", "x", "xy"] | None = None
    # R11: symmetric field grid for loop plots, [[bmax_T, step_T], ...] (display only);
    # None = GlobalStyle.field_grid (itself None = off). plotting/fieldgrid.py
    field_grid: list[tuple[float, float]] | None = None
    # D2 (append-only): split the MR field loops / Kohler plot at this held temperature (K)
    # into ONE figure with two side-by-side panels, (a) T <= split_t_K and (b) T > split_t_K,
    # each with its own legend and y scale; after the mr_loops_T / mr_exclude_loops filter.
    # An empty side is declined with a note. None = one panel (today). plotting/split.py
    split_t_K: float | None = None
    # D4 (append-only): the low-T fits drawn on cp_over_t. "best" (default since 2026-11-22):
    # ONE fit, the model the analysis itself selected (render._selected_lowt_fit; the one
    # whose gamma/beta/theta_D the text block prints), named "selected by ..." in the legend; "all": every fit (the pre-D4 figure); "none": no fit.
    # Display only: every fit stays in the JSON/CSV. fit_line False / fit_lines still apply.
    cp_fits: Literal["best", "all", "none"] = "best"

    @field_validator("field_grid")
    @classmethod
    def _check_field_grid(cls, v):
        if v is not None:
            from cryosweep_core.plotting.fieldgrid import validate_field_grid
            validate_field_grid(v)
        return v

    @model_validator(mode="before")
    @classmethod
    def _mr_aliases(cls, data):
        """Files (layout, store, GUI import): the old MR spellings become the new knobs
        (migrate_spec_dict). Not the only normaliser: model_copy/setattr skip validators, so
        the renderer resolves again (mrmodel.resolve_mr)."""
        return migrate_spec_dict(data)

    @field_validator("split_t_K")
    @classmethod
    def _check_split_t(cls, v):
        import math
        if v is not None and not math.isfinite(v):
            raise ValueError(f"split_t_K: a finite temperature in K, got {v}")
        return v

    @field_validator("mr_loops_T")
    @classmethod
    def _check_mr_loops_t(cls, v):
        if v is not None and not (v[0] <= v[1]):
            raise ValueError(f"mr_loops_T: expected (lo, hi) with lo <= hi, got {v}")
        return v

    @field_validator("mr_exclude_loops")
    @classmethod
    def _check_mr_exclude(cls, v):
        if v is not None and any(int(i) < 0 for i in v):
            raise ValueError(f"mr_exclude_loops: 0-based loop indices >= 0, got {v}")
        return v

class PlotEntry(BaseModel):
    """A single plot card: its kind key and per-plot overrides."""
    kind: str
    spec: PlotSpec = Field(default_factory=PlotSpec)

    @model_validator(mode="before")
    @classmethod
    def _mr_aliases_for_kind(cls, data):
        """The alias hook with the entry's kind, run BEFORE the nested PlotSpec validator
        (which knows no kind): on MR(T) / Kohler an old mr_display alias is dropped."""
        if isinstance(data, dict) and isinstance(data.get("spec"), dict):
            return {**data, "spec": migrate_spec_dict(data["spec"], data.get("kind"))}
        return data

class PlotLayout(BaseModel):
    """Ordered list of plot cards for one probe result."""
    plots: list[PlotEntry] = Field(default_factory=list)
    # Kinds that were backed (series() non-empty) when this layout was saved. Lets reconcile
    # tell "unbacked at save" (append once it becomes backed, e.g. R_H(T) after thickness is
    # entered) from "user unchecked" (never resurrect). None = store predates this field ->
    # recovery semantics (treat plots as the known set).
    known: list[str] | None = None
