from __future__ import annotations
import contextvars
import dataclasses
import math
import re
import numpy as np
import matplotlib
import matplotlib.text
import matplotlib.ticker
import matplotlib.transforms
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.lines import Line2D
from matplotlib.ticker import (FixedLocator, FuncFormatter, MaxNLocator, ScalarFormatter)
from cryosweep_core.fitting.heat_capacity import (_LOWT_FUNCS, LOWT_MODEL_KEYS,
                                                   LOWT_MODEL_LABELS)
from cryosweep_core.plotting.spec import (PlotSpec, GlobalStyle, connect_is_auto, eff_connect,
                                          eff_marker_size)
from cryosweep_core.plotting.catalog import (BUILTIN_PLOTKINDS, select_series, series_label,
                                        _field_scale, _held, _acms_label,
                                        tto_field_ls_map, tto_field_ls_label, ahe_scale,
                                        compare_label, hall_point_tag)
from cryosweep_core.robust import robust_range
from cryosweep_core.plotting.fitcolor import mark_fit as _mark_fit
from cryosweep_core.plotting import acted as _acted
from cryosweep_core.fitting.heat_capacity import MU_B_OVER_KB
from cryosweep_core.units import OE_PER_T
from cryosweep_core.fitting.entropy import dulong_petit_limit

_MM = 1.0 / 25.4
_KIND = {k.key: k for k in BUILTIN_PLOTKINDS}

_CONNECT_KINDS = {
    "inverse_chi", "vsm_moment_t", "vsm_chi_t", "vsm_chi_t_product",
    "resistivity_rho_t", "resistivity_mr_pct_t", "cp_over_t", "hc_c_over_t_linear",
    "hall_rh_t", "hall_mobility_t", "hall_n_t", "hall_r2_t", "hall_ahe_t", "hall_ahe_hc_t",
    "hall_tdep_RH_T", "hall_tdep_n_T", "hall_tdep_mobility_T", "hall_tdep_J_T",
    "tto_summary_t", "tto_kappa_t", "tto_seebeck_t", "tto_zt_t", "tto_wf_t", "tto_lorenz_t",
}

# Artists that are DRAWN CONCLUSIONS, not measurements. Every "which lines are the data?"
# filter must exclude all of them, so the set lives in ONE place: adding a new overlay gid
# here updates the robust view, the legend-marker snapshots and the tests at once. (When
# "fit-extrap" was added at 7 literal call sites instead, 7 tests silently reclassified the
# extrapolation as DATA -- the same shape as every other "check that no longer sees what it
# checks" bug in this file's history.)
NON_DATA_GIDS = ("refline", "fit", "fit-extrap", "legend-heading", "mr_switch_flag")
#: An empty, text-only legend entry naming the channel of a Hall figure (figure request 2a).
LEGEND_HEADING_GID = "legend-heading"

#: The frameless stats box every renderer draws (theta/C, gamma/beta/theta_D, rho0/RRR/Tc,
#: S_total, E_a). One source of truth: it used to be identified by its pinned literal
#: position `(0.02, 0.98)`, which stopped being an identity the moment `_place_annotation`
#: earned the right to move it.
ANNOTATION_GID = "annotation"

LEGEND_INSIDE_MAX = 11   # <= this many entries -> legend stays inside, byte-identical to today
LEGEND_MAX_ROWS   = 14   # rows per column when relocated (caps legend height)
LEGEND_MAX_COLS   = 4    # max columns when relocated (caps legend width -> axes can't collapse)
LEGEND_DENSE_PT   = 7    # font CAP for a relocated (dense) legend -> widens the plot at narrow sizes
# Long legends (owner decisions 2026-11-16). An ORDERED family -- every entry a temperature or
# a field -- of more than ~12 entries is coloured along a sequential colormap by value and
# keyed by one colourbar; any other long legend is fitted into at most this share of the
# canvas width, never by growing the canvas (an export is exactly the requested size).
LEGEND_ORDERED_MIN = 13          # ordered entries from which a colourbar replaces the legend
LEGEND_MAX_WIDTH_FRAC = 0.35     # an outside legend may take at most this share of the width
LEGEND_FIT_MAX_COLS = 6          # columns tried when fitting an outside legend
AXES_MIN_FRAC_WIDE = 0.6         # export / Focus: the plot keeps this share of the width
AXES_MIN_FRAC_CARD = 0.5         # a card (canvas smaller than the render size)
LEGEND_BELOW_MAX_ROWS = 3        # a legend below the plot: rows ...
LEGEND_BELOW_MAX_FRAC = 0.22     # ... and share of the canvas height
LEGEND_BELOW_KEEP_H = 0.75       # every plot keeps this share of its height above it
SHORT_FIT_KEY_MAX = 3            # a key this short that names a fit model is never left out
_LEGEND_NOTE = "{n} series\n(no legend;\nsee CSV)"
_LEGEND_EDGE_PT = 3.0            # gap between an outside legend and the canvas edge / plot
_ORDERED_CMAP_SPAN = (0.0, 0.9)  # viridis without its palest yellow (white background)

class NothingToPlot(ValueError):
    """This file simply has no data for the requested plot kind (e.g. an MR panel on a file
    with no field sweep). A ValueError subclass so every existing `except ValueError` caller
    keeps working; the GUI shows it as a calm "not applicable" note instead of an error."""


def _legend_ncol(n):
    return min(LEGEND_MAX_COLS, math.ceil(n / LEGEND_MAX_ROWS))

def _draw_legend(ax, legend_prop, style, spec, handles=None, force_loc=None, ordered_min=None,
                 channel_prefix=False):
    """legend_on toggle, frame toggle, and placement. Placement states:
      - an explicit matplotlib position ("upper left", ...) -> verbatim, the user's call;
      - "inside" -> the occupancy chooser's clearest inside position, never relocated;
      - "best" (default) -> occupancy chooser when <=LEGEND_INSIDE_MAX entries; relocated
        outside-right when the figure has no clear inside spot (or is genuinely dense);
      - "outside" -> forced outside-right.
    `force_loc` overrides the spec/style loc resolution (composite renderers)."""
    legend_on = spec.legend_on if spec.legend_on is not None else style.legend_on
    if not legend_on:
        if handles is not None or ax.get_legend_handles_labels()[0]:
            _acted.mark("spec.legend_on")       # D4: a legend that would have been drawn
        return
    if handles is None:
        handles = ax.get_legend_handles_labels()[0]
    handles = list(handles)
    if not handles:
        return
    _acted.mark("spec.legend_on")
    if any(getattr(h, "get_gid", lambda: None)() == SIGMA_BAR_GID for h in handles):
        _sigma_bar_label(ax.get_figure(root=True))   # P3: the entry's width counts in placement
    if ordered_min is None:
        from cryosweep_core.plotting.stylepreset import project_ordered_min
        ordered_min = project_ordered_min(style)          # D1: 8 under "project", else 13
    info = _ordered_info([getattr(h, "_cryosweep_label_src", None) or h.get_label()
                          for h in handles], style.field_unit, ordered_min,
                         channel_prefix=channel_prefix)
    if info is None and getattr(style, "style_preset", "default") == "project":
        handles = _project_temperature_legend(handles)    # D1: whole kelvin, sorted by T
    if info is not None:
        # an ordered family: one colourbar; the legend keeps only the non-ordered extras
        handles = _draw_ordered_colourbar(ax, handles, info, legend_prop, style)
        if not handles:
            return
    n = len(handles)
    if force_loc is not None:
        loc = force_loc
    else:
        loc = spec.legend_loc if spec.legend_loc is not None else style.legend_loc
    base = {"prop": legend_prop, "frameon": style.legend_frame, "handles": handles}
    if loc in _LEGEND_INSIDE_LOCS:               # explicit position: pass through verbatim
        ax.legend(**base, loc=loc)
        return
    many_t = (loc == "best" and force_loc is None and n <= LEGEND_INSIDE_MAX
              and _many_t_family([getattr(h, "_cryosweep_label_src", None) or h.get_label()
                                  for h in handles], style))
    if loc == "inside" or (loc == "best" and n <= LEGEND_INSIDE_MAX and not many_t):
        pick, clear = _occupancy_legend_loc(ax, handles, legend_prop, style)
        if clear or loc == "inside":             # "inside" always stays in (least-bad spot)
            ax.legend(**base, loc=pick)
            return
        # "best" with no clear inside spot -> the outside-right relocation below
    dense_prop = dict(legend_prop)                       # cap font only for the relocated dense legend
    from cryosweep_core.plotting.sizing import is_panel_mode
    if not is_panel_mode(style):         # panel mode: the canvas grows instead (figure request 5)
        dense_prop["size"] = min(legend_prop.get("size", LEGEND_DENSE_PT), LEGEND_DENSE_PT)
    base["prop"] = dense_prop
    # Outside, at the canvas' right edge and OUT of the layout; the layout rect gives the
    # plot (with every right-hand decoration of a twin/offset composite) the rest of the
    # width. The canvas never grows: `_fit_outside_legend` picks columns and font so the
    # legend fits its budget, else a compact "n series" note stands in.
    base.update(loc="center right", bbox_to_anchor=(1.0, 0.5), ncol=_legend_ncol(n))
    leg = ax.legend(**base)
    leg._cryosweep_src = (handles, [h.get_label() for h in handles], dense_prop["size"])
    leg._cryosweep_ctx = (legend_prop, style, spec)
    shown = _fit_outside_legend(ax, leg, AXES_MIN_FRAC_WIDE)
    # P3: a key left out with the hidden-bar wording is placed again from the start (inside
    # corners included) with the next shorter rung, down to the plain '±1σ'
    if (not shown and info is None and ax.get_legend() is leg and not leg.get_visible()
            and getattr(leg, "_cryosweep_omitted", None)
            and _sigma_label_step_down(handles, [h.get_label() for h in handles])[1]):
        leg.remove()
        _draw_legend(ax, legend_prop, style, spec, handles, force_loc=force_loc,
                     ordered_min=ordered_min, channel_prefix=channel_prefix)

# ---- ordered families: colour by value + one colourbar ----
_ORDERED_RE = re.compile(
    r"^\s*(?P<pre>(?:1/)?[^\d·=]{0,6}?)\s*(?:[TH]\s*=\s*)?"
    r"([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)\s*(mK|K|kOe|Oe|mT|T)\s*([↑↓]+)?\s*$")
# the same with a channel tag in front ("Ch1 20.0 K"): the T4 rule reads it as a family whose
# prefix names the channel (one grey key per channel), see `_ordered_info(channel_prefix=)`
_ORDERED_CH_RE = re.compile(
    r"^\s*(?P<pre>Ch\d+)\s+(?:[TH]\s*=\s*)?"
    r"([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)\s*(mK|K|kOe|Oe|mT|T)\s*([↑↓]+)?\s*$")
# unit -> (quantity, factor to the base unit: K for T, Oe for H)
_ORDERED_UNITS = {"K": ("T", 1.0), "mK": ("T", 1e-3), "Oe": ("H", 1.0), "kOe": ("H", 1e3),
                  "T": ("H", OE_PER_T), "mT": ("H", OE_PER_T * 1e-3)}


def _ordered_info(labels, field_unit="Oe", min_count=None, channel_prefix=False):
    """The labels' ordered family, or None. Ordered = more than ~12 labels that each read
    "<number> <unit>" (optionally with sweep arrows) for ONE quantity: temperature (K) or field
    (Oe/kOe/T). Other labels (fits, role keys) are extras (value None) and stay in a legend.
    Returns {"quantity", "unit", "values" (display unit, None for extras), "suffixes", "vmin",
    "vmax"}; the colourbar is in K for T and in the plotted field unit for H.
    `channel_prefix`: a "Ch<n> " tag in front of the value is a prefix too (the T4 rule, whose
    curves are already coloured along the family: a resistivity / MR label names its bridge)."""
    labels = list(labels)
    vals, sufs, pres, qty = [], [], [], set()
    for lab in labels:
        m = _ORDERED_RE.match(str(lab))
        if m is None and channel_prefix:
            m = _ORDERED_CH_RE.match(str(lab))
        if m is None:
            vals.append(None); sufs.append(None); pres.append(None)
            continue
        q, f = _ORDERED_UNITS[m.group(3)]
        qty.add(q)
        vals.append(float(m.group(2)) * f)
        sufs.append(m.group(4) or "")
        pres.append(m.group("pre").strip())
    good = [v for v in vals if v is not None]
    need = LEGEND_ORDERED_MIN if min_count is None else min_count
    if (len(qty) != 1 or len(good) < need or len(set(good)) < 3
            or len({p for p in pres if p is not None}) > 2):
        return None
    q = qty.pop()
    unit = "K" if q == "T" else ("T" if field_unit == "T" else "Oe")
    if unit == "Oe" and max(abs(v) for v in vals if v is not None) >= 1e4:
        unit = "kOe"                              # readable ticks: 15, 30, 45 rather than 15000
    scale = {"T": OE_PER_T, "kOe": 1e3}.get(unit, 1.0) if q == "H" else 1.0
    if scale != 1.0:
        vals = [None if v is None else v / scale for v in vals]
    good = [v for v in vals if v is not None]
    return {"quantity": q, "unit": unit, "values": vals, "suffixes": sufs, "prefixes": pres,
            "vmin": min(good), "vmax": max(good)}


_T_LABEL_RE = re.compile(r"(?P<num>[-+]?\d+(?:\.\d*)?)(?P<unit>\s*K)(?![A-Za-z])")


def _project_temperature_labels(labels):
    """D1 (project preset): (order, new_labels) for a legend whose entries carry ONE
    temperature each ("<number> K", any prefix/suffix such as a channel or sweep arrows).
    order sorts the temperature entries by T (stable), the others keep their place after them;
    the numbers read in whole kelvin when every pair of neighbouring distinct temperatures is
    1 K or more apart, else with one decimal. Fewer than two temperature entries: unchanged."""
    labels = [str(l) for l in labels]
    temps = []
    for lab in labels:
        ms = list(_T_LABEL_RE.finditer(lab))
        temps.append(float(ms[0].group("num")) if len(ms) == 1 else None)
    idx = [i for i, t in enumerate(temps) if t is not None]
    if len(idx) < 2:
        return list(range(len(labels))), labels
    uniq = sorted(set(temps[i] for i in idx))
    whole = all(b - a >= 1.0 for a, b in zip(uniq, uniq[1:]))
    fmt = "{:.0f}" if whole else "{:.1f}"
    new = list(labels)
    for i in idx:
        new[i] = _T_LABEL_RE.sub(lambda m: fmt.format(float(m.group("num"))) + m.group("unit"),
                                 labels[i], count=1)
    order = sorted(idx, key=lambda i: temps[i]) + [i for i in range(len(labels))
                                                   if temps[i] is None]
    return order, new


def _project_temperature_legend(handles):
    """Apply _project_temperature_labels to legend handles: relabel and reorder."""
    order, new = _project_temperature_labels([h.get_label() for h in handles])
    for h, lab in zip(handles, new):
        if h.get_label() != lab and hasattr(h, "set_label"):
            h.set_label(lab)
    return [handles[i] for i in order]


def _cut_viridis(cmap):
    """V1C (owner 2026-12-03): viridis (or viridis_r) clipped to _ORDERED_CMAP_SPAN, so no
    series -- hollow markers above all -- is drawn in its palest yellow, invisible on white.
    Any other colormap is returned as is. Colours are picked before a marker's fill is known
    (the global marker_fill runs after the renderer), so filled markers and lines on these
    paths take the same cut."""
    name = getattr(cmap, "name", "")
    if name not in ("viridis", "viridis_r"):
        return cmap
    lo, hi = _ORDERED_CMAP_SPAN
    out = matplotlib.colors.ListedColormap(
        matplotlib.colormaps["viridis"](np.linspace(lo, hi, 256)), name="cryosweep_ordered")
    return out.reversed() if name == "viridis_r" else out


def _ordered_cmap(style):
    cmap = None
    if style.colormap:
        try:
            cmap = _cut_viridis(matplotlib.colormaps[style.colormap])
        except KeyError:
            cmap = None
    if cmap is None:
        base = matplotlib.colormaps["viridis"]
        lo, hi = _ORDERED_CMAP_SPAN
        cmap = matplotlib.colors.ListedColormap(base(np.linspace(lo, hi, 256)),
                                                name="cryosweep_ordered")
    return cmap.reversed() if style.colormap_reverse else cmap


def _ordered_norm(info):
    vmin, vmax = info["vmin"], info["vmax"]
    if vmax <= vmin:
        vmin, vmax = vmin - 0.5, vmax + 0.5
    return matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)


def _ordered_colour_map(labels, style):
    """{label: colour by value} when `labels` are an ordered family, else None. The renderers
    colour their series with it, so each curve already carries the colourbar's colour."""
    from cryosweep_core.plotting.stylepreset import project_ordered_min
    info = _ordered_info(labels, style.field_unit, project_ordered_min(style))
    if info is None:
        return None
    cmap, norm = _ordered_cmap(style), _ordered_norm(info)
    return {lab: matplotlib.colors.to_hex(cmap(norm(v)), keep_alpha=True)
            for lab, v in zip(labels, info["values"]) if v is not None}


def _handle_colour(h):
    try:
        art = h[0] if isinstance(h, tuple) or hasattr(h, "lines") else h
        if hasattr(h, "lines"):                  # ErrorbarContainer
            art = h.lines[0]
        return matplotlib.colors.to_rgba(art.get_color())
    except Exception:
        return None


def _recolour(fig, old, new):
    """Every line / collection drawn in colour `old` takes colour `new` (a series and its
    unlabelled companions -- hollow points, error bars, a fit in the series colour)."""
    to = matplotlib.colors.to_rgba
    for a in fig.axes:
        for ln in a.lines:
            try:
                if to(ln.get_color()) == old:
                    ln.set_color(new)
                if ln.get_markerfacecolor() not in ("none", None) and to(ln.get_markerfacecolor()) == old:
                    ln.set_markerfacecolor(new)
                if to(ln.get_markeredgecolor()) == old:
                    ln.set_markeredgecolor(new)
            except (ValueError, TypeError):
                continue
        for c in a.collections:
            try:
                ec = c.get_edgecolor()
                if len(ec) and all(tuple(e) == old for e in ec):
                    c.set_edgecolor(new)
                fc = c.get_facecolor()
                if len(fc) and all(tuple(e) == old for e in fc):
                    c.set_facecolor(new)
            except (ValueError, TypeError):
                continue


#: attribute naming the family entry (its legend label, or a grouped kind's group) a drawn
#: artist belongs to: a series' markers and the fit drawn for it. The ordered recolouring
#: reads it when two entries share a colour (more series than the colour cycle), where
#: recolouring by the old colour would merge them.
FAMILY_KEY_ATTR = "_cryosweep_family_key"


def _tag_family(artist, key):
    if artist is not None and key is not None:
        setattr(artist, FAMILY_KEY_ATTR, str(key))
    return artist


def _recolour_line(ln, new):
    """One line takes colour `new`: its line, a filled marker's face and an edge that was
    drawn in the line colour (a user edge colour stays)."""
    to = matplotlib.colors.to_rgba
    try:
        old = to(ln.get_color())
        ln.set_color(new)
        face = ln.get_markerfacecolor()
        if face not in ("none", None) and to(face) == old:
            ln.set_markerfacecolor(new)
        if to(ln.get_markeredgecolor()) == old:
            ln.set_markeredgecolor(new)
    except (ValueError, TypeError):
        pass


def _recolour_by_family_key(fig, handles, info, cmap, norm):
    """Recolour every artist tagged with a family entry's key to that entry's value colour.
    Returns True when at least one tagged artist was found (False: nothing is tagged, the
    caller keeps its colour-matching path)."""
    want = {}
    for h, v in zip(handles, info["values"]):
        if v is None:
            continue
        key = getattr(h, "_cryosweep_label_src", None) or h.get_label()
        want[str(key)] = cmap(norm(v))
    found = False
    for a in fig.axes:
        for ln in a.lines:
            key = getattr(ln, FAMILY_KEY_ATTR, None)
            if key in want:
                _recolour_line(ln, want[key])
                found = True
    return found


def _t4_fits_black(fig, style):
    """T4 (projfix 2026-11-29): under a T colour bar that replaced a legend, the fit lines
    drawn for the family's series (unlabelled) are black, as they were next to the
    categorical colours before the bar -- one colour reads as "the fit", and a fit in a T
    colour would be hidden under its own markers. A user `fit_color` wins."""
    if getattr(style, "fit_color", None) is not None:
        return
    from cryosweep_core.plotting.fitcolor import _is_fit
    for a in _host_axes(fig):
        for ln in a.lines:
            if ((_is_fit(ln) or ln.get_gid() == "fit-extrap")
                    and str(ln.get_label()).startswith("_")):
                ln.set_color("black")


#: R1 (owner 2026-11-29: the T colour bar stays on the right whatever the font). A one-frame
#: plot keys its ordered family with a bar on the RIGHT unless the canvas is narrower than
#: this many ems (em = the largest text size in play). The test reads only the canvas width
#: and the font SIZE, never a measured text width, so the family cannot flip it. 22 em is
#: where the widest family we ship (DejaVu, the default) still leaves the plot half the width
#: (AXES_MIN_FRAC_CARD) beside a right bar: 9 pt -> 70 mm, plot share 0.51 (Times 0.56);
#: at 60 mm (19 em) the share is 0.42 and at 50 mm 0.30 -- a crushed plot, so "top".
CBAR_RIGHT_MIN_EM = 22.0


def _bar_right_crushes(fig, style, bar_pt):
    """True when the canvas is narrower than CBAR_RIGHT_MIN_EM ems (font-independent)."""
    pts = [bar_pt, getattr(style, "font_pt", None), getattr(style, "tick_size", None),
           getattr(style, "label_size", None)]
    em = max(float(p) for p in pts if p)
    width_pt = fig.get_size_inches()[0] * 72.0
    return width_pt < CBAR_RIGHT_MIN_EM * em


def _draw_ordered_colourbar(ax, handles, info, legend_prop, style):
    """Colour the ordered family by value, key it with ONE colourbar labelled with the
    quantity and unit, and return the handles the (small) legend still needs: the
    non-ordered extras plus, when the family's entries differ in line style / marker / fill
    by sweep direction, one grey proxy per direction."""
    fig = ax.get_figure()
    cmap, norm = _ordered_cmap(style), _ordered_norm(info)
    olds = [_handle_colour(h) for h, v in zip(handles, info["values"]) if v is not None]
    unique = len(set(olds)) == len(olds)
    # two entries share a colour: recolouring by colour would merge them, so the drawn
    # artists are found by the family key they were tagged with (series + its fit)
    if not unique:
        _recolour_by_family_key(fig, handles, info, cmap, norm)
    for h, v in zip(handles, info["values"]):
        if v is None:
            continue
        new = cmap(norm(v))
        old = _handle_colour(h)
        if old is None or old == tuple(new):
            continue
        if unique:
            _recolour(fig, old, new)
        elif hasattr(h, "set_color"):
            h.set_color(new)
    if getattr(fig, "_cryosweep_cbar", None) is None:
        hosts, seen = [], []
        for a in fig.axes:
            if (a.get_subplotspec() is None or a.get_label() in ("<colorbar>", "inset")
                    or not a.get_visible()):
                continue
            b = tuple(np.round(a.get_position(original=True).bounds, 6))
            if b not in seen:
                seen.append(b); hosts.append(a)
        sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        size = legend_prop.get("size", LEGEND_DENSE_PT)
        fam = {"fontfamily": legend_prop["family"]} if legend_prop.get("family") else {}

        def _make(location):
            cb = fig.colorbar(sm, ax=hosts or [ax], location=location, fraction=0.05,
                              pad=0.02, aspect=25 if location == "right" else 40)
            cb.set_label(f"{info['quantity']} ({info['unit']})", fontsize=size, **fam)
            cb.ax.tick_params(labelsize=size)
            (cb.ax.yaxis if location == "right" else cb.ax.xaxis).set_major_locator(
                MaxNLocator(5))
            cb.outline.set_linewidth(0.5)
            return cb
        cb = _make("right")
        eng = fig.get_layout_engine()
        if eng is not None:
            eng.execute(fig)
            # the measured test (before R1); it now decides only for a twin composite, whose
            # right-hand axis already takes the width
            measured_top = (_axes_union_frac(fig, fig.canvas.get_renderer())
                            < AXES_MIN_FRAC_WIDE)
            twin = len(_host_axes(fig)) > len(hosts)
            top = measured_top if twin else _bar_right_crushes(fig, style, size)
            if top != measured_top:
                _look(fig, "R1")                 # compare_tips: placement differs from before
            if top:
                cb.remove()
                cb = _make("top")
        fig._cryosweep_cbar = cb
    extras = [h for h, v in zip(handles, info["values"]) if v is None]
    # a labelled prefix ("1/χ 5 kOe" next to "5 kOe": a twin axis) -> one grey key per kind
    kinds = list(dict.fromkeys(p for p, v in zip(info.get("prefixes", []), info["values"])
                               if v is not None))
    if len(kinds) > 1:
        firsts = {k: next(h for h, p, v in zip(handles, info["prefixes"], info["values"])
                          if v is not None and p == k) for k in kinds}
        hollow = {k: isinstance(h, Line2D) and str(h.get_markerfacecolor()) == "none"
                  for k, h in firsts.items()}
        # kinds told apart by fill (MR "even" filled / "raw" hollow): the key keeps the fill
        by_fill = len(set(hollow.values())) > 1
        for k in kinds:
            h = firsts[k]
            name = k or ax.get_ylabel().split(" (")[0].strip() or "data"
            _m = re.fullmatch(r"Ch(\d+)", name)
            if _m and int(_m.group(1)) in (getattr(style, "channel_labels", None) or {}):
                name = style.channel_labels[int(_m.group(1))]       # figure request 2a
                _acted.mark("style.channel_labels")
            if isinstance(h, Line2D):
                face = "0.35" if by_fill and not hollow[k] else "none"
                extras.append(Line2D([], [], color="0.35", marker=h.get_marker(),
                                     ls=h.get_linestyle(), markerfacecolor=face, label=name))
    # ↑ and ↓ of one value now share a colour: when they are drawn alike, ↓ takes an open
    # triangle (markers) / a dashed line (line-only loops) -- applied after the style roles
    # (`_apply_sweep_direction`) -- and a small "↑ / ↓" key says which is which
    dirs = {sfx for v, sfx in zip(info["values"], info["suffixes"]) if v is not None}
    if {"↑", "↓"} <= dirs:
        downs = [h for h, v, sfx in zip(handles, info["values"], info["suffixes"])
                 if v is not None and sfx == "↓" and isinstance(h, Line2D)]
        ups = [h for h, v, sfx in zip(handles, info["values"], info["suffixes"])
               if v is not None and sfx == "↑" and isinstance(h, Line2D)]
        # always the explicit scheme: a fill or line-style difference drawn by the renderer
        # is too faint to carry the direction once both sweeps share one colour
        if downs and ups:
            fig._cryosweep_sweep_down = downs
            return extras + [
                Line2D([], [], color="0.35", marker="o", ls="-", markerfacecolor="none", label="↑"),
                Line2D([], [], color="0.35", marker="^", ls="--", markerfacecolor="none",
                       label="↓")]
    # a sweep-direction distinction drawn in line style / marker / fill stays in the legend
    first = {}
    for h, v, s in zip(handles, info["values"], info["suffixes"]):
        if v is not None and s and s not in first and isinstance(h, Line2D):
            first[s] = h
    if len(first) >= 2:
        looks = {s: (h.get_linestyle(), h.get_marker(),
                     str(h.get_markerfacecolor()) == "none") for s, h in first.items()}
        if len(set(looks.values())) > 1:
            extras += [Line2D([], [], color="0.35", ls=ls if ls not in ("None", "none") else "none",
                              marker=mk, markerfacecolor="none" if hollow else "0.35",
                              label=s) for s, (ls, mk, hollow) in looks.items()]
    return extras


# ---- outside legends: fit into a width budget, never grow the canvas ----

def _set_legend_layout(leg, ncol, size):
    """Rebuild a legend's box in place at `ncol` columns and `size` pt."""
    handles, labels, _size0 = leg._cryosweep_src
    leg.prop.set_size(size)
    leg._fontsize = leg.prop.get_size_in_points()
    leg._ncols = ncol
    title = leg.get_title().get_text()
    texts_props = [(t.get_color(), t.get_fontfamily()) for t in leg.get_texts()]
    leg._init_legend_box(handles, labels, True)
    leg._set_loc(leg._loc)                        # re-attach the box's offset (as __init__)
    leg.set_title(title)
    for t, (c, fam) in zip(leg.get_texts(), texts_props):
        t.set_color(c); t.set_fontfamily(fam)
    leg.stale = True


def _host_axes(fig):
    return [a for a in fig.axes if a.get_label() not in ("<colorbar>", "inset")
            and a.get_visible() and a.get_subplotspec() is not None]


def _axes_union_frac(fig, rend=None):
    boxes = [a.get_window_extent(rend) for a in _host_axes(fig)]
    if not boxes:
        return 1.0
    return (max(b.x1 for b in boxes) - min(b.x0 for b in boxes)) / max(fig.bbox.width, 1.0)


def _clear_legend_note(ax):
    for t in [t for t in ax.texts if t.get_gid() == LEGEND_SUMMARY_GID]:
        t.remove()


def _legend_floor_pt(leg):
    """Smallest font an outside legend may shrink to: _LEGEND_MIN_PT, or 7 pt in panel mode
    (figure request 5: there the canvas grows for the legend, and no text goes below 7 pt)."""
    ctx = getattr(leg, "_cryosweep_ctx", None)
    st = ctx[1] if ctx else None
    from cryosweep_core.plotting.sizing import is_panel_mode
    return max(_LEGEND_MIN_PT, 7.0) if st is not None and is_panel_mode(st) else _LEGEND_MIN_PT


def _fit_outside_legend(ax, leg, min_frac, relayout=None):
    """Place an outside legend at the canvas' right edge within its budget: at most
    `LEGEND_MAX_WIDTH_FRAC` of the width and no more than leaves the plot `min_frac` of it;
    at most `LEGEND_MAX_ROWS` rows and the canvas height. Tried from the legend's own font
    down to `_LEGEND_MIN_PT`, fewest columns first. Nothing fits -> the legend is hidden and
    one line "n series" stands in the same margin. The layout rect reserves the margin, so
    the legend lies on the canvas and off the plot by construction. Returns True if the
    legend itself is shown."""
    fig = ax.get_figure()
    eng = fig.get_layout_engine()
    if eng is None or not hasattr(leg, "_cryosweep_src"):
        return True
    if relayout is None:
        relayout = lambda: eng.execute(fig)                       # noqa: E731
    leg._cryosweep_fit = True
    if not hasattr(fig, "_cryosweep_rect_pre_legend"):
        fig._cryosweep_rect_pre_legend = tuple(eng.get().get("rect", (0, 0, 1, 1)))
    _clear_legend_note(ax)
    leg.set_visible(True)
    leg.set_in_layout(False)
    leg.set_loc("center right")
    _legend_rect(fig, None)                       # the plot's full canvas while measuring
    relayout()
    rend = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    edge = _LEGEND_EDGE_PT * fig.dpi / 72.0
    a0 = _axes_union_frac(fig, rend)
    h0 = [a.get_window_extent(rend).height for a in _host_axes(fig)]
    leg._cryosweep_k1 = False
    if getattr(leg, "_cryosweep_src0", None) is not None:   # rule B wrapped the labels:
        leg._cryosweep_src, leg._cryosweep_src0 = leg._cryosweep_src0, None   # measure afresh
    handles, labels, size0 = leg._cryosweep_src
    n = len(labels)
    # rule A (fontfix): more temperatures than colours -> the T colour bar, decided by the
    # series before any legend placement is measured (a font must not flip it)
    ctx0 = getattr(leg, "_cryosweep_ctx", None)
    if (ctx0 is not None and _many_t_family(
            [getattr(h, "_cryosweep_label_src", None) or lab for h, lab in zip(handles, labels)],
            ctx0[1])
            and _t4_colour_bar(ax, leg, handles, labels, relayout)):
        return True

    def _place(width_px, height_px):
        _legend_rect(fig, 1.0 - (width_px + 2 * edge) / W)
        relayout()
        pos = ax.get_position()
        yc = pos.y0 + pos.height / 2.0
        hf = height_px / H
        yc = min(max(yc, hf / 2.0 + 0.005), 1.0 - hf / 2.0 - 0.005)
        return yc

    budget = min(LEGEND_MAX_WIDTH_FRAC * W, (a0 - min_frac) * W - 2 * edge)
    lo = _legend_floor_pt(leg)
    sizes, s = [], float(size0)
    while s >= lo - 1e-9:
        sizes.append(s); s -= 1.0
    if not sizes or sizes[-1] > lo:
        sizes.append(lo)
    for _attempt in range(2):
        choice = None
        for size in sizes:
            for ncol in range(max(1, math.ceil(n / LEGEND_MAX_ROWS)), LEGEND_FIT_MAX_COLS + 1):
                _set_legend_layout(leg, ncol, size)
                bb = leg.get_window_extent(rend)
                if bb.height > 0.96 * H:
                    continue                     # more columns -> fewer rows
                if bb.width <= budget:
                    choice = (ncol, size, bb)
                break                            # wider from here on: try a smaller font
            if choice is not None:
                break
        if choice is None:
            break
        ncol, size, bb = choice
        yc = _place(bb.width, bb.height)
        leg.set_bbox_to_anchor((1.0 - edge / W, yc), transform=fig.transFigure)
        r2 = fig.canvas.get_renderer()
        frac = _axes_union_frac(fig, r2)
        hosts = _host_axes(fig)
        # a panel grid: every panel keeps its share too, not only the union
        each = all(a.get_window_extent(r2).width >= 0.9 * min_frac / len(hosts) * W
                   for a in hosts) if len(hosts) > 1 else True
        if frac >= min_frac - 0.002 and each:
            return True
        budget -= (min_frac - frac) * W + 1.0    # the decorations ate more: tighten, retry
    _legend_rect(fig, None)
    # 2) below the plot, across the canvas width: at most LEGEND_BELOW_MAX_ROWS rows and
    #    `LEGEND_BELOW_MAX_FRAC` of the height -- a few long labels (fit models) keep their key
    # not in a card, and not under a fit block placed below the plot (that owns the space);
    # a fit block inside the plot must still find a clear corner on the shorter axes
    anns = [t for t, _v in getattr(fig, "_cryosweep_ann_fits", [])
            if t.axes is not None and t.get_visible()]
    below_ok = (min_frac >= AXES_MIN_FRAC_WIDE
                and not any(getattr(t, "_cryosweep_below", False) for t in anns))
    for size in (sizes if below_ok else ()):
        choice = None
        for ncol in range(max(1, math.ceil(n / LEGEND_BELOW_MAX_ROWS)), n + 1):
            _set_legend_layout(leg, ncol, size)
            bb = leg.get_window_extent(rend)
            if bb.width > W - 2 * edge:
                break
            if bb.height <= LEGEND_BELOW_MAX_FRAC * H:
                choice = bb
                break
        if choice is None:
            continue
        leg.set_loc("lower center")
        _legend_rect(fig, None, below=(choice.height + 2 * edge) / H)
        relayout()
        boxes = [a.get_position() for a in _host_axes(fig)]
        xc = (min(b.x0 for b in boxes) + max(b.x1 for b in boxes)) / 2.0
        half = choice.width / 2.0 / W
        xc = min(max(xc, half + edge / W), 1.0 - half - edge / W)
        leg.set_bbox_to_anchor((xc, edge / H + getattr(fig, "_cryosweep_caption_strip", 0.0)),
                               transform=fig.transFigure)
        saved = [(t, _annotation_state(t)) for t in anns]
        # the caption's strip (T1/L4) is the caption's cost, not the legend's
        cap_px = getattr(fig, "_cryosweep_caption_strip", 0.0) * H
        tall = all(a.get_window_extent(rend).height >= LEGEND_BELOW_KEEP_H * h - cap_px
                   for a, h in zip(_host_axes(fig), h0))
        # a rotated y label sized to its panel at render time must still fit the shorter
        # panel (stacked panels: it would run off the canvas)
        tall = tall and all(not a.yaxis.label.get_text() or
                            a.yaxis.label.get_window_extent(rend).height
                            <= YLABEL_FIT_FRAC * a.get_window_extent(rend).height
                            for a in fig.axes if a.get_visible())
        if tall and not any(_ann_on_ink(t) for t in anns):
            return True
        # the shorter plot moved the data under a fit block: re-fit it from its own variants
        # (a wrap) before giving the legend up for a note
        if tall and _refit_annotations_on_ink(fig, anns):
            return True
        for t, st in saved:                       # a fit block lost its corner: not here
            _restore_annotation(t, st)
        leg.set_loc("center right")
        _legend_rect(fig, None)
        relayout()
        break
    _legend_rect(fig, None)
    leg.set_loc("center right")
    # 3) a small ordered family (fields / temperatures, here a twin's chi and 1/chi): the same
    #    colourbar + small key as a long one, rather than a note (render time only: the
    #    figure gains a colourbar axes once)
    ctx = getattr(leg, "_cryosweep_ctx", None)
    one_frame = len({tuple(np.round(a.get_position().bounds, 4)) for a in _host_axes(fig)}) == 1
    if (ctx is not None and not getattr(fig, "_cryosweep_legend_final", False)
            and getattr(fig, "_cryosweep_cbar", None) is None and one_frame
            and _multi_kind_ordered(labels, ctx[1].field_unit)):
        leg.remove()
        _draw_legend(ax, ctx[0], ctx[1], ctx[2], handles=list(handles), ordered_min=3,
                     force_loc="outside")       # the small key: off the plot like the original
        return True
    # 4) a short key (fit models, a few series) never collapses to a note: a free inside
    #    corner at a smaller font, else the least-covered corner with a white backing
    #    (rule B: a short fit-model key takes a corner only clear of reference lines and of
    #    an inset's tick labels too, and never a backed one -- step 5 places it instead)
    fit_key = n <= SHORT_FIT_KEY_MAX and any(getattr(h, "get_gid", lambda: None)() == "fit"
                                             for h in handles)
    # K2 (owner 2026-12-03) only improves on this step: a short marker key keeps the corner
    # (free, or backed on almost nothing) the old rule gives it; K2 acts in step 5, where the
    # old outcome was "key: see CSV"
    marker_key = not fit_key and n <= SHORT_FIT_KEY_MAX and _is_marker_key(handles)
    if n <= LEGEND_INSIDE_MAX:
        relayout()
        leg.set_bbox_to_anchor(None)
        best = None
        for size in sizes:
            _set_legend_layout(leg, 1, size)
            for loc in _LEGEND_INSIDE_CORNERS:
                leg.set_loc(loc)
                hits = _legend_corner_hits(ax, leg)
                if hits == 0 and not fit_key:
                    return True
                if hits == 0 and _clear_of_reflines_and_insets(ax, leg):
                    leg._cryosweep_k1 = True
                    return True
                if best is None or hits < best[0]:
                    best = (hits, size, loc)
        # no free corner: a backed key only where it hides (almost) nothing -- a key on the
        # data is worse than the note
        if best is not None and best[0] <= 2 and not fit_key:
            _set_legend_layout(leg, 1, best[1])
            leg.set_loc(best[2])
            _back_legend(leg)
            return True
        leg.set_loc("center right")
    # nothing fits (T4, stage C): a temperature family becomes a T colour bar (the curves
    # coloured by T, keyed once); any other family gets no box -- the legend is left out and
    # a warning says so (the series are listed in the CSV)
    if _t4_colour_bar(ax, leg, handles, labels, relayout):
        return True
    # 5) rule B (fontfix): a short key that names a fit model is never left out for "key:
    #    see CSV" -- the model name stays on the figure. Below the axes (the fit blocks move
    #    out of its way: a clear corner, else below the axes above the key), never on data.
    #    K2 (owner 2026-12-03): a short key of marker entries (the +B / -B / asym key left
    #    beside a T colour bar) takes the same corner-or-below placement, but below the axes
    #    only where the plot keeps its height, its decorations and a T colour bar its room
    #    (`guard_h0`); else it gives way as below, as a fit key that fits nowhere does.
    # a marker key that gives way leaves the layout as it found it: the constrained layout
    # has more than one fixed point (text in axes coordinates), so the attempt's relayouts
    # would otherwise move the plot it hands back
    boxes0 = ([(a_, a_.get_position(original=True).frozen(), a_.get_position().frozen())
               for a_ in fig.axes] if marker_key else [])
    if ((fit_key or marker_key)
            and _short_fit_key_below(fig, ax, leg, n, sizes, edge, anns, relayout,
                                     below=min_frac >= AXES_MIN_FRAC_WIDE,
                                     guard_h0=h0 if marker_key else None)):
        _look(fig, "K1" if fit_key else "K2")
        return True
    for a_, orig, act in boxes0:
        a_._set_position(orig, which="original")
        a_._set_position(act, which="active")
    # P3: a key that fits nowhere with the hidden-bar wording tries its shorter rung first
    # (down to the plain '±1σ' every such key fitted with before), rather than going away
    labels2, stepped = ((labels, False) if not getattr(fig, "_cryosweep_legend_final", False)
                        else _sigma_label_step_down(handles, labels))  # render time: _draw_legend
    if stepped:
        leg._cryosweep_src = (handles, labels2, size0)
        _set_legend_layout(leg, max(1, math.ceil(n / LEGEND_MAX_ROWS)), size0)
        return _fit_outside_legend(ax, leg, min_frac, relayout)
    _set_legend_layout(leg, max(1, math.ceil(n / LEGEND_MAX_ROWS)), size0)
    leg.set_visible(False)
    _legend_rect(fig, None)
    relayout()
    leg._cryosweep_omitted = n                # warned by _render_kind_canvas if it stays so
    _refit_annotations_on_ink(fig, anns)      # the wider plot may have moved data under it
    return False


def _is_marker_key(handles):
    """K2: every entry of the key is a marker without a line (a role / sign key such as
    R_xy(+B), R_xy(-B), R_asym); a heading entry (no marker, no line) may stand with them."""
    marks = 0
    for h in handles:
        if not isinstance(h, Line2D) or str(h.get_linestyle()) not in ("None", "none", "", " "):
            return False
        if str(h.get_marker()) not in ("None", "none", "", " "):
            marks += 1
    return marks > 0


def _t4_roomy(fig, rend=None):
    """T4's room test for a plot beside its T colour bar: every host axes keeps 30 % of the
    canvas width and 20 % of its height."""
    rend = rend or fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    return all(a.get_window_extent(rend).width >= 0.3 * W
               and a.get_window_extent(rend).height >= 0.2 * H for a in _host_axes(fig))


def _drawn_tick_labels(ax):
    """The tick labels the axes actually draws (inside the view limits; matplotlib keeps
    labels for ticks beyond the view that are never drawn)."""
    out = []
    for axis in (ax.xaxis, ax.yaxis):
        try:
            ticks = axis._update_ticks()
        except Exception:                     # noqa: BLE001 (private API moved: all labels)
            out += list(axis.get_ticklabels())
            continue
        for t in ticks:
            out += [lab for lab in (t.label1, t.label2) if lab.get_visible()]
    return out


def _below_key_guard(fig, leg, h0, collapsed):
    """K2 guard (verify 2026-12-03) for a key placed below the axes: the layout held (no
    collapse), every host axes keeps LEGEND_BELOW_KEEP_H of its height without the key (the
    caption strip is the caption's cost, as in step 2), a rotated y label still fits its
    axes, the key is on no tick or axis label, and a T colour bar keeps T4's room."""
    if collapsed:
        return False
    rend = fig.canvas.get_renderer()
    hosts = _host_axes(fig)
    cap_px = getattr(fig, "_cryosweep_caption_strip", 0.0) * fig.bbox.height
    if not all(a.get_window_extent(rend).height >= LEGEND_BELOW_KEEP_H * h - cap_px
               for a, h in zip(hosts, h0)):
        return False
    if not all(not a.yaxis.label.get_text()
               or a.yaxis.label.get_window_extent(rend).height
               <= YLABEL_FIT_FRAC * a.get_window_extent(rend).height
               for a in fig.axes if a.get_visible()):
        return False
    bb = leg.get_window_extent(rend)
    for a in hosts:
        for t in _drawn_tick_labels(a) + [a.xaxis.label, a.yaxis.label]:
            if t.get_visible() and t.get_text() and bb.overlaps(t.get_window_extent(rend)):
                return False
    if getattr(fig, "_cryosweep_cbar", None) is not None and not _t4_roomy(fig, rend):
        return False
    return True


def _short_fit_key_below(fig, ax, leg, n, sizes, edge, anns, relayout, below=True,
                         guard_h0=None):
    """Rule B (fontfix 2026-11-29): a short key that names a fit model stays on the figure.
    a) a clear inside corner (no data, fit or text under it), its long labels wrapped if need
       be (one column, the legend's font down to its floor);
    b) else -- not in a card (`below` False), whose axes keep their share -- below the axes,
       across the canvas width (as many columns as fit, labels wrapped if need be), and every
       fit block moves off the data: a block already below the axes is re-reserved above the
       key's strip; a block inside the axes that the shorter plot put on ink is re-placed from
       its own variants, else below the axes.
    `guard_h0` (K2, a marker key): the host axes heights without the key; part b is taken only
    where `_below_key_guard` holds, else the key gives way (False) as a fit key that does not
    fit at all does.
    True when the key is shown."""
    import textwrap
    rend = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    handles, labels, size0 = leg._cryosweep_src
    leg._cryosweep_src0 = leg._cryosweep_src     # the unwrapped labels, for the next fit
    # a) a clear inside corner with the long labels wrapped (a model name over two lines):
    #    the plot keeps its size, so the layout (and a panel-mode canvas) has a fixed point
    longest = max((len(str(lab)) for lab in labels), default=0)
    wraps = []
    for k in (None, "comma", max(12, (longest + 1) // 2)):
        if k is None:
            w_ = [str(lab) for lab in labels]
        elif k == "comma":
            w_ = [str(lab).replace(", ", ",\n", 1) for lab in labels]
        else:
            w_ = [chr(10).join(textwrap.wrap(str(lab), k)) or str(lab) for lab in labels]
        if w_ not in wraps:
            wraps.append(w_)
    leg.set_visible(True)
    _legend_rect(fig, None)
    relayout()
    leg.set_bbox_to_anchor(None)
    for size in sizes:
        for w_ in wraps:
            leg._cryosweep_src = (handles, w_, size0)
            _set_legend_layout(leg, 1, size)
            for loc in _LEGEND_INSIDE_CORNERS:
                leg.set_loc(loc)
                if _legend_corner_hits(ax, leg) == 0 and _clear_of_reflines_and_insets(ax, leg):
                    leg._cryosweep_k1 = True
                    return True
    leg._cryosweep_src = (handles, labels, size0)
    if not below:                 # a card keeps its axes: no strip below them (stage 2 too)
        leg._cryosweep_src0 = None
        _set_legend_layout(leg, max(1, math.ceil(n / LEGEND_MAX_ROWS)), size0)
        leg.set_loc("center right")
        return False
    # b) below the axes, across the canvas width
    choice = None
    for size in sizes:
        for ncol in range(n, 0, -1):
            _set_legend_layout(leg, ncol, size)
            bb = leg.get_window_extent(rend)
            if bb.width <= W - 2 * edge:
                choice = bb
                break
        if choice is not None:
            break
    # still too wide in one column at the floor font: wrap the long labels (a model name
    # over two lines), one column -- the key is compacted, not dropped
    for k in range(longest - 1, 11, -1):
        if choice is not None:
            break
        wrapped = [chr(10).join(textwrap.wrap(str(lab), k)) or str(lab) for lab in labels]
        leg._cryosweep_src = (handles, wrapped, size0)
        _set_legend_layout(leg, 1, sizes[-1])
        bb = leg.get_window_extent(rend)
        if bb.width <= W - 2 * edge:
            choice = bb
    if choice is None:
        leg._cryosweep_src = (handles, labels, size0)
        leg._cryosweep_src0 = None
        _set_legend_layout(leg, max(1, math.ceil(n / LEGEND_MAX_ROWS)), size0)
        return False
    leg.set_visible(True)
    leg.set_bbox_to_anchor(None)
    leg.set_loc("lower center")
    import contextlib
    import warnings as _w
    _rec = []
    # K2 reads a collapse of the layout from its warning (the boxes go stale); K1 as before
    with (_w.catch_warnings(record=True) if guard_h0 is not None
          else contextlib.nullcontext()) as _cw:
        if guard_h0 is not None:
            _w.simplefilter("always")
            _rec = _cw
        _legend_rect(fig, None, below=(choice.height + 2 * edge) / H)
        relayout()

    def _anchor():
        boxes = [a.get_position() for a in _host_axes(fig)]
        xc = (min(b.x0 for b in boxes) + max(b.x1 for b in boxes)) / 2.0
        half = choice.width / 2.0 / W
        xc = min(max(xc, half + edge / W), 1.0 - half - edge / W)
        leg.set_bbox_to_anchor((xc, edge / H + getattr(fig, "_cryosweep_caption_strip", 0.0)),
                               transform=fig.transFigure)

    _anchor()
    if guard_h0 is not None:
        # K2: checked before anything else moves, and a marker key never moves a fit block
        # (a block below the axes, or one the shorter plot puts on data, is a no)
        collapsed = any("collapsed" in str(r.message) for r in _rec)
        if (not _below_key_guard(fig, leg, guard_h0, collapsed)
                or any(getattr(t, "_cryosweep_below", False) or _ann_on_ink(t) for t in anns)):
            leg._cryosweep_src = (handles, labels, size0)
            leg._cryosweep_src0 = None
            _set_legend_layout(leg, max(1, math.ceil(n / LEGEND_MAX_ROWS)), size0)
            leg.set_bbox_to_anchor(None)
            leg.set_loc("center right")
            _legend_rect(fig, None)
            relayout()
            return False
        leg._cryosweep_k1 = True
        return True
    reg = {id(t): (v, bl) for t, (v, bl) in getattr(fig, "_cryosweep_ann_fits", [])}
    for t in anns:
        v, bl = reg.get(id(t), ([t.get_text()], []))
        if getattr(t, "_cryosweep_below", False):
            _annotation_below_axes(t, v + bl, fig.canvas.get_renderer())
        elif _ann_on_ink(t) and not _refit_annotations_on_ink(fig, [t]):
            _annotation_below_axes(t, v + bl, fig.canvas.get_renderer())
    relayout()
    _anchor()
    leg._cryosweep_k1 = True
    return True


def _clear_of_reflines_and_insets(ax, leg):
    """Rule B corner test on top of `_legend_corner_hits` (which samples data/fit ink only):
    the key also keeps off reference lines (a Dulong-Petit level, a zero line) and off an
    inset WITH its tick labels and a margin round it (the labels hang outside the frame; a key
    there pushed the inset onto the data)."""
    fig = ax.get_figure()
    rend = fig.canvas.get_renderer()
    bb = leg.get_window_extent(rend)
    pad = _LEGEND_CLEARANCE_PT * fig.dpi / 72.0
    box = (bb.x0 - pad, bb.y0 - pad, bb.x1 + pad, bb.y1 + pad)

    def _hit(o):
        return not (o.x1 < box[0] or o.x0 > box[2] or o.y1 < box[1] or o.y0 > box[3])

    for a in fig.axes:
        if not a.get_visible():
            continue
        if a is not ax and a.get_label() == "inset":
            tb = a.get_tightbbox(rend)
            m = 3.0 * pad
            if tb is not None and not (tb.x1 + m < box[0] or tb.x0 - m > box[2]
                                       or tb.y1 + m < box[1] or tb.y0 - m > box[3]):
                return False
            continue
        for ln in a.lines:
            gid = str(ln.get_gid() or "")
            if ln.get_visible() and gid.startswith("refline") and _hit(ln.get_window_extent(rend)):
                return False
    return True


def _t4_colour_bar(ax, leg, handles, labels, relayout):
    """T4 (stage C): key a temperature family by a T colour bar in place of the legend `leg`
    (the curves coloured by T, the unlabelled fits black). True when the bar is drawn; False
    (and the legend restored) when the family is not a temperature family or the canvas is
    too small for the bar too."""
    fig = ax.get_figure()
    ctx = getattr(leg, "_cryosweep_ctx", None)
    if ctx is None:
        return False
    W, H = fig.bbox.width, fig.bbox.height
    one_frame = len({tuple(np.round(a.get_position().bounds, 4)) for a in _host_axes(fig)}) == 1
    srcs = [getattr(h, "_cryosweep_label_src", None) or lab for h, lab in zip(handles, labels)]
    tinfo = _ordered_info(srcs, ctx[1].field_unit, 2, channel_prefix=True)
    if not (tinfo is not None and tinfo["quantity"] == "T"
            and getattr(fig, "_cryosweep_cbar", None) is None and one_frame
            and not getattr(fig, "_cryosweep_legend_final", False)):
        return False
    leg.set_visible(False)
    _draw_legend(ax, ctx[0], ctx[1], ctx[2], handles=list(handles), ordered_min=2,
                 force_loc="outside", channel_prefix=True)
    cb = getattr(fig, "_cryosweep_cbar", None)
    relayout()
    r2 = fig.canvas.get_renderer()
    roomy = _t4_roomy(fig, r2)
    if cb is not None and roomy:
        if ax.get_legend() is leg:                # the bar keys every series: no small key
            leg.remove()
        fig._cryosweep_t4_cbar = True
        _t4_fits_black(fig, ctx[1])
        _look(fig, "T4")
        return True
    # a canvas too small for the colour bar too: no box
    if cb is not None:
        cb.remove()
        fig._cryosweep_cbar = None
    if ax.get_legend() is not None and ax.get_legend() is not leg:
        ax.get_legend().remove()
        ax.legend_ = leg
    leg.set_visible(True)
    return False

def _key_pointer(fig, style):
    """S7 (owner 2026-11-26, "short 'see CSV' pointer"): a key left out in the FINAL layout
    (not T-coloured, so no colour bar) is replaced by "key: see CSV" in the caption strip:
    below the axes, never on the data, mandatory at any width. Decided once, after the last
    legend refit, so an earlier pass that dropped the key and a later one that placed it
    never leave both."""
    if not any(ax.get_legend() is not None and getattr(ax.get_legend(), "_cryosweep_omitted",
                                                       None)
               and not ax.get_legend().get_visible() for ax in fig.axes):
        return
    _caption_clauses(fig, [(_CAP_KEY, ["key: see CSV"], True)])
    cap = figure_caption(fig)
    if cap is not None:
        rend = fig.canvas.get_renderer()
        before = cap._choose(rend, obstacles=False)[2]
        cap._variants, cap._keep_all = _compose_caption(fig._cryosweep_caption_clauses)
        cap._short = _shortest_clauses(fig._cryosweep_caption_clauses)
        cap.set_text(cap._variants[0])
        if cap._choose(rend, obstacles=False)[2] != before:
            # the pointer wrapped the caption onto a second line: lay the figure out again
            # now, so the geometry the figure returns with is the settled one (W2; twice:
            # the constrained layout settles a new caption height in two passes)
            fig.draw_without_rendering()
            fig.draw_without_rendering()
    else:
        _install_caption(fig, style)
    _look(fig, "T4")


def _refit_annotations_on_ink(fig, anns):
    """After a legend placement changed the plot's size: every fit block that now sits on
    data/fit ink is re-placed from its registered variants (strict corners only). True when
    none is left on ink. A block that was clear is not touched, so figures that were already
    fine stay byte-identical."""
    reg = {id(t): v for t, (v, _b) in getattr(fig, "_cryosweep_ann_fits", [])}
    ok = True
    for t in anns:
        if not _ann_on_ink(t):
            continue
        st = _annotation_state(t)
        placed = False
        for v in reg.get(id(t), []):
            t.set_text(v)
            if _place_annotation(t, strict=True) is not None and not _ann_on_ink(t):
                placed = True
                break
        if not placed:
            _restore_annotation(t, st)
            ok = False
    return ok


def _multi_kind_ordered(labels, field_unit):
    """A small ordered family drawn as two kinds (a twin's "5 kOe" and "1/χ 5 kOe"): its
    legend doubles every field, so it is keyed like a long family."""
    info = _ordered_info(labels, field_unit, 3)
    return info is not None and len({p for p, v in zip(info["prefixes"], info["values"])
                                     if v is not None}) > 1


def _colour_cycle_len(style):
    """How many categorical colours a family gets before two series share one."""
    if style is not None and getattr(style, "palette", None):
        return len(style.palette)
    return len(matplotlib.rcParams["axes.prop_cycle"].by_key().get("color", ["C0"]))


def _many_t_family(labels, style):
    """Rule A (fontfix 2026-11-29): a temperature family with MORE distinct temperatures than
    the categorical colour cycle -- a categorical legend would have to repeat a colour -- is
    keyed by the T colour bar (T4) at any font. The decision reads the series, not whether a
    legend happens to fit: a serif and a sans font at the same size draw the same key. Smaller
    temperature families keep today's placement (a legend where one fits)."""
    info = _ordered_info(labels, getattr(style, "field_unit", "Oe"), 2, channel_prefix=True)
    if info is None or info["quantity"] != "T":
        return False
    temps = {round(v, 6) for v in info["values"] if v is not None}
    return len(temps) > _colour_cycle_len(style)


def _legend_corner_hits(ax, leg):
    """Ink samples (data, fits) under an inside legend, plus a large count if it overlaps
    a text block or an inset."""
    fig = ax.get_figure()
    rend = fig.canvas.get_renderer()
    bb = leg.get_window_extent(rend)
    xy, r = _ink_samples_px(ax)
    hits = _ink_touches((bb.x0, bb.y0, bb.x1, bb.y1), xy, r,
                        _LEGEND_CLEARANCE_PT * fig.dpi / 72.0)
    ab = ax.get_window_extent(rend)
    if bb.x0 < ab.x0 or bb.x1 > ab.x1 or bb.y0 < ab.y0 or bb.y1 > ab.y1:
        hits += 10_000
    for t in ax.texts:
        if t.get_visible() and t.get_text() and bb.overlaps(t.get_window_extent(rend)):
            hits += 1000
    for a in fig.axes:
        if a is not ax and a.get_label() == "inset" and bb.overlaps(a.get_window_extent(rend)):
            hits += 1000
    return hits


def _free_of_decor(txt):
    """True when `txt` overlaps no plot, tick label, axis label or other text."""
    fig = txt.axes.get_figure()
    rend = fig.canvas.get_renderer()
    bb = txt.get_window_extent(rend)
    boxes = []
    for a in fig.axes:
        if not a.get_visible():
            continue
        boxes.append(a.get_window_extent(rend))
        arts = [a.xaxis.label, a.yaxis.label] + a.get_xticklabels() + a.get_yticklabels()
        arts += [t for t in a.texts if t is not txt]
        boxes += [t.get_window_extent(rend) for t in arts if t.get_visible() and t.get_text()]
    return not any(bb.overlaps(o) for o in boxes)


def _ann_on_ink(txt, max_hits=2):
    """True when a fit block sits on more than `max_hits` sampled points of data/fit ink."""
    ax = txt.axes
    fig = ax.get_figure()
    bb = txt.get_window_extent(fig.canvas.get_renderer())
    hits = 0
    for host in fig.axes:
        xy, r = _ink_samples_px(host)
        hits += _ink_touches((bb.x0, bb.y0, bb.x1, bb.y1), xy, r, 0.0)
    return hits > max_hits


def _apply_sweep_direction(fig):
    """↓ curves of an ordered family (same colour as their ↑ partner): an open triangle
    where they carry markers, a dashed line where they are drawn as a line."""
    for ln in getattr(fig, "_cryosweep_sweep_down", []):
        if ln.get_marker() not in (None, "None", "", " "):
            ln.set_marker("^")
        if ln.get_linestyle() not in ("None", "", " ", "none"):
            ln.set_linestyle("--")


def _legend_rect(fig, right, below=0.0):
    """Reserve the canvas right of figure-fraction `right` (None: none) and a strip of
    height `below` at the bottom for an outside legend. Only the legend's own share of the
    layout rect changes: the rest belongs to other placements (a fit block below the axes)."""
    eng = fig.get_layout_engine()
    l, b, w, h = tuple(eng.get().get("rect", (0, 0, 1, 1)))
    prev = getattr(fig, "_cryosweep_legend_below", 0.0)
    if prev and getattr(fig, "_cryosweep_legend_rect_set", None) != (l, b, w, h):
        prev = 0.0                                # another placement reset the rect since
    b, h = b - prev, h + prev                     # the rect without the legend's strip
    full = fig._cryosweep_rect_pre_legend[2]
    w = full if right is None else max(min(full, right - l), 0.05)
    # T1/L4: a legend below the plot sits ABOVE the figure caption (both at the bottom)
    cap = _caption_strip(fig, below > 0)
    below = below + cap if below > 0 else 0.0
    fig._cryosweep_legend_below = below
    new = (l, b + below, w, max(h - below, 0.05))
    fig._cryosweep_legend_rect_set = new
    eng.set(rect=new)


def _refit_outside_legends(fig, min_frac=AXES_MIN_FRAC_WIDE):
    """Re-run the outside-legend fit on the finished figure (later passes resized labels)."""
    fitted = False
    for a in fig.axes:
        leg = a.get_legend()
        if leg is not None and getattr(leg, "_cryosweep_fit", False):
            _fit_outside_legend(a, leg, min_frac)
            fitted = True
    return fitted


def _legend_on_canvas(leg, rend=None):
    fig = leg.get_figure(root=True) if hasattr(leg, "get_figure") else leg.figure
    bb, fb = leg.get_window_extent(rend), fig.bbox
    return (bb.x0 >= fb.x0 - 1 and bb.y0 >= fb.y0 - 1 and bb.x1 <= fb.x1 + 1
            and bb.y1 <= fb.y1 + 1)


def _right_decor_frac(ax_host):
    """Rightmost extent of every axis' y-axis decorations (tick labels + axis label), in
    ax_host axes-fraction x. Draws the canvas first so tick/label extents are realized.
    Never less than 1.0 (the axes' own right edge)."""
    fig = ax_host.get_figure()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax_host.transAxes.inverted()
    xmax = 1.0
    for ax in fig.axes:
        bb = ax.yaxis.get_tightbbox(renderer)
        if bb is not None:
            xmax = max(xmax, inv.transform((bb.x1, bb.y0))[0])
    return xmax

def _is_overlaid_composite(ax):
    """True when every axes in the figure shares this one's frame -- a twin/offset composite,
    where the decorations beyond the axes' right edge belong to the SAME plot and the anchor
    that clears them is a property of one frame. False for a panel grid: its siblings are
    separate plots, each carrying its own legend, and the layout must keep reserving room for
    every one of them."""
    box = ax.get_position().bounds
    return all(all(abs(u - v) < 1e-9 for u, v in zip(a.get_position().bounds, box))
               for a in ax.get_figure().axes)

def _freeze_offset_spines(fig):
    """Re-express every right spine pushed out by an axes FRACTION -- a composite's third
    y-axis -- as an outward offset in points, at the pixel position it currently holds.

    Such a spine is placed by measuring the neighbouring axis' decorations, which are text:
    fixed in points, not a proportion of the axes. Left as a fraction it scales with the
    axes, so a canvas resize multiplies the offset and the axis detaches from the plot with
    its ticks orphaned in whitespace. An outward offset is resize-invariant. Called only
    from the resize path, so figures that are never resized keep their geometry exactly."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    for axes in fig.axes:
        sp = axes.spines.get("right")
        pos = sp.get_position() if sp is not None else None
        if isinstance(pos, tuple) and pos[0] == "axes" and pos[1] > 1.0:
            offset_px = sp.get_window_extent(rend).x0 - axes.get_window_extent(rend).x1
            sp.set_position(("outward", offset_px / fig.dpi * 72.0))

def _new_fig(style):
    fig = Figure(figsize=(style.width_mm * _MM, style.height_mm * _MM),
                 dpi=style.dpi, layout="constrained")
    FigureCanvasAgg(fig)
    return fig

def _as_list(results):
    return results if isinstance(results, list) else [results]

def _cmap_colors(name, n, reverse):
    try:
        cmap = _cut_viridis(matplotlib.colormaps[name])     # V1C: no pale-yellow end
    except KeyError:
        return None                      # unknown name -> caller falls back to default cycle
    if reverse:
        cmap = cmap.reversed()
    return [cmap(0.5)] if n == 1 else [cmap(t) for t in np.linspace(0.0, 1.0, n)]

def _file_colours(overlay, n, style):
    """One concrete colour per file: explicit override > colormap sample > palette > default cycle.
    Contract: n == len(overlay) (the overlay branch zips results+overlay, so it always holds)."""
    cyc = matplotlib.rcParams["axes.prop_cycle"].by_key().get("color", ["C0"])
    cmap = _cmap_colors(style.colormap, n, style.colormap_reverse) if style.colormap else None
    out = []
    for i, of in enumerate(overlay):
        if of.colour is not None:
            out.append(of.colour)
        elif cmap is not None:
            out.append(cmap[i])
        elif style.palette:
            out.append(style.palette[i % len(style.palette)])
        else:
            out.append(cyc[i % len(cyc)])
    return out

def _errorbar_series(ax, s, kw):
    """Draw a Series that carries per-point error bars.
    Solid points (open_mask[i] False or open_mask absent) are drawn first and lock
    the color.  Hollow points (open_mask[i] True) are drawn in the SAME color with
    markerfacecolor='none' and without a duplicate legend label.
    The existing ax.plot path is NOT used; kw is only consulted for color/label."""
    x = np.asarray(s.x, float)
    y = np.asarray(s.y, float)
    ye = np.asarray(s.yerr, float)
    ebkw = {k: v for k, v in kw.items() if k in ("color", "label")}
    ebkw.update(fmt="o", capsize=3, linestyle="none")
    mask = np.asarray(s.open_mask, bool) if s.open_mask is not None else np.zeros(x.size, bool)
    color = ebkw.get("color")
    has_solid = (~mask).any()
    if has_solid:
        cont = ax.errorbar(x[~mask], y[~mask], yerr=ye[~mask], **ebkw)
        if color is None:                       # lock cycled colour so hollow points match
            color = cont.lines[0].get_color()
    if mask.any():                              # flagged / non-identifiable -> hollow, same colour
        ekw = dict(ebkw)
        if has_solid:
            ekw.pop("label", None)              # solid call already owns the legend entry
        # if all points are masked (no solid), keep label so series appears in the legend once
        ekw["markerfacecolor"] = "none"
        ekw["color"] = color
        hollow = ax.errorbar(x[mask], y[mask], yerr=ye[mask], **ekw)
        # the fill IS the flag: a global marker_fill must not erase it (O6i G3)
        from cryosweep_core.plotting.roles import mark_fill_meaning
        mark_fill_meaning(hollow.lines[0])
        if has_solid:
            mark_fill_meaning(cont.lines[0])


def _connect_sort(x, y):
    """Order (x, y) by x for a connected line. If x carries NaN break markers (VSM ramp-split
    concatenates same-(field,direction) blocks and inserts a NaN between them, per catalog.py),
    sort WITHIN each finite segment but preserve one NaN separator between segments so the line
    breaks at the data gap instead of bridging it. Plain argsort would sink the NaN to the end.
    No NaN in x -> plain argsort (byte-identical to prior behaviour for every existing kind)."""
    finite = np.isfinite(x)
    if finite.all():
        order = np.argsort(x)
        return x[order], y[order]
    out_x, out_y = [], []
    i, n, first = 0, len(x), True
    while i < n:
        if not finite[i]:
            i += 1
            continue
        j = i
        while j < n and finite[j]:
            j += 1
        o = np.argsort(x[i:j])
        if not first:
            out_x.append(np.nan); out_y.append(np.nan)
        out_x.extend(x[i:j][o].tolist()); out_y.extend(y[i:j][o].tolist())
        first = False
        i = j
    return np.asarray(out_x, float), np.asarray(out_y, float)


_BRIDGE_GROUP_RE = re.compile(r"^Bridge (\d+)$")


def _series_channel(r, s, kind):
    """The bridge channel a plotted series belongs to (figure request 2a), or None: resistivity series
    carry it in their group ("Bridge n"), every Hall series is the result's Hall channel."""
    probe = getattr(kind, "probe", None)
    if probe == "resistivity":
        m = _BRIDGE_GROUP_RE.match(str(getattr(s, "group", "") or ""))
        return int(m.group(1)) if m else None
    if probe in ("hall", "hall_tdep"):
        ch = (getattr(r, "data", None) or {}).get("hall_channel")
        return ch if isinstance(ch, int) else None
    return None


def _display_label(label, ch, style):
    """A legend label with the user's channel label (GlobalStyle.channel_labels) in place of
    the "Ch{n} " prefix, or in front of an unprefixed label. Unchanged when no label is set
    for `ch` -- every default figure stays as it was. Display only."""
    labels = getattr(style, "channel_labels", None) or {}
    if ch is None or ch not in labels:
        return label
    _acted.mark("style.channel_labels")      # D4
    pre = f"Ch{ch} "
    rest = label[len(pre):] if label.startswith(pre) else label
    return f"{labels[ch]} {rest}"


def _hall_heading_name(plotted, kind, style):
    """The user's label for the one channel a Hall figure shows, or None."""
    if getattr(kind, "probe", None) not in ("hall", "hall_tdep"):
        return None
    chans = {_series_channel(r, s, kind) for r, s in plotted}
    labels = getattr(style, "channel_labels", None) or {}
    if len(chans) != 1:
        return None
    ch = next(iter(chans))
    return labels.get(ch) if ch is not None else None


def _hall_legend_heading(ax, plotted, kind, style):
    """Figure request 2a: a Hall figure names its channel ONCE, as an empty first legend entry (no
    marker, no line), instead of prefixing every temperature. Nothing without a label."""
    name = _hall_heading_name(plotted, kind, style)
    if name:
        # an explicit colour: the heading must not take a slot of the series colour cycle
        ax.plot([], [], ls="none", marker="None", color="0.2", label=name,
                gid=LEGEND_HEADING_GID)


def _plot_data(ax, results, kind, spec, style, overlay=None, skip_roles=()):
    """Plot the selected data series (markers only). Raises ValueError if nothing selected.
    Series whose role is in `skip_roles` are never drawn here (a renderer that draws its fit
    curves itself passes ("fit",))."""
    if overlay is None:
        plotted = []
        for r in results:
            for s in select_series(kind.series(r, field_unit=style.field_unit), spec):
                if s.role in skip_roles:
                    continue
                plotted.append((r, s))
        if not plotted:
            raise NothingToPlot(f"no series selected for kind {kind.key}")
        n = len(plotted)
        # MR parts (resolved mr_parts "even+raw"): the parts of one loop share one colour
        pgroups = [getattr(s, "part_of", None) for _, s in plotted]
        pidx = None
        if all(pgroups) and len(set(pgroups)) < n:
            uniq = list(dict.fromkeys(pgroups))
            pidx = [uniq.index(g) for g in pgroups]
            n_col = len(uniq)
        else:
            n_col = n
        cmap_colors = _cmap_colors(style.colormap, n_col, style.colormap_reverse) if style.colormap else None
        connect = eff_connect(style, spec) \
            and kind.key in _CONNECT_KINDS
        # PQ-3 Task 4: VSM ramp split. Only when a selected series carries a `linestyle`
        # (set exclusively by the VSM ramp-split builders) do we colour-by-group + apply the
        # per-series linestyle. Every existing kind leaves linestyle None -> byte-identical.
        ramp_mode = any(getattr(s, "linestyle", None) for _, s in plotted)
        ramp_gcolor = None
        if ramp_mode:
            _rgroups = []
            for _, s in plotted:
                if s.group not in _rgroups:
                    _rgroups.append(s.group)
            ramp_gcolor = _group_color_map(_rgroups, style)
        _hall_legend_heading(ax, plotted, kind, style)
        # an ordered family (>~12 temperatures / fields): colour by value, keyed by a colourbar
        labels = [series_label(r, s) + (s.label_suffix if getattr(s, "label_suffix", "")
                                        and spec.direction_arrows else "") for r, s in plotted]
        ordered = None if ramp_mode else _ordered_colour_map(labels, style)
        for i, (r, s) in enumerate(plotted):
            x, y = np.asarray(s.x, float), np.asarray(s.y, float)
            if connect and x.size:
                x, y = _connect_sort(x, y)
            label = series_label(r, s)
            if getattr(s, "label_suffix", "") and spec.direction_arrows:
                label = label + s.label_suffix
            ch = _series_channel(r, s, kind)
            # resistivity: the label names its bridge; a Hall figure is one channel, named
            # once by a legend heading (below) instead of on every entry
            shown = _display_label(label, ch, style) if kind.probe == "resistivity" else label
            kw = dict(marker=style.marker, ls=("-" if connect else "none"),
                      ms=eff_marker_size(style), label=shown)
            if getattr(s, "marker", None) is not None and spec.channel_markers:
                kw["marker"] = s.marker
            if s.role == "two_point":
                # KNOWN-ISSUES #2: a fallback estimator (hall_tdep's 0-field+1 series) must
                # be visually SECONDARY to the trusted one — hollow markers + dashed
                # connector — or the offset between the two families reads as a step in the
                # physics. Role-driven, so only the catalog's explicitly-tagged fallback
                # series change; every other kind is byte-identical.
                kw["markerfacecolor"] = "none"
                if connect:
                    kw["ls"] = "--"
                elif getattr(s, "linestyle", None):     # MR raw fallback (R9 round 6): the
                    kw["ls"] = s.linestyle              # dashed connector is its marking
                    kw["lw"] = style.line_width
            if connect:
                kw["lw"] = style.line_width
            if ramp_mode:
                kw["color"] = ramp_gcolor[s.group]              # shared colour per quantity
                if connect:
                    kw["ls"] = getattr(s, "linestyle", None) or "-"
            elif ordered is not None and label in ordered:
                kw["color"] = ordered[label]
            elif n == 1 and style.color:
                kw["color"] = style.color
            elif cmap_colors is not None:
                kw["color"] = cmap_colors[i if pidx is None else pidx[i]]
            elif style.palette:
                ci = i if pidx is None else pidx[i]
                kw["color"] = style.palette[ci % len(style.palette)]
            elif pidx is not None:
                cyc = matplotlib.rcParams["axes.prop_cycle"].by_key().get("color", ["C0"])
                kw["color"] = cyc[pidx[i] % len(cyc)]
            # a hollow MR raw part keeps its colour on the edge (a black edge would hide it)
            if style.edge_color is not None and not (
                    s.role == "two_point" and getattr(s, "part", None) == "raw"):
                kw["markeredgecolor"] = style.edge_color
            if style.edge_width is not None:
                kw["markeredgewidth"] = style.edge_width
            if getattr(s, "yerr", None) is not None:
                _errorbar_series(ax, s, kw)
            else:
                ln, = ax.plot(x, y, **kw)
                ln._cryosweep_channel = ch      # figure request 2a: the bridge, whatever the label says
                _tag_family(ln, label)          # the ordered recolouring finds it by this
                if shown != label:
                    ln._cryosweep_label_src = label   # the ordered-family parse reads this
                if s.role == "two_point":       # hollow = fallback estimator (O6i G3)
                    from cryosweep_core.plotting.roles import mark_fill_meaning
                    mark_fill_meaning(ln)
        return plotted
    # ---- overlay branch: file-qualified select, colour-by-file, within-file markers ----
    want = None if spec.curves is None else set(spec.curves)
    file_colours = _file_colours(overlay, len(results), style)
    markers = (style.marker, "s", "^", "D", "v", "P", "X")
    plotted = []
    for fi, (r, of) in enumerate(zip(results, overlay)):
        j = 0
        for s in kind.series(r, field_unit=style.field_unit):
            if s.role in skip_roles:
                continue
            eff = f"{of.file_id}::{s.key}"
            if (want is None and s.default_on) or (want is not None and eff in want):
                s_label = s.label + (s.label_suffix if (getattr(s, "label_suffix", "")
                                                        and spec.direction_arrows) else "")
                kw = dict(marker=markers[j % len(markers)], ls="none", ms=eff_marker_size(style),
                          color=file_colours[fi],
                          label=compare_label(of.label, s_label, [o.label for o in overlay]))
                if style.edge_color is not None:
                    kw["markeredgecolor"] = style.edge_color
                if style.edge_width is not None:
                    kw["markeredgewidth"] = style.edge_width
                ax.plot(s.x, s.y, **kw)
                plotted.append((r, s)); j += 1
    if not plotted:
        raise NothingToPlot(f"no series selected for kind {kind.key}")
    return plotted

def _group_color_map(groups, style):
    """One colour per group (e.g. temperature): explicit style.color wins only for a single
    group (lets a single-T/single-group figure honour GlobalStyle.color); otherwise colormap
    > palette > default cycle, matched by position to `groups`. Extracted from
    _plot_data_grouped so panelled renderers (PQ-2 Task 2 hall_tdep_stages) can share one
    group->colour map across multiple axes on the same figure."""
    ng = len(groups)
    ordered = _ordered_colour_map([str(g) for g in groups], style)
    if ordered is not None and len(ordered) == ng:
        return {g: ordered[str(g)] for g in groups}       # by value, keyed by a colourbar
    if ng == 1 and style.color:
        gcolors = [style.color]
    else:
        cmap_colors = _cmap_colors(style.colormap, ng, style.colormap_reverse) if style.colormap else None
        if cmap_colors is not None:
            gcolors = cmap_colors
        elif style.palette:
            gcolors = [style.palette[i % len(style.palette)] for i in range(ng)]
        else:
            cyc = matplotlib.rcParams["axes.prop_cycle"].by_key().get("color", ["C0"])
            gcolors = [cyc[i % len(cyc)] for i in range(ng)]
    return {g: gcolors[i] for i, g in enumerate(groups)}


def _plot_data_grouped(ax, results, kind, spec, style, role_colors=None):
    """Colour-by-group rendering for group_colored kinds (non-overlay only). One colour per
    group (e.g. temperature), one marker per within-group role; legend = one proxy per group
    + a per-role key. Returns (plotted, handles). Raises ValueError if nothing selected.

    role_colors: optional {role: colour} override, applied only when exactly one group is
    plotted (e.g. a single temperature) — lets a renderer force a classic role-based
    colouring (blue/red branches) for the single-T case while multi-T keeps colour-by-group.
    Kind-agnostic: no-op unless a caller passes it and ng == 1."""
    plotted = []
    for r in results:
        for s in select_series(kind.series(r, field_unit=style.field_unit), spec):
            plotted.append((r, s))
    if not plotted:
        raise NothingToPlot(f"no series selected for kind {kind.key}")
    # ordered distinct groups + roles (first-appearance order; catalog emits T-sorted)
    groups, roles = [], []
    for _, s in plotted:
        if s.group not in groups:
            groups.append(s.group)
        if s.role is not None and s.role not in roles:
            roles.append(s.role)
    ng = len(groups)
    gcolor = _group_color_map(groups, style)
    use_role_colors = role_colors is not None and ng == 1
    marker_chars = (style.marker, "s", "^", "D", "v", "P", "X")
    rmarker = {rl: marker_chars[i % len(marker_chars)] for i, rl in enumerate(roles)}
    def _color_for(s):
        if use_role_colors and s.role in role_colors:
            return role_colors[s.role]
        return gcolor[s.group]
    for r, s in plotted:
        if s.role == "fit":
            # fit curves are dense computed lines, not markers -> draw connected, no marker
            kw = dict(marker="none", ls=(style.fit_linestyle or "-"),
                      lw=style.line_width, color=_color_for(s), label="_nolegend_")
            _tag_family(_mark_fit(ax.plot(s.x, s.y, **kw)[0]), s.group)   # figure request 1a
            continue
        kw = dict(marker=rmarker.get(s.role, style.marker), ls="none",
                  ms=eff_marker_size(style), color=_color_for(s), label="_nolegend_")
        if style.edge_color is not None:
            kw["markeredgecolor"] = style.edge_color
        if style.edge_width is not None:
            kw["markeredgewidth"] = style.edge_width
        if getattr(s, "yerr", None) is not None:
            _errorbar_series(ax, s, kw)
        else:
            _tag_family(ax.plot(s.x, s.y, **kw)[0], s.group)
    handles = [Line2D([], [], ls="none", marker="o", color=gcolor[g], label=g) for g in groups]
    # figure request 2a: a Hall figure names its channel once, as an empty first legend entry
    name = _hall_heading_name(plotted, kind, style)
    if name:
        handles.insert(0, Line2D([], [], ls="none", marker="None", label=name))
    if use_role_colors:
        handles += [Line2D([], [], ls="none", marker=rmarker[rl],
                            color=role_colors.get(rl, "0.35"), label=rl) for rl in roles]
    else:
        handles += [Line2D([], [], ls="none", marker=rmarker[rl], color="0.35", label=rl) for rl in roles]
    return plotted, handles


_ROBUST_NOOP_EPS = 0.05    # only narrow when robust hi < data_max·(1-eps) (or lo > data_min·(1+eps))
_ROBUST_PAD = 0.05         # fractional padding added around the robust [lo, hi] view range
# Garbage-line discriminator on robust SPANS (hi - lo). Span, NOT center/disjointness:
# garbage Hall noise is typically SYMMETRIC ABOUT ZERO, so its robust range always overlaps
# a zero-centered pooled bulk — a disjointness prong can never fire on it. And NOT a plain
# span-vs-median cut either: a legit multi-field M(T) family mixes flat low-field curves
# (span ~2e-4) with swinging high-field ones (span ~0.9, ~1000× the median) — real VSM_N
# example. What separates the populations is the SHAPE of the sorted-span sequence: a legit
# same-quantity family forms a quasi-continuous ladder whose CONSECUTIVE members are within
# ≲2 decades of each other (VSM_N max gap ~60×, MPMS 500 Oe→40000 Oe ~85×), while a garbage
# channel (non-Hall segment folded into an antisymmetrized R_xy view, instrument sentinels)
# sits ISOLATED, orders beyond the whole ladder (real Resistivity_example ch1 300 K line:
# ~3400× above its nearest neighbour, ~8000× the median). So: cut at the first consecutive
# sorted-span gap ≥ K whose upper side is also > K× the median span, and drop everything
# above it. K=100 (~2 decades) sits in the empty gap between the two populations.
_ROBUST_UNION_SPAN_K = 100.0

DEGENERATE_REL_SPAN = 1e-12
# Review F4 (O7f2): a near-constant quantity must LOOK constant. Below this relative span a
# linear view is widened to +/- NEAR_CONST_REL_SPAN of its magnitude, and a log view to one
# decade around the data. Measured on the shipped Hall example: mobility rel-span 5e-5
# ('0.249996 ... 0.250006', six 8-digit ticks), R_H 3e-5, n 5e-5 (log ticks
# '2.49664x10^25'). Real spreads sit at >= 1e-1 (see `_pad_degenerate_axis`), so 1e-3 leaves
# every genuinely varying axis alone; a variation below it still shows, at its true size,
# inside a view whose ticks a reader can read.
NEAR_CONST_REL_SPAN = 1e-3


def _pad_near_constant_axis(ax, which="y"):
    """F4: widen a near-constant (not just machine-constant) view; readable ticks after.

    Linear: rel-span < NEAR_CONST_REL_SPAN -> mid +/- NEAR_CONST_REL_SPAN*|mag|, at most 5
    ticks. Log: hi/lo - 1 < NEAR_CONST_REL_SPAN -> one decade centred (geometrically) on the
    data, so the log formatter labels decades instead of 6-digit mantissas. The data is not
    touched -- only the view. Returns True when it widened the view."""
    axis = ax.yaxis if which == "y" else ax.xaxis
    getter, setter = ((ax.get_ylim, ax.set_ylim) if which == "y" else (ax.get_xlim, ax.set_xlim))
    lo, hi = sorted(getter())
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return False
    scale = ax.get_yscale() if which == "y" else ax.get_xscale()
    if scale == "linear":
        mag = max(abs(lo), abs(hi), 1e-300)
        if (hi - lo) / mag >= NEAR_CONST_REL_SPAN:
            return False
        mid = 0.5 * (lo + hi)
        setter(mid - NEAR_CONST_REL_SPAN * mag, mid + NEAR_CONST_REL_SPAN * mag)
        axis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        return True
    if scale == "log":
        if lo <= 0 or (hi / lo - 1.0) >= NEAR_CONST_REL_SPAN:
            return False
        # Whole decades around the data, so both ends carry a labelled 10^k tick (a centred
        # decade showed one lone '10^25' label -- looked at). Bounds come from lo and hi
        # themselves, NOT a mean: data straddling an exact 10^k (1e25*(1 +- 1e-4)) take the
        # two decades either side, else a third of the points fell outside (verify O7f2).
        # A bound that lands exactly on the data (lo or hi IS a power of ten) moves out one
        # decade, so the outermost marker is never cut in half by the frame.
        dlo = 10.0 ** np.floor(np.log10(lo))
        dhi = 10.0 ** np.ceil(np.log10(hi))
        if dlo >= lo:
            dlo /= 10.0
        if dhi <= hi:
            dhi *= 10.0
        setter(dlo, dhi)
        return True
    return False


def _readable_linear_axes(fig):
    """F4 catch-all, run once per figure at the end of `render_kind`: every axis of every
    axes (host, twin, offset, inset) gets the near-constant floor -- the hand-rolled Hall
    finishers do not all come through `_finish` -- and no ScalarFormatter keeps an ADDITIVE
    offset header ('1e-5+2.5e-1'). A pure multiplier ('x10^-7') is untouched: that is a
    scale, not an offset, and it is how small-magnitude axes stay short."""
    for ax in fig.axes:
        for which in ("x", "y"):
            _pad_near_constant_axis(ax, which)
            axis = ax.yaxis if which == "y" else ax.xaxis
            fmt = axis.get_major_formatter()
            if isinstance(fmt, ScalarFormatter):
                fmt.set_useOffset(False)


def _pad_degenerate_axis(ax, which="y", rel_floor=DEGENERATE_REL_SPAN):
    """Give an axis a usable span when its data is constant to machine precision.

    Without this the axis spans ~nothing, AutoLocator places ticks separated by float
    noise and ScalarFormatter prints them at full 17-significant-digit precision -- e.g.
    the R_H axis on hall_tdep_summary / hall_tdep_rh_n_twin (rel-span 3.31e-15) rendered
    a tick reading '-3.0000000000000004'. The data really is constant there, so no
    information is lost by giving the axis a readable scale.

    NOT a global tick-formatter override: that would risk every figure to fix two, and
    the formatter is not the cause. No-op on healthy axes (measured: 2 of 41 entries
    are degenerate; every other axis sits at rel-span >= 1e-1). matplotlib's own
    `nonsingular` does not help -- it expands only below ~1e-15 relative, and these sit
    just above that tolerance.
    """
    getter, setter = ((ax.get_ylim, ax.set_ylim) if which == "y" else (ax.get_xlim, ax.set_xlim))
    lo, hi = sorted(getter())
    mag = max(abs(lo), abs(hi), 1e-300)
    if (hi - lo) / mag >= rel_floor:
        return
    pad = abs(mag) * 1e-3
    mid = 0.5 * (lo + hi)
    setter(mid - pad, mid + pad)


def _apply_robust_view(ax, spec, style):
    """Robust y-view, then a degenerate-span guard.

    The guard lives here rather than in `_finish` because the hall tdep renderers
    (`render_hall_tdep_summary`, `_render_hall_rh_n_twin`) hand-roll their finish
    sequence and never call `_finish` on the non-overlay path -- but every one of them
    does come through here. It runs on all exit paths, including the early returns.
    """
    _apply_robust_view_core(ax, spec, style)
    if ax.get_yscale() == "linear":
        _pad_degenerate_axis(ax, "y")
    _pad_near_constant_axis(ax, "y")      # F4: before the legend is placed on this view


def _apply_robust_view_core(ax, spec, style):
    """Default-on robust y-view. Genuine no-op on clean data: only sets ylim when a heavy tail
    is actually present. Bypassed on log-y, explicit spec ymin/ymax."""
    use = spec.robust_view if spec.robust_view is not None else style.robust_view
    if not use:
        return
    if ax.get_yscale() != "linear":
        return
    if spec.ymin is not None or spec.ymax is not None:
        return
    # Union of PER-LINE robust ranges: a multi-magnitude family (e.g. 500 Oe vs 40000 Oe
    # M(T)) must show every series' bulk. Pooling all y before robust_range let the low-
    # magnitude majority set an envelope that hid/clipped the high-magnitude series. Each
    # line contributes its own median±k·MAD envelope; the view is their union so every
    # series' bulk is inside it. Single series -> union of one -> byte-identical to before.
    # Fit overlays (gid=="fit") are already envelope-clipped to their series' data and must
    # not steer the view; reference lines carry transform-space coords -> both excluded.
    per_line = []
    for ln in ax.lines:
        if ln.get_gid() in NON_DATA_GIDS:
            continue
        a = np.asarray(ln.get_ydata(), float)
        a = a[np.isfinite(a)]
        if a.size:
            per_line.append(a)
    if not per_line:
        return
    ranges = []
    for a in per_line:
        lo_i, hi_i = robust_range(a, k=style.robust_k)
        if np.isfinite(lo_i) and np.isfinite(hi_i) and hi_i > lo_i:
            ranges.append((lo_i, hi_i))
        else:                                    # degenerate line: keep its full extent visible
            ranges.append((float(a.min()), float(a.max())))
    # Garbage-line discriminator (only meaningful with a family of ≥3 lines, so a stable
    # median line-span exists and "outlier vs family" is well-defined). With <3 lines the
    # union is taken as-is, so single-series stays a byte-identical union-of-one.
    keep = list(range(len(per_line)))
    if len(per_line) >= 3:
        spans = [hi_i - lo_i for lo_i, hi_i in ranges]
        med_span = float(np.median(spans))
        if med_span > 0:
            s_sorted = sorted(spans)
            cut = None                           # smallest span considered garbage
            for lower, upper in zip(s_sorted, s_sorted[1:]):
                if (upper > _ROBUST_UNION_SPAN_K * med_span
                        and lower > 0 and upper / lower >= _ROBUST_UNION_SPAN_K):
                    cut = upper
                    break
            if cut is not None:
                kept = [i for i, s in enumerate(spans) if s < cut]
                if kept:                         # never exclude every line
                    keep = kept
    # The union [lo, hi] comes from the KEPT lines; the tail/no-op test below runs against
    # ALL displayed data (excluded garbage included): an excluded line still drives matplotlib
    # autoscale, so once anything was excluded the view must be set, never left to autoscale.
    ranges = [ranges[i] for i in keep]
    ys = np.concatenate(per_line)
    if ys.size < 8:
        return
    lo = min(r[0] for r in ranges); hi = max(r[1] for r in ranges)
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        return
    dmin, dmax = float(ys.min()), float(ys.max())
    data_span = dmax - dmin
    if data_span <= 0:
        return
    # narrow only when the robust range is materially tighter than the data on either end.
    # span-relative (not a signed multiplicative factor) so it is correct for negative data too.
    tail_hi = (dmax - hi) > _ROBUST_NOOP_EPS * data_span
    tail_lo = (lo - dmin) > _ROBUST_NOOP_EPS * data_span
    if not (tail_hi or tail_lo):
        return
    # A robust view only narrows: an envelope reaching past the data on the side WITHOUT a
    # tail is empty axis (figure review: a noisy flat line's median+k*MAD put the top ~40 %
    # above every point on the SC example). Clamp to the data there, then pad as before.
    lo, hi = max(lo, dmin), min(hi, dmax)
    if hi <= lo:
        return
    view_span = hi - lo
    ax.set_ylim(bottom=lo - _ROBUST_PAD * view_span, top=hi + _ROBUST_PAD * view_span)


_TOP_HEADROOM_FRAC = 0.08   # matplotlib's 5% margin + roughly a marker radius


def _ensure_top_headroom(ax, frac=_TOP_HEADROOM_FRAC, max_uncover=0.25):
    """Guarantee clear space between the topmost drawn point and the axes frame
    (KNOWN-ISSUES #6). matplotlib's 5% margin is measured to the data COORDINATE, so at the
    shipped 7 pt markers the glyph itself eats most of it and a peak or plateau visually
    touches the frame (measured: 4.55% on the κ panel, −0.5% — actual clipping — on the χ″
    panel). Raises the top so the max finite y of the gid-None data lines sits ≥ `frac` of
    the span below the frame. `max_uncover` bounds how far a robust-view clip may be
    re-opened: when the robust view cut a genuine far outlier the shortfall is large and the
    view is left alone — this is a headroom trim, not a robust-view override. No-op when the
    headroom is already there, on empty axes, and under an explicit spec ymax (which
    callers guard via _apply_robust_view's own spec check before invoking)."""
    ys = [np.asarray(ln.get_ydata(), float) for ln in ax.lines if ln.get_gid() is None]
    ys = np.concatenate(ys) if ys else np.array([])
    ys = ys[np.isfinite(ys)]
    if ys.size == 0:
        return
    lo, hi = ax.get_ylim()
    span = hi - lo
    if not np.isfinite(span) or span <= 0:
        return
    dmax = float(ys.max())
    if (dmax - hi) > max_uncover * span:        # a robust-view exclusion, not tight headroom
        return
    frac = max(frac, _glyph_headroom_frac(ax))
    if (hi - dmax) >= frac * span:
        return
    # solve for the top that leaves `frac` of the NEW span clear: (top-dmax)/(top-lo) = frac
    ax.set_ylim(top=(dmax - frac * lo) / (1.0 - frac))


def _widen_margin_for_glyphs(ax, spec):
    """Make matplotlib's own y-margin large enough to contain the marker GLYPH.

    KNOWN-ISSUES #6 was fixed on the two panels it was reported against (the TTO kappa panel
    and the ACMS chi panels) and nowhere else, so every other kind still drew its topmost
    glyph into the frame. The cause is generic: matplotlib's 5% margin is measured to the
    data COORDINATE, and the glyph drawn at that coordinate is a PHYSICAL size in points, so
    whether it fits depends on the canvas. Measured on the Hall R_H(T) panel at 7 pt markers,
    before this existed -- clear space between the topmost glyph and the frame:

        90 x 70 mm  ->  +10.2 px      60 x 45 mm  ->  -2.4 px      40 x 30 mm  ->  -10.5 px

    The GUI draws its grid panels small, which is why it shows there and not in an export.

    A MARGIN rather than a limit, deliberately. `set_ylim` latches the axis
    (`autoscaley_on` -> False), and two documented contracts pull against each other under
    that: `robust_view=False` must set no limit at all, while the robust view must be a no-op
    on clean data (True and False agreeing). `set_ymargin` + `autoscale_view` expands the view
    and leaves the axis unlatched, which satisfies both -- and it is the right concept, since
    the defect is precisely that the existing margin is too small for the glyph.

    Symmetric by construction, so the LOWEST glyph gains the same allowance; that clipping is
    the same defect and had never been reported. No-op once anything has set explicit limits
    (an explicit spec range, or the robust view's own narrowing) -- there `_ensure_top_headroom`
    remains the right mechanism, and it keeps its `max_uncover` guard against re-opening a
    deliberate outlier exclusion."""
    if spec.ymin is not None or spec.ymax is not None:
        return
    if not ax.get_autoscaley_on():               # something set limits deliberately; leave them
        return
    # Measure, widen, re-measure: widening the margin re-flows constrained layout, which
    # changes the very axes height the requirement was computed from (measured: 337 px at
    # measure time, 267 px after, on a 60x45 mm canvas -- enough to leave the glyph clipped
    # after a single pass). Same idiom as the note's width-fit loop below. Converges in two
    # or three passes; the bound is there so a pathological layout cannot spin.
    for _ in range(4):
        q = _glyph_headroom_frac(ax)             # glyph radius as a share of the AXES height
        if q <= 0.0:
            return
        # `set_ymargin(f)` adds f*data_span at BOTH ends, so the visible gap is only
        # f/(1+2f) of the resulting view. Solve that for the f which actually delivers `q`.
        need = min(q / (1.0 - 2.0 * q) if q < 0.4 else 0.25, 0.25)
        if need <= ax.get_ymargin() + 1e-4:      # already wide enough
            return
        ax.set_ymargin(need)
        ax.autoscale_view(scalex=False)


def _glyph_headroom_frac(ax):
    """The share of the span a marker GLYPH occupies on THIS canvas.

    `_TOP_HEADROOM_FRAC` is a fixed share of the data span, but the thing it stands in for --
    "matplotlib's 5% margin plus roughly a marker radius" -- is a physical size in points. A
    share that clears a 7 pt glyph on the shipped 90x70 mm canvas does not clear it on a
    smaller one, and the GUI draws its grid panels small. Measured on the Hall R_H(T) panel
    at 7 pt markers before this existed: +10.2 px of clear space at 90x70 mm, **-2.4 px at
    60x45 mm and -10.5 px at 40x30 mm** -- i.e. the topmost glyph crossed the frame, and
    whether it did depended only on the canvas size. Returns 0.0 when the axes cannot be
    measured, which degrades to the old fixed fraction rather than to an exception."""
    # Deliberately does NOT force a draw. By the time this runs the figure has already been
    # laid out (`_finish` draws once to measure the legend), so the cached renderer gives the
    # real axes box -- and constrained layout does not converge exactly, so an EXTRA
    # `draw_without_rendering()` here perturbs anti-aliasing: measured 7 pixels of 879101 at
    # 1/255 on one VSM golden, i.e. it would have churned a byte-identity oracle for a
    # difference no one can see. Measure what is there; do not re-lay-out to measure it.
    try:
        fig = ax.get_figure()
        height_px = ax.get_window_extent(fig.canvas.get_renderer()).height
    except Exception:                            # un-realizable canvas: keep the fixed fraction
        return 0.0
    if not np.isfinite(height_px) or height_px <= 0:
        return 0.0
    sizes = [ln.get_markersize() for ln in ax.lines
             if ln.get_gid() is None and ln.get_marker() not in (None, "None", "")]
    if not sizes:
        return 0.0
    radius_px = max(sizes) / 72.0 * fig.dpi / 2.0
    return float(min((radius_px + 1.0) / height_px, 0.25))   # never demand a quarter of the view


def _axis_maxabs(lines, which):
    """Return max |value| in x or y data of all lines, excluding 'refline' gids."""
    vals = []
    for ln in lines:
        if ln.get_gid() == "refline":      # reference lines carry transform-space coords; exclude
            continue
        d = ln.get_xdata() if which == "x" else ln.get_ydata()
        a = np.abs(np.asarray(d, float))
        vals.append(a[np.isfinite(a)])
    if not vals:
        return 0.0
    a = np.concatenate(vals)
    return float(a.max()) if a.size else 0.0


def _apply_thousands(ax):
    """Comma-group ticks only on a linear axis whose data max|value| >= 1000; else no-op."""
    fmt = FuncFormatter(lambda v, pos: f"{v:,.0f}")
    if ax.get_xscale() == "linear" and _axis_maxabs(ax.lines, "x") >= 1000:
        ax.xaxis.set_major_formatter(fmt)
    if ax.get_yscale() == "linear" and _axis_maxabs(ax.lines, "y") >= 1000:
        ax.yaxis.set_major_formatter(fmt)


def _apply_frame(ax, style, spec):
    """Journal frame: spines (width), inward major+minor ticks on all 4 sides, grid toggle."""
    if style.spine_width is not None:
        for sp in ax.spines.values():
            sp.set_linewidth(style.spine_width)
    if style.minor_ticks:
        ax.minorticks_on()
    ax.tick_params(which="both", direction=style.tick_direction,
                   top=style.ticks_top, right=style.ticks_right)
    grid_on = spec.grid if spec.grid is not None else style.grid
    if grid_on:
        ax.grid(True, linestyle=style.grid_style, alpha=style.grid_alpha)
    else:
        ax.grid(False)
    if style.thousands_sep:
        _apply_thousands(ax)


def _draw_reference_lines(ax, spec):
    for rl in (spec.reference_lines or []):
        if rl.axis == "h":
            ax.axhline(rl.value, color=rl.color, linestyle=rl.linestyle,
                       linewidth=rl.linewidth, gid="refline")
            if rl.label:
                ax.text(0.02, rl.value, rl.label, transform=ax.get_yaxis_transform(),
                        va="bottom", ha="left", fontsize="small", gid="refline-label:h")
        else:
            ax.axvline(rl.value, color=rl.color, linestyle=rl.linestyle,
                       linewidth=rl.linewidth, gid="refline")
            if rl.label:
                ax.text(rl.value, 0.98, rl.label, transform=ax.get_xaxis_transform(),
                        va="top", ha="left", fontsize="small", gid="refline-label:v")


def refresh_legend(ax, style, spec):
    """Re-draw *ax*'s legend with the same props `_finish` used, for a caller that added or
    removed a labelled artist on an already-rendered figure (the GUI's live "model (manual)"
    overlay). Placement/toggle rules are `_draw_legend`'s, so the legend stays consistent
    with the original render."""
    spec = spec or PlotSpec()
    legend_sz = style.legend_size if style.legend_size is not None else style.font_pt - 1
    legend_prop = {"size": legend_sz}
    if style.font_family:
        legend_prop["family"] = style.font_family
    _draw_legend(ax, legend_prop, style, spec)
    # a re-drawn (taller) legend can land under a low-T inset the original cleared;
    # re-apply the same nudge the renderer used (no-op on inset-free figures)
    iax = next((a for a in ax.get_figure().axes if a.get_label() == "inset"), None)
    _legend_clear_of_inset(ax, iax)


def _tick_font(ax, style):
    """Tick labels in the figure's font: `tick_size or font_pt`, and `font_family` when set.
    Before figure request 5 the size applied only when tick_size was set and the family never did, so
    every figure printed matplotlib-default 10 pt sans ticks next to its 9 pt labels."""
    kw = {"labelsize": style.tick_size if style.tick_size is not None else style.font_pt}
    if style.font_family:
        kw["labelfontfamily"] = style.font_family
    ax.tick_params(axis="both", which="both", **kw)


def inset_font_pt(style) -> float:
    """Inset text size: `inset_font_pt`, else max(font_pt - 2, 7) -- 7 pt is the Elsevier floor
    (figure request 5; the inset used to be pinned at 5 pt)."""
    v = getattr(style, "inset_font_pt", None)
    return float(v) if v is not None else max(style.font_pt - 2.0, 7.0)


def _fam(style) -> dict:
    return {"fontfamily": style.font_family} if style.font_family else {}


def _inset_ticks(iax, style, size):
    """Inset tick labels at `size` in the figure's family. At >= 7 pt a 42% inset holds about
    four labels per axis, so the locators are capped there (no collisions)."""
    kw = {"labelsize": size}
    if style.font_family:
        kw["labelfontfamily"] = style.font_family
    iax.tick_params(length=2, width=0.5, **kw)
    for axis in (iax.xaxis, iax.yaxis):
        if axis.get_scale() == "linear":
            axis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))


def _apply_tick_fonts(fig, style):
    """`_tick_font` on every data axes of a finished figure (twins and panel grids included);
    insets keep `inset_font_pt`, colourbars keep the legend size."""
    for a in fig.axes:
        if a.get_label() in ("inset", "<colorbar>"):
            continue
        _tick_font(a, style)


def _finish(ax, kind, spec, style, xlabel, ylabel, legend_handles=None, draw_legend=True):
    ax.set_xscale(spec.xscale if spec.xscale is not None else kind.default_xscale)
    ax.set_yscale(spec.yscale if spec.yscale is not None else kind.default_yscale)
    if spec.xmin is not None or spec.xmax is not None:
        ax.set_xlim(left=spec.xmin, right=spec.xmax)
    if spec.ymin is not None or spec.ymax is not None:
        ax.set_ylim(bottom=spec.ymin, top=spec.ymax)
    fam = {"fontfamily": style.font_family} if style.font_family else {}
    label_sz = style.label_size if style.label_size is not None else style.font_pt
    title_sz = style.title_size if style.title_size is not None else style.font_pt
    legend_sz = style.legend_size if style.legend_size is not None else style.font_pt - 1
    ax.set_xlabel(xlabel, fontsize=label_sz, **fam)
    ax.set_ylabel(ylabel, fontsize=label_sz, **fam)
    # Style roles BEFORE every layout decision below (robust view, annotation, legend): the
    # binned points and the larger open markers are what those choosers must score.
    _apply_field_grid(ax.get_figure(), spec, style)     # R11: before the roles count points
    from cryosweep_core.plotting.roles import apply_style_roles
    apply_style_roles(ax.get_figure(), style, spec)
    # A view that is degenerate here would render 17-significant-digit tick labels.
    # Conditional, so healthy axes are untouched (measured: 2 of 41 entries qualify).
    if ax.get_yscale() == "linear":
        _pad_degenerate_axis(ax, "y")
    if ax.get_xscale() == "linear":
        _pad_degenerate_axis(ax, "x")
    _draw_reference_lines(ax, spec)
    legend_prop = {"size": legend_sz}
    if style.font_family:
        legend_prop["family"] = style.font_family
    _tick_font(ax, style)
    if spec.title:
        # a note above the frame (MR parts) lifts the title clear of it (R9 round 7)
        note_pt = getattr(ax, "_cryosweep_note_pt", 0.0)
        pad = matplotlib.rcParams["axes.titlepad"] + note_pt
        ax.set_title(spec.title, fontsize=title_sz, pad=pad, **fam)
    _apply_robust_view(ax, spec, style)
    _apply_axes_from_zero(ax, spec)       # figure request 4b: on the settled view, before the legend
    _apply_frame(ax, style, spec)
    # Reference-line labels slide along their lines only now (final limits settled),
    # and BEFORE the legend, which treats text as an obstacle: inset -> labels -> legend.
    _place_refline_labels(ax, style)
    # Legend LAST, after the robust view has settled the final axis limits: the occupancy
    # chooser measures where the data sits in the realized view, so placing it against
    # pre-robust limits would score a stale geometry.
    # T1/L4: the caption takes its strip BEFORE the legend is placed (the legend chooser
    # measures the final axes); _render_kind_canvas installs it again with any later clause
    _install_caption(ax.get_figure(), style)
    if draw_legend:                     # callers that place the legend themselves pass False
        _draw_legend(ax, legend_prop, style, spec, legend_handles)


def _plotted_data_lines(ax):
    from cryosweep_core.plotting.fitcolor import _is_fit
    return [ln for ln in ax.lines if ln.get_gid() not in NON_DATA_GIDS and not _is_fit(ln)
            and ln.get_visible()]


def _apply_axes_from_zero(ax, spec):
    """Figure request 4b: PlotSpec.axes_from_zero -- an axis whose plotted data are all >= 0 starts at 0;
    all <= 0 ends at 0. Data lines only (fits and reference lines do not vote); linear axes
    only; an explicit limit on that side wins. The other limit stays as the view had it."""
    mode = getattr(spec, "axes_from_zero", None)
    if not mode:
        return
    lines = _plotted_data_lines(ax)
    if not lines:
        return
    for which in ("x", "y"):
        if which not in mode:
            continue
        if (ax.get_xscale() if which == "x" else ax.get_yscale()) != "linear":
            continue
        v = np.concatenate([np.asarray(ln.get_xdata() if which == "x" else ln.get_ydata(),
                                       float) for ln in lines])
        v = v[np.isfinite(v)]
        if not v.size:
            continue
        lo_set = spec.xmin if which == "x" else spec.ymin
        hi_set = spec.xmax if which == "x" else spec.ymax
        lo, hi = ax.get_xlim() if which == "x" else ax.get_ylim()
        setter = ax.set_xlim if which == "x" else ax.set_ylim
        if v.min() >= 0 and lo_set is None and hi > 0:
            if lo != 0.0:
                _acted.mark("spec.axes_from_zero")
            setter(0.0, hi)
        elif v.max() <= 0 and hi_set is None and lo < 0:
            if hi != 0.0:
                _acted.mark("spec.axes_from_zero")
            setter(lo, 0.0)


def _eff_field_grid(spec, style):
    g = getattr(spec, "field_grid", None) if spec is not None else None
    return g if g is not None else getattr(style, "field_grid", None)


def _apply_field_grid(fig, spec, style):
    """R11 (display only): average every data line on a field axis into bins of the one
    symmetric grid PlotSpec/GlobalStyle.field_grid defines, branch by branch
    (plotting/fieldgrid.py). Off (None) = untouched. Fits, reference lines and error-bar
    series keep every point; a line is gridded once however often this runs."""
    grid = _eff_field_grid(spec, style)
    if not grid:
        return
    from matplotlib.container import ErrorbarContainer
    from cryosweep_core.plotting import fieldgrid as fg
    from cryosweep_core.plotting.roles import _axis_label, _axis_role, declared_role
    notes = []
    for ax in fig.axes:
        if ax.get_label() in ("inset", "<colorbar>"):
            continue
        lab = _axis_label(ax)
        role = _axis_role(ax)
        if role != "field" and not (declared_role.get() == "field" and lab):
            continue
        err = {c.lines[0] for c in ax.containers
               if isinstance(c, ErrorbarContainer) and c.lines and c.lines[0] is not None}
        lines = [ln for ln in _plotted_data_lines(ax)
                 if ln not in err and not getattr(ln, "_cryosweep_grid_done", False)
                 and np.count_nonzero(np.isfinite(np.asarray(ln.get_xdata(), float))) >= 2]
        if not lines:
            continue
        k = fg.x_per_tesla(lab)
        if k is None:
            if "/ρ" not in lab:            # a field axis in a unit we cannot read: say so
                notes.append(f"field grid: x axis unit not recognised ({lab!r}); not applied")
            continue                       # (the Kohler B/rho(0) axis is not a field axis)
        branches, bmax = [], 0.0
        for ln in lines:
            x = np.asarray(ln.get_xdata(), float) / k
            for br in fg.split_branches(x):
                branches.append(np.abs(x[br]))
            if np.isfinite(x).any():
                bmax = max(bmax, float(np.nanmax(np.abs(x))))
        centres, n = fg.build_grid(grid, bmax, branches)
        notes.extend(n)
        for ln in lines:
            x = np.asarray(ln.get_xdata(), float) / k
            y = np.asarray(ln.get_ydata(), float)
            bx, by, _spread = fg.bin_on_grid(x, y, centres)
            if bx.size != x.size or not np.allclose(bx, x, equal_nan=True):
                _acted.mark("spec.field_grid")  # D4 (and the L4 caption clause)
                ax.get_figure()._cryosweep_gridded = grid
            ln.set_data(bx * k, by)
            ln._cryosweep_grid_done = True
    fg.warn(notes)


def _apply_thin(fig, spec):
    """Figure request 4a: PlotSpec.thin -- every Nth marker of each marker-bearing data line
    (matplotlib markevery). The line itself, its connecting segments, fits, reference lines
    and error-bar series keep every point."""
    n = getattr(spec, "thin", None) if spec is not None else None
    if not n:
        return
    from matplotlib.container import ErrorbarContainer
    for ax in fig.axes:
        err = {c.lines[0] for c in ax.containers
               if isinstance(c, ErrorbarContainer) and c.lines and c.lines[0] is not None}
        for ln in _plotted_data_lines(ax):
            if ln in err or ln.get_marker() in (None, "None", "none", "", " "):
                continue
            ln.set_markevery(int(n))
            if len(ln.get_xdata()) > 1:
                _acted.mark("spec.thin")          # D4: at least one marker left out
                fig._cryosweep_thinned = int(n)   # N1: a binned caption says so


def _setup(results, kind_key, spec, style):
    spec = spec or PlotSpec(); style = style or GlobalStyle()
    fig = _new_fig(style); ax = fig.add_subplot(111)
    return _as_list(results), _KIND[kind_key], spec, style, fig, ax


def _setup_panels(results, kind_key, spec, style, n):
    """Same contract as `_setup` but returns a list of n side-by-side axes on one `_new_fig`
    figure, for composite/panelled renderers (PQ-2 Task 2 hall_tdep_stages; reused by Task 3's
    composites)."""
    spec = spec or PlotSpec(); style = style or GlobalStyle()
    fig = _new_fig(style)
    from cryosweep_core.plotting.sizing import panel_grid
    rows, cols = panel_grid(kind_key, style, n)       # (1, n) = today's row; (n, 1) stacked
    axes = fig.subplots(rows, cols)
    axes = [axes] if n == 1 else list(np.ravel(axes))
    return _as_list(results), _KIND[kind_key], spec, style, fig, axes

# ---- PQ-2 Task 3: shared multi-axes helpers (reused by PQ-3/4/5 composites) ----

def _twin_axis(ax, style, color):
    """ax.twinx() with journal-frame-consistent ticks; spine/label/tick colour-matched to
    `color` so a right-hand series axis reads as belonging to that series. Grid stays off
    (the host axis already draws it) to avoid double-drawn gridlines on composites."""
    tax = ax.twinx()
    if style.spine_width is not None:
        tax.spines["right"].set_linewidth(style.spine_width)
    if style.minor_ticks:
        tax.minorticks_on()
    tax.tick_params(which="both", direction=style.tick_direction, colors=color)
    _tick_font(tax, style)
    tax.spines["right"].set_color(color)
    tax.yaxis.label.set_color(color)
    return tax

def _offset_axis(ax, style, color, pos=1.18):
    """Like `_twin_axis` but the right spine is pushed outward to `pos` (axes fraction) for a
    third y-axis; patch made invisible so it doesn't occlude the host plot."""
    oax = _twin_axis(ax, style, color)
    oax.spines["right"].set_position(("axes", pos))
    oax.set_frame_on(True)
    oax.patch.set_visible(False)
    return oax

_LEGEND_INSIDE_CORNERS = ("upper right", "upper left", "lower right", "lower left")
#: All nine matplotlib inside positions, corners first (matplotlib-best default bias), then
#: edge-centres, then centre — the tie-break preference order of the occupancy chooser.
_LEGEND_INSIDE_LOCS = _LEGEND_INSIDE_CORNERS + (
    "upper center", "lower center", "center left", "center right", "center")
_LEGEND_MULTIAXIS_OVERLAP_MAX = 0.02   # >2% of visible points under every position -> go outside

def _axes_points_in_host_frac(ax_host):
    """Every plotted finite point across ALL of the figure's axes (host + twin/offset), expressed
    in ax_host axes-fraction coords and clipped to the visible [0,1]² view. Twin axes share the
    display frame, so transData->display->host.transAxes⁻¹ puts them on one comparable grid. The
    figure must have been drawn (transforms realized) before calling."""
    pts = []
    for ax in ax_host.get_figure().axes:
        if not ax.get_visible():                 # e.g. an inset hidden by the small-canvas dodge
            continue
        inv = ax_host.transAxes.inverted()
        for ln in ax.get_lines():
            if ln.get_gid() == "refline":
                continue
            xy = ln.get_xydata()
            if xy is None or len(xy) == 0:
                continue
            xy = np.asarray(xy, float)
            xy = xy[np.isfinite(xy).all(axis=1)]
            if xy.size == 0:
                continue
            frac = inv.transform(ax.transData.transform(xy))
            pts.append(frac)
    if not pts:
        return np.empty((0, 2))
    p = np.vstack(pts)
    return p[(p[:, 0] >= 0) & (p[:, 0] <= 1) & (p[:, 1] >= 0) & (p[:, 1] <= 1)]

#: Sparse figures (at most this many plotted vertices) get the strict overlap rule: a legend
#: touching any ink -- segment, marker rim or error bar -- is not clear. On 2-5 point series
#: one marker is already far over the 2% absolute rule, and the vertex count says nothing
#: about the segments joining them.
_LEGEND_SPARSE_MAX = 20
_LEGEND_CLEARANCE_PT = 3.0     # minimum gap between legend frame and any ink, in points
_INK_SAMPLE_STEP_PX = 3.0      # segment sampling pitch in display pixels

def _ink_samples_px(ax_host):
    """Display-pixel ink of every visible axis as (xy, r): points sampled along each drawn
    line segment at ~3 px pitch, every marker centre with its radius, every error-bar /
    LineCollection segment, and scatter offsets. `r` is the half-extent of the ink at that
    sample (marker radius, or half the line width). Reflines are excluded. Short segments (dense
    data) add no samples, so cost stays ~linear in the vertex count. The figure must have been
    drawn (transforms realized)."""
    from matplotlib.collections import LineCollection, PathCollection
    fig = ax_host.get_figure()
    px_per_pt = fig.dpi / 72.0
    hb = ax_host.get_window_extent()
    lo = np.array([hb.x0, hb.y0]) - 0.1 * np.array([hb.width, hb.height])
    hi = np.array([hb.x1, hb.y1]) + 0.1 * np.array([hb.width, hb.height])
    xs, rs = [], []

    def _seg_samples(p, r):
        if len(p) < 2:
            return
        d = np.hypot(*np.diff(p, axis=0).T)
        n = np.clip(np.ceil(d / _INK_SAMPLE_STEP_PX).astype(int), 1, 400)
        long_ = np.nonzero(n > 1)[0]
        xs.append(p); rs.append(np.full(len(p), r))
        for i in long_:
            t = np.linspace(0.0, 1.0, n[i] + 1)[1:-1, None]
            s = p[i] + t * (p[i + 1] - p[i])
            xs.append(s); rs.append(np.full(len(s), r))

    for ax in fig.axes:
        if not ax.get_visible():
            continue
        for ln in ax.get_lines():
            if ln.get_gid() == "refline" or not ln.get_visible():
                continue
            xy = ln.get_xydata()
            if xy is None or len(xy) == 0:
                continue
            xy = np.asarray(xy, float)
            xy = xy[np.isfinite(xy).all(axis=1)]
            if xy.size == 0:
                continue
            p = ax.transData.transform(xy)
            if ln.get_linestyle() not in ("None", "none", "", " "):
                _seg_samples(p, 0.5 * ln.get_linewidth() * px_per_pt)
            if ln.get_marker() not in (None, "None", "none", "", " "):
                xs.append(p)
                rs.append(np.full(len(p), 0.5 * ln.get_markersize() * px_per_pt))
        for c in ax.collections:
            # the fit-window marker lies ON the bottom spine below every inside corner box
            # (final polish D1): an axis annotation like a refline, not ink to dodge
            if c.get_gid() in ("refline", "fit-window") or not c.get_visible():
                continue
            if isinstance(c, LineCollection):
                lw = c.get_linewidths()
                r = 0.5 * float(lw[0] if len(lw) else 1.0) * px_per_pt
                for seg in c.get_segments():
                    seg = np.asarray(seg, float)
                    seg = seg[np.isfinite(seg).all(axis=1)] if seg.size else seg
                    if len(seg):
                        _seg_samples(c.get_transform().transform(seg), r)
            elif isinstance(c, PathCollection):
                off = np.asarray(c.get_offsets(), float)
                if off.size == 0:
                    continue
                off = off[np.isfinite(off).all(axis=1)]
                sz = c.get_sizes()
                r = 0.5 * math.sqrt(float(sz[0]) if len(sz) else 36.0) * px_per_pt
                xs.append(c.get_offset_transform().transform(off))
                rs.append(np.full(len(off), r))
    if not xs:
        return np.empty((0, 2)), np.empty(0)
    p, r = np.vstack(xs), np.concatenate(rs)
    keep = (p >= lo).all(axis=1) & (p <= hi).all(axis=1)
    return p[keep], r[keep]

def _ink_touches(box_px, ink_xy, ink_r, clearance_px):
    """Number of ink samples whose extent (radius + clearance) reaches the display rect."""
    if not len(ink_xy):
        return 0
    x0, y0, x1, y1 = box_px
    dx = np.maximum(np.maximum(x0 - ink_xy[:, 0], ink_xy[:, 0] - x1), 0.0)
    dy = np.maximum(np.maximum(y0 - ink_xy[:, 1], ink_xy[:, 1] - y1), 0.0)
    return int((np.hypot(dx, dy) < ink_r + clearance_px).sum())

def _candidate_boxes(w, h, pad=0.02):
    """Axes-fraction (x0, y0, x1, y1) rects a legend of fractional size w×h would occupy at
    each of the nine matplotlib inside positions."""
    cx0, cx1 = (1 - w) / 2, (1 + w) / 2
    cy0, cy1 = (1 - h) / 2, (1 + h) / 2
    return {
        "upper right":  (1 - pad - w, 1 - pad - h, 1 - pad, 1 - pad),
        "upper left":   (pad, 1 - pad - h, pad + w, 1 - pad),
        "lower right":  (1 - pad - w, pad, 1 - pad, pad + h),
        "lower left":   (pad, pad, pad + w, pad + h),
        "upper center": (cx0, 1 - pad - h, cx1, 1 - pad),
        "lower center": (cx0, pad, cx1, pad + h),
        "center left":  (pad, cy0, pad + w, cy1),
        "center right": (1 - pad - w, cy0, 1 - pad, cy1),
        "center":       (cx0, cy0, cx1, cy1),
    }


def _obstacle_boxes_in_host_frac(ax_host):
    """Bboxes (host axes-fraction) of everything a legend must never sit on that matplotlib's
    own placement cannot see: visible free-text artists (annotations, the Dulong-Petit label,
    Rln labels — on ANY axis) and inset axes. Twin/offset axes are NOT obstacles: they share
    the host frame (their bbox ~ the whole axes) — only an axis properly inside the host frame
    (an inset) counts. The figure must have been drawn (transforms realized)."""
    fig = ax_host.get_figure()
    rend = fig.canvas.get_renderer()
    inv = ax_host.transAxes.inverted()

    def _frac(bb):
        (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))

    boxes = []
    host_bb = ax_host.get_window_extent(rend)
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        for t in ax.texts:
            if not t.get_visible() or not str(t.get_text()).strip():
                continue
            boxes.append(_frac(t.get_window_extent(rend)))
        if ax is ax_host:
            continue
        bb = ax.get_window_extent(rend)
        ix0, iy0 = max(bb.x0, host_bb.x0), max(bb.y0, host_bb.y0)
        ix1, iy1 = min(bb.x1, host_bb.x1), min(bb.y1, host_bb.y1)
        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        host_area = max(host_bb.width * host_bb.height, 1e-9)
        if 0.0 < inter / host_area < 0.95:           # properly inside -> an inset, not a twin
            # its tick labels and axis labels too, not only the frame: a full-range rho(T)
            # put "RRR = ..." across the inset's x tick labels (2026-11-14)
            tb = ax.get_tightbbox(rend)
            boxes.append(_frac(tb if tb is not None else bb))
    return boxes


def _rects_overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _segment_hits_rect(pts, rect):
    """True when ANY segment of the polyline `pts` intersects the axis-aligned `rect`
    (x0, y0, x1, y1), both in the same coordinate system. Liang-Barsky clipping.

    VERTEX CONTAINMENT IS NOT ENOUGH, and that is the whole reason this exists. An
    `axvline` is a two-vertex line whose vertices sit at the TOP and BOTTOM of the axes;
    against a text box in the middle of the panel both vertices are outside while the
    segment between them runs straight through it. A point-in-box scan over the same
    figures reports a clean zero — a check that cannot see the thing it checks.
    `tests/core/test_refline_text_crossing.py` pins that exact case."""
    x0, y0, x1, y1 = rect
    for (ax_, ay), (bx, by) in zip(pts[:-1], pts[1:]):
        dx, dy = bx - ax_, by - ay
        t0, t1, ok = 0.0, 1.0, True
        for p, q in ((-dx, ax_ - x0), (dx, x1 - ax_), (-dy, ay - y0), (dy, y1 - ay)):
            if p == 0:                      # parallel to this edge: outside it -> no hit
                if q < 0:
                    ok = False
                    break
            else:
                r = q / p
                if p < 0:
                    if r > t1:
                        ok = False
                        break
                    t0 = max(t0, r)
                else:
                    if r < t0:
                        ok = False
                        break
                    t1 = min(t1, r)
        if ok and t0 <= t1:
            return True
    return False


def _refline_polylines_in_host_frac(ax_host):
    """Every visible reference LINE (gid 'refline', on any of the figure's axes) as a
    polyline in ax_host axes-fraction coords.

    Uses `ln.get_transform()`, NEVER `ax.transData`: `axvline`/`axhline` store one
    coordinate in AXES fraction on a blended transform, so pushing their xydata through
    transData yields nonsense (measured: y = -107 on the rho(T) reproducer). The figure
    must have been drawn (transforms realized) before calling."""
    inv = ax_host.transAxes.inverted()
    out = []
    for ax in ax_host.get_figure().axes:
        if not ax.get_visible():
            continue
        for ln in ax.get_lines():
            if ln.get_gid() != "refline" or not ln.get_visible():
                continue
            xy = np.asarray(ln.get_xydata(), float)
            if xy.size == 0 or len(xy) < 2:
                continue
            out.append(inv.transform(ln.get_transform().transform(xy)))
    return out


#: Annotation corner preference: UPPER LEFT FIRST — the position every frameless stats box
#: has shipped at — so a figure whose corner is already clear keeps it byte-identical.
#: Stability is the tiebreak, not re-optimization. Corners only: a multi-line stats box at
#: an edge-centre or dead centre is not a journal idiom (unlike a legend, which considers
#: all nine matplotlib positions).
_ANNOTATION_CORNERS = ("upper left", "upper right", "lower left", "lower right")


def _annotation_corner_boxes(w, h, pad=0.02):
    """Axes-fraction (x0, y0, x1, y1) rects a w x h annotation occupies at each corner."""
    return {
        "upper left":  (pad, 1 - pad - h, pad + w, 1 - pad),
        "upper right": (1 - pad - w, 1 - pad - h, 1 - pad, 1 - pad),
        "lower left":  (pad, pad, pad + w, pad + h),
        "lower right": (1 - pad - w, pad, 1 - pad, pad + h),
    }


#: (x, y, va, ha) for `Text.set_position`/`set_va`/`set_ha` at each corner, pad=0.02.
_ANNOTATION_ANCHORS = {
    "upper left":  (0.02, 0.98, "top", "left"),
    "upper right": (0.98, 0.98, "top", "right"),
    "lower left":  (0.02, 0.02, "bottom", "left"),
    "lower right": (0.98, 0.02, "bottom", "right"),
}


def _effective_yscale(spec, kind):
    """The y-scale the figure will actually end up with: the spec override, else the kind's
    default. `_finish` resolves it the same way, but only at the END of a render — so any
    helper that must know the scale BEFORE then has to resolve it itself."""
    if spec is not None and spec.yscale is not None:
        return spec.yscale
    return getattr(kind, "default_yscale", "linear") or "linear"


def _realize_layout(fig):
    """Realize the figure's transforms (final axes positions + a renderer) WITHOUT drawing,
    then put the layout state back exactly as it was.

    Measuring costs a layout pass, and a layout pass is not free: running
    ConstrainedLayoutEngine an extra time moves the axes and shifts marker antialiasing by
    1/255 on a handful of pixels — measured, sub-visible, and still a byte difference on
    figures that have no defect to fix. Snapshotting each axes' original+active position and
    restoring it afterwards makes the extra pass invisible: verified byte-identical across
    all 101 example x kind renders. Returns the renderer, or None if this canvas cannot
    measure text (a vector canvas mid-save) — callers then leave placement alone."""
    eng = fig.get_layout_engine()
    saved = [(ax, ax.get_position(original=True).frozen(), ax.get_position().frozen(),
              ax.get_in_layout()) for ax in fig.axes] if eng is not None else []
    if eng is not None:
        eng.execute(fig)
    try:
        return fig.canvas.get_renderer()
    except Exception:
        return None
    finally:
        for ax, orig, active, in_layout in saved:
            ax.set_position(orig, which="original")
            ax.set_position(active, which="active")
            # set_position evicts the axes from the layout engine ("called externally to
            # the library"), so the FINAL layout pass would then leave it at the position
            # we just restored. Measured: every annotated figure shifted ~86 px down and
            # ~31 px left. Restoring the flag is what makes the measurement a read.
            ax.set_in_layout(in_layout)


def _place_annotation(txt, spec=None, style=None, kind=None, strict=False):
    """Move a frameless stats box off whatever it is sitting on, or leave it exactly where
    it is (the same root cause already fixed for the legend, the low-T inset and the
    reference-line labels: placement decided without measuring).

    Every one of these boxes shipped pinned at `ax.text(0.02, 0.98, ...)`. On
    `resistivity_superconductor.dat` / `resistivity_rho_t` that put the wide
    `RRR = 86.7 / T_c = 8.03 K (onset 8.80, zero 7.49)` box across the vertical dashed T_c
    guide (measured: box x 180.5-761.5 px against a line at x = 224.7 px spanning the whole
    panel).

    Scored with the legend/inset chooser's machinery — plotted points, text and inset
    obstacle boxes — PLUS reference lines, which those choosers deliberately ignore (they
    exist to dodge DATA) and which nothing measured until now. A refline is scored by SEGMENT
    intersection, never vertex containment: see `_segment_hits_rect`.

    Returns the chosen corner. `upper left` is tried first and returned whenever it is clear,
    so every figure without the defect renders byte-identical; only a box with nowhere clear
    at upper left ever moves. When NO corner is clear the least-bad one is taken, ordered
    (refline crossed, obstacle hit, share of data covered) — upper left winning ties by
    preference order, so a genuinely hopeless panel still does not churn.

    Given `spec`/`style`/`kind` the robust y-view is settled FIRST (idempotent — it derives
    ylim from the lines, not from the current limits, and `_finish` re-applies it to the
    identical result). The low-T inset learned this the hard way: a box scored against the
    creation-time autoscale is stale, because the robust view moves ylim afterwards and takes
    the data out from under the score. Measured here on the rho(T) reproducer: the raw
    autoscale puts the Ch1 curve under an upper-right box, the robust view (ylim -> 43.9-178.3)
    does not, and the stale score sent the box to the lower-right corner — pushing the legend
    and the inset to new corners in turn, for a figure whose upper right was empty all along.

    Settled only when the kind's EFFECTIVE y-scale is linear. On a log-y kind the scale is set
    in `_finish`, i.e. after this runs, so applying the robust view here would fix a
    linear-scale ylim that the later log switch inherits (measured on `resistivity_arrhenius`:
    ylim 0.0074-8.32 became -0.007-0.372). `_apply_robust_view` self-guards on the CURRENT
    scale, which is still linear at this point — hence the explicit `kind`.

    `tests/core/test_refline_text_crossing.py` scans the FINISHED figure, so a placement that
    a stale score still got wrong fails a gate rather than shipping."""
    ax = txt.axes
    if ax is None:
        return None
    fig = ax.get_figure()
    if spec is not None and style is not None and _effective_yscale(spec, kind) == "linear":
        _apply_robust_view(ax, spec, style)
    rend = _realize_layout(fig)
    if rend is None:
        return None
    inv = ax.transAxes.inverted()
    bb = txt.get_window_extent(rend)
    (fx0, fy0), (fx1, fy1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
    w, h = abs(fx1 - fx0), abs(fy1 - fy0)
    if not (0.0 < w < 1.0 and 0.0 < h < 1.0):     # a box wider or taller than the panel:
        return None                              # no corner helps, keep the shipped spot
    if strict and (w > _ANN_FIT_FRAC or h > _ANN_FIT_FRAC):
        return None                              # would run into the spine: wrap/shrink first

    txt.set_visible(False)                       # never let the box veto itself
    try:
        obstacles = _obstacle_boxes_in_host_frac(ax)
    finally:
        txt.set_visible(True)
    if strict:                                   # the fitter also keeps off an inside legend
        for a_ in fig.axes:
            lg = a_.get_legend()
            if lg is not None and lg.get_visible():
                lb = lg.get_window_extent(rend)
                (lx0, ly0), (lx1, ly1) = inv.transform([(lb.x0, lb.y0), (lb.x1, lb.y1)])
                obstacles.append((min(lx0, lx1), min(ly0, ly1), max(lx0, lx1), max(ly0, ly1)))
    reflines = _refline_polylines_in_host_frac(ax)
    fitlines = _fit_polylines_in_host_frac(ax) if strict else []
    ink_xy, ink_r = _ink_samples_px(ax) if strict else (np.empty((0, 2)), np.empty(0))
    pts = _axes_points_in_host_frac(ax)
    total = max(len(pts), 1)
    boxes = _annotation_corner_boxes(w, h)

    def _score(box):
        # strict (the annotation fitter): a fit curve under the text is as unreadable as a
        # reference line -- its sparse vertices escape the point count, its segments do not
        crossed = any(_segment_hits_rect(pl, box) for pl in reflines + fitlines)
        blocked = any(_rects_overlap(box, ob) for ob in obstacles)
        covered = int(((pts[:, 0] >= box[0]) & (pts[:, 0] <= box[2]) &
                       (pts[:, 1] >= box[1]) & (pts[:, 1] <= box[3])).sum()) if len(pts) else 0
        # the clear-standard the legend and the inset already ship with
        on_data = not (covered < 3 or covered / total <= _LEGEND_MULTIAXIS_OVERLAP_MAX)
        if strict and not on_data and len(ink_xy):
            # the fitter's standard is the sparse-legend one: no drawn ink (segment samples,
            # marker rims) under the text -- the 2 % vertex rule lets a block sit on the
            # stretch of a dense curve between counted vertices (looked at, 1/chi card)
            (px0, py0), (px1, py1) = ax.transAxes.transform([(box[0], box[1]), (box[2], box[3])])
            on_data = _ink_touches((px0, py0, px1, py1), ink_xy, ink_r, 0.0) > 0
        return crossed, blocked, on_data, covered / total

    best, best_key = None, None
    for loc in _ANNOTATION_CORNERS:
        crossed, blocked, on_data, frac = _score(boxes[loc])
        if not crossed and not blocked and not on_data:
            _apply_annotation_corner(txt, loc)
            return loc
        key = (crossed, blocked, frac)
        if best_key is None or key < best_key:
            best, best_key = loc, key
    if strict:                                   # caller tries a wrap / a smaller font /
        return None                              # below-the-axes before any least-bad corner
    _apply_annotation_corner(txt, best)
    return best


def _apply_annotation_corner(txt, loc):
    x, y, va, ha = _ANNOTATION_ANCHORS[loc]
    txt.set_position((x, y))
    txt.set_va(va)
    txt.set_ha(ha)


_ANN_FIT_FRAC = 0.96          # an inside annotation keeps this share of the axes, at most
_ANN_MIN_PT = 6.0             # card-size shrink floor: below this the numbers stop being legible
_ANN_RENDER_SHRINK_PT = 2.0   # at render size a block shrinks at most this much (else below)
_ANN_BELOW_MAX_H = 0.25       # a block below the axes at render size: preferred height share
_ANN_BELOW_GAP_PT = 2.0       # air between the x-axis decorations and a below-the-axes block


def _fit_polylines_in_host_frac(ax_host):
    """Every visible fit / extrapolation curve (gid 'fit' / 'fit-extrap') as a polyline in
    ax_host axes-fraction coords -- scored by segment, like the reference lines."""
    inv = ax_host.transAxes.inverted()
    out = []
    for ax in ax_host.get_figure().axes:
        if not ax.get_visible():
            continue
        for ln in ax.get_lines():
            if ln.get_gid() not in ("fit", "fit-extrap") or not ln.get_visible():
                continue
            xy = np.asarray(ln.get_xydata(), float)
            if xy.size:
                xy = xy[np.isfinite(xy).all(axis=1)]
            if len(xy) >= 2:
                out.append(inv.transform(ax.transData.transform(xy)))
    return out


def _display_unit(u):
    """A unit as the axis labels write it: 'emu*K/(mol*Oe)' -> 'emu·K/(mol·Oe)', 'm^3/mol' ->
    'm³/mol'. Display only -- the fit's own unit strings (CSV `unit` column, JSON) are a
    contract and stay ASCII."""
    u = (u or "").replace("*", "·")
    for a, b in (("^-1", "⁻¹"), ("^2", "²"), ("^3", "³"), ("^4", "⁴")):
        u = u.replace(a, b)
    return u


def _annotation_state(txt):
    return {"text": txt.get_text(), "size": txt.get_fontsize(), "pos": txt.get_position(),
            "va": txt.get_va(), "ha": txt.get_ha(), "transform": txt.get_transform(),
            "in_layout": txt.get_in_layout(), "visible": txt.get_visible()}


def _restore_annotation(txt, st):
    txt.set_text(st["text"]); txt.set_fontsize(st["size"]); txt.set_position(st["pos"])
    txt.set_va(st["va"]); txt.set_ha(st["ha"]); txt.set_transform(st["transform"])
    txt.set_in_layout(st["in_layout"])
    txt.set_visible(st["visible"])


_ANN_BELOW_MIN_AXES_H = 0.3   # HC2S: a plot under a below-axes block keeps this canvas share


def _below_plot_squeezed(fig, rend):
    """HC2S: True when a host plot is shorter than `_ANN_BELOW_MIN_AXES_H` of the canvas height
    (a collapsed constrained layout leaves the axes at about zero height)."""
    H = max(fig.bbox.height, 1.0)
    return any(a_.get_window_extent(rend).height < _ANN_BELOW_MIN_AXES_H * H
               for a_ in _host_axes(fig))


def _annotation_below_axes(txt, variants, rend, allow_shrink=False):
    """Last resort when no axes corner is free: the block goes UNDER the x-axis label and
    claims layout space there (constrained layout shortens the axes to make room), so it can
    never overprint data, a fit curve or an axis, and is never cut at the canvas edge. The
    offset below the axes is in points -- tick labels and the axis label are text, fixed in
    points -- so it stays right when the canvas is resized; x is anchored at the CANVAS left
    edge, so the whole canvas width is available and the block never widens the layout
    (a block wider than the axes, anchored to the axes, collapsed the axes to 8 px in a card).
    Takes the variant with the FEWEST lines that fits the width (below the axes, width is
    cheap and height is what the axes pay), shrinking the font when allowed."""
    import matplotlib.transforms as mtransforms
    ax = txt.axes
    fig = ax.get_figure()
    ab = ax.get_window_extent(rend)
    tb = ax.xaxis.get_tightbbox(rend)
    below_px = (ab.y0 - tb.y0) if tb is not None else 0.0
    d_in = max(below_px, 0.0) / fig.dpi + _ANN_BELOW_GAP_PT / 72.0
    pad_in = _ANN_BELOW_GAP_PT / 72.0
    tr = mtransforms.blended_transform_factory(fig.transFigure, ax.transAxes)
    txt.set_transform(tr + mtransforms.ScaledTranslation(pad_in, -d_in, fig.dpi_scale_trans))
    txt.set_position((0.0, 0.0)); txt.set_va("top"); txt.set_ha("left")
    room = fig.bbox.width - 2.0 * pad_in * fig.dpi
    order = sorted(dict.fromkeys(variants), key=lambda v: v.count("\n"))
    # from the block's SHIPPED font, not its current one: the re-measure on the finished
    # figure (`_install_resize_fit`) runs this again on a block already shrunk here, and each
    # pass took up to two more points off (13 pt -> 8 pt at a 14 pt style, V4)
    fs = getattr(txt, "_cryosweep_base_fs", None) or txt.get_fontsize()
    txt.set_fontsize(fs)
    blk_floor = _ANN_MIN_PT if allow_shrink else max(_ANN_MIN_PT, fs - _ANN_RENDER_SHRINK_PT)
    # at render size the block shrinks (to the legibility floor) only while the shipped font
    # would take more than `_ANN_BELOW_MAX_H` of the canvas height (an
    # exact-size export has no extra width: at 14 pt a CW block wrapped to 5 lines and left
    # the plot 0.29 of the height)
    sizes = [fs] + [f for f in np.arange(fs - 1.0, _ANN_MIN_PT - 1e-9, -1.0)]
    first = None
    # HC2S: a block may name variants tried first at every size (`_cryosweep_below_first`);
    # the rest (its narrow forms among them) only when none of those fits the width
    pri = set(getattr(txt, "_cryosweep_below_first", None) or ())
    tiers = ([v for v in order if v in pri], [v for v in order if v not in pri]) if pri         else (order,)
    for tier in tiers:
        for size in sizes:
            txt.set_fontsize(float(size))
            pick = None
            for v in tier:
                txt.set_text(v)
                if txt.get_window_extent(rend).width <= room:
                    pick = v
                    break
            if pick is None:
                continue
            if first is None:
                first = (size, pick)
            if allow_shrink or txt.get_window_extent(rend).height <= _ANN_BELOW_MAX_H * fig.bbox.height:
                first = (size, pick)
                break
        if first is not None:
            break
    if first is not None:
        txt.set_fontsize(float(first[0])); txt.set_text(first[1])
        tag = (getattr(txt, "_cryosweep_below_looks", None) or {}).get(first[1])
        if tag:
            _look(fig, tag)              # a declared narrow form below the axes (HC2S)
    # Reserve the room through the layout RECT, not by putting the text in the layout: a
    # canvas-anchored artist inside an axes' layout box feeds back into the margins it is
    # measured against and collapsed the axes to 1 px in a 240 px card.
    txt.set_in_layout(False)
    txt._cryosweep_below = True
    eng = fig.get_layout_engine()
    if eng is None or not hasattr(eng, "set"):
        return "below"
    if not hasattr(fig, "_cryosweep_rect0"):
        fig._cryosweep_rect0 = tuple(eng.get().get("rect", (0, 0, 1, 1)))
    x0, y0, w, h = fig._cryosweep_rect0

    def _reserve():
        # Constrained layout fits the axes WITH its x-axis decorations into the rect, so the
        # block (which hangs `d_in` below the axes = just under those decorations) needs only
        # its own height plus air under the rect's bottom edge. Counting `d_in` here as well
        # reserved the tick labels + axis label twice: an empty strip the height of the
        # x-axis decorations under the block (V4, 14 pt).
        need = (2.0 * pad_in * fig.dpi + txt.get_window_extent(rend).height) \
            / max(fig.bbox.height, 1.0)
        # an outside legend placed below the plot keeps its strip under the block
        below_leg = getattr(fig, "_cryosweep_legend_below", 0.0)
        # T1/L4: the figure caption keeps the canvas bottom, under the block
        need = min(need, 0.6) + (below_leg if below_leg else _caption_strip(fig, True))
        w_now = tuple(eng.get().get("rect", (0, 0, 1, 1)))[2]   # an outside legend's margin stays
        new = (x0, max(y0, need), w_now, max(h - max(need - y0, 0.0), 0.1))
        eng.set(rect=new)
        if getattr(fig, "_cryosweep_legend_below", 0.0):
            fig._cryosweep_legend_rect_set = new      # the strip is in this rect (_legend_rect)
        eng.execute(fig)

    # The block shortens the axes; a rotated y label taller than the axes then runs off the
    # canvas and into the block. Give back height by shrinking the BLOCK (the newcomer), not
    # the label, down to the legibility floor.
    def _shrink_block():
        for _ in range(12):
            _reserve()
            over = any(a_.yaxis.label.get_text() and
                       a_.yaxis.label.get_window_extent(rend).height
                       > YLABEL_FIT_FRAC * a_.get_window_extent(rend).height
                       for a_ in fig.axes if a_.get_visible())
            if not over or txt.get_fontsize() - 1.0 < blk_floor:
                break
            txt.set_fontsize(txt.get_fontsize() - 1.0)
    short = getattr(txt, "_cryosweep_below_short", None)
    if short and not allow_shrink:
        # the full block is a TRIAL here: a layout it collapses is not the figure's when the
        # short form below replaces it, so its warnings are held and re-issued only if it stays
        import warnings as _w
        with _w.catch_warnings(record=True) as held:
            _w.simplefilter("always")
            _shrink_block()
        collapsed = any("collapsed" in str(m.message) for m in held)
    else:
        held, collapsed = [], False
        _shrink_block()
    # HC2S (O8P): a block that leaves the plot less than `_ANN_BELOW_MIN_AXES_H` of the canvas
    # height (or collapses the layout) gives way to its short form, when it has one: the
    # values and the window verdict stay, the σ and the spreads are pointed to (the card
    # rule's compact form, for an exported figure). Opt-in per block (`_cryosweep_below_short`).
    if short and not allow_shrink and (collapsed or _below_plot_squeezed(fig, rend)):
        import warnings as _w
        for lvl, level in enumerate(short):           # shorter levels until the plot keeps
            cand = sorted(dict.fromkeys(level), key=lambda v: v.count("\n"))
            for size in sizes:
                txt.set_fontsize(float(size))
                pick = next((v for v in cand if (txt.set_text(v),
                                                 txt.get_window_extent(rend).width)[1] <= room),
                            None)
                if pick is not None:
                    break
            else:
                txt.set_fontsize(fs); txt.set_text(cand[-1])
            last = lvl == len(short) - 1
            with _w.catch_warnings(record=True) as held:
                _w.simplefilter("always")
                _shrink_block()
            if last or not (any("collapsed" in str(m.message) for m in held)
                            or _below_plot_squeezed(fig, rend)):
                break
        _look(fig, "HC2S")
    for m in held:                                # the layout that stayed: its warnings
        _w.warn_explicit(m.message, m.category, m.filename, m.lineno)
    # still too tall at the block's floor: cap the y-label font (the stacked-panel remedy of
    # `_fit_ylabels_to_axes`), so no label leaves the canvas
    if not hasattr(fig, "_cryosweep_ylab0"):      # a card refit puts the label size back
        fig._cryosweep_ylab0 = [(a_.yaxis.label, a_.yaxis.label.get_fontsize()) for a_ in fig.axes]
    for _ in range(YLABEL_FIT_PASSES):
        changed = False
        for a_ in fig.axes:
            lab = a_.yaxis.label
            if not a_.get_visible() or not lab.get_text():
                continue
            lab_h = lab.get_window_extent(rend).height
            ax_h = YLABEL_FIT_FRAC * a_.get_window_extent(rend).height
            if ax_h > 0 and lab_h > ax_h and lab.get_fontsize() > YLABEL_MIN_PT:
                lab.set_fontsize(max(YLABEL_MIN_PT, lab.get_fontsize() * ax_h / lab_h))
                changed = True
        if not changed:
            break
        _reserve()
    return "below"


def _layout_annotation(txt, variants, spec=None, style=None, kind=None, allow_shrink=False,
                       below=None):
    """Place a fit annotation where it covers nothing: the first (font, wrap) combination with
    a clear axes corner -- shipped font first, least-wrapped first, upper left first, so a
    figure whose box already sat clear renders byte-identical -- else below the axes.
    `allow_shrink` (canvas resized smaller than its render size, i.e. a GUI card) also tries
    smaller fonts down to `_ANN_MIN_PT` before giving up on the inside."""
    base = txt.get_fontsize()
    if not hasattr(txt, "_cryosweep_base_fs"):
        txt._cryosweep_base_fs = base           # the shipped font (`_annotation_below_axes`)
    txt.set_transform(txt.axes.transAxes)       # inside mode (a refit may start from below)
    txt.set_in_layout(False)
    txt._cryosweep_below = False
    # at render size a block may give up _ANN_RENDER_SHRINK_PT to stay inside; in a card
    # (allow_shrink) down to the legibility floor
    floor = _ANN_MIN_PT if allow_shrink else max(_ANN_MIN_PT, base - _ANN_RENDER_SHRINK_PT)
    fonts = [base]
    f = base - 1.0
    while f >= floor:
        fonts.append(f)
        f -= 1.0
    first = True
    for fs in fonts:
        txt.set_fontsize(fs)
        for v in variants:
            txt.set_text(v)
            loc = _place_annotation(txt, spec if first else None, style if first else None,
                                    kind, strict=True)
            first = False
            if loc is not None:
                return loc
    txt.set_fontsize(base)
    rend = _realize_layout(txt.axes.get_figure())
    if rend is None:
        txt.set_text(variants[0])
        return None
    return _annotation_below_axes(txt, variants + list(below or []), rend, allow_shrink)


_ANN_CARD_SHRINK_PT = 2.0           # in a card a block gives up at most this much font
ANN_TABLE_NOTE = "fit values in table"


def _layout_annotation_card(txt, variants, compact):
    """Card rule (a figure drawn smaller than its render size, i.e. a GUI grid card): the
    axes keep their share of the card, so a fit annotation is never moved below them.
    Tried in order, each on a free corner only: the full block (font down by at most
    `_ANN_CARD_SHRINK_PT`), the one-line `compact` form, the short note pointing at the
    result table (which lists every value); with no free corner even for that, hidden."""
    base = txt.get_fontsize()
    txt.set_transform(txt.axes.transAxes)
    txt.set_in_layout(False)
    txt._cryosweep_below = False
    fonts = [base - k for k in range(int(_ANN_CARD_SHRINK_PT) + 1) if base - k >= _ANN_MIN_PT] \
        or [base]
    # the note also wrapped onto two lines: a narrow card whose fits reach a far-negative
    # theta (the stored curves start at 1/chi = 0) can have room for that and not one line
    for cands in (variants, list(compact or []), [ANN_TABLE_NOTE, ANN_TABLE_NOTE.replace(" in ", "\nin ")]):
        for fs in fonts:
            txt.set_fontsize(fs)
            for v in cands:
                txt.set_text(v)
                if _place_annotation(txt, strict=True) is not None:
                    return v
    txt.set_visible(False)
    return None


def _register_annotation_fit(txt, variants, below=None, compact=None):
    """Remember an annotation for the resize-time refit (`_install_resize_fit`)."""
    fig = txt.axes.get_figure()
    txt._cryosweep_compact = list(compact or [])
    reg = getattr(fig, "_cryosweep_ann_fits", None)
    if reg is None:
        reg = fig._cryosweep_ann_fits = []
    reg.append((txt, (list(variants), list(below or []))))


_LEGEND_MIN_AXES_FRAC = 0.5   # an outside legend may not squeeze the axes below this share
_LEGEND_MIN_PT = 6.0


def _legend_state(leg):
    fr = leg.get_frame()
    return {"loc": leg._loc, "anchor": leg._bbox_to_anchor, "in_layout": leg.get_in_layout(),
            "sizes": [t.get_fontsize() for t in leg.get_texts()], "frame": leg.get_frame_on(),
            "ncol": leg._ncols, "visible": leg.get_visible(),
            "fc": fr.get_facecolor(), "alpha": fr.get_alpha(), "ec": fr.get_edgecolor()}


def _restore_legend(leg, st):
    ax = leg.axes
    if ax is not None:                           # a card's "n series" stand-in goes away
        for t in [t for t in ax.texts if t.get_gid() == LEGEND_SUMMARY_GID]:
            t.remove()
    if hasattr(leg, "_cryosweep_src") and st.get("ncol") is not None and st["sizes"]:
        _set_legend_layout(leg, st["ncol"], st["sizes"][0])
    leg.set_visible(True)
    leg._loc = st["loc"]
    leg._bbox_to_anchor = st["anchor"]
    leg.set_in_layout(st["in_layout"])
    for t, sz in zip(leg.get_texts(), st["sizes"]):
        t.set_fontsize(sz)
    leg.set_frame_on(st["frame"])
    fr = leg.get_frame()
    fr.set_facecolor(st["fc"]); fr.set_alpha(st["alpha"]); fr.set_edgecolor(st["ec"])
    leg.stale = True


def _axes_frac_of_canvas(ax):
    return ax.get_window_extent().width / max(ax.get_figure().bbox.width, 1.0)


def _fit_card_legend(ax, leg, relayout, outside, force=False):
    """Card rule for a legend (figure drawn smaller than its render size; fonts keep their
    points, so the legend grows relative to the axes). An outside-right legend took its full
    width from the axes -- measured 11 px of axes left in a 240 px HC card -- and an inside one
    ends up on the data. In order: inside on a free corner; inside at a smaller font on a free
    corner; a compact backed key on the least-covered corner; one backed line "n series".
    Never squeezes the axes. A legend already clear where it is (outside: axes keep
    `_LEGEND_MIN_AXES_FRAC`) is left alone."""
    if (not force and outside and _axes_frac_of_canvas(ax) >= _LEGEND_MIN_AXES_FRAC
            and _legend_on_canvas(leg)):
        return                     # clear where it is -- and ON the canvas, not hanging off it
    st = _legend_state(leg)

    def _inside_scores(current=False):
        bb = leg.get_window_extent()
        inv = ax.transAxes.inverted()
        (fx0, fy0), (fx1, fy1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        w, h = abs(fx1 - fx0), abs(fy1 - fy0)
        pts = _axes_points_in_host_frac(ax)
        total = max(len(pts), 1)
        obstacles = _obstacle_boxes_in_host_frac(ax)
        ink_xy, ink_r = _ink_samples_px(ax)
        clearance = _LEGEND_CLEARANCE_PT * ax.get_figure().dpi / 72.0
        sparse = len(pts) <= _LEGEND_SPARSE_MAX
        out = []
        if current:                              # score where the legend sits now
            cands = [("current", (min(fx0, fx1), min(fy0, fy1), max(fx0, fx1), max(fy0, fy1)))]
        else:
            cands = [(loc, box) for loc, box in _candidate_boxes(w, h).items()
                     if loc in _LEGEND_INSIDE_CORNERS]
        for i, (loc, box) in enumerate(cands):
            blocked = any(_rects_overlap(box, ob) for ob in obstacles)
            cov = int(((pts[:, 0] >= box[0]) & (pts[:, 0] <= box[2]) & (pts[:, 1] >= box[1])
                       & (pts[:, 1] <= box[3])).sum()) if len(pts) else 0
            (px0, py0), (px1, py1) = ax.transAxes.transform([(box[0], box[1]), (box[2], box[3])])
            touched = _ink_touches((px0, py0, px1, py1), ink_xy, ink_r, clearance)
            # the render-time chooser's standard: sparse data -> no ink touched at all
            clear = (not blocked and w < 1.0 and h < 1.0 and
                     (touched == 0 if sparse else
                      (cov < 3 or cov / total <= _LEGEND_MULTIAXIS_OVERLAP_MAX)))
            out.append((not clear, blocked, cov, touched, i, loc))
        return sorted(out)

    if not outside and not _inside_scores(current=True)[0][0]:
        return
    # 1) inside on a free corner -- scored with the legend already inside, because the axes
    #    regain the legend's width and the corner box must be measured against THAT axes
    leg.set_bbox_to_anchor(None); leg.set_loc("upper right"); relayout()
    best = _inside_scores()[0]
    if not best[0]:
        leg.set_loc(best[-1]); relayout()
        return
    # 2) inside at a smaller font: a free corner, else -- if the legend is small enough to be
    #    a compact key -- the least-covered corner with a soft white backing
    size = min(st["sizes"]) if st["sizes"] else _LEGEND_MIN_PT
    floor = max(_LEGEND_MIN_PT, size - 3.0)
    while size - 1.0 >= floor:
        size -= 1.0
        for t in leg.get_texts():
            t.set_fontsize(size)
        relayout()
        best = _inside_scores()[0]
        if not best[0]:
            leg.set_loc(best[-1]); relayout()
            return
    bb = leg.get_window_extent(); ab = ax.get_window_extent()
    if (ab.width > 0 and ab.height > 0 and bb.width <= 0.7 * ab.width
            and bb.height <= 0.7 * ab.height
            and bb.width * bb.height <= _LEGEND_CARD_MAX_AREA * ab.width * ab.height):
        leg.set_loc(_inside_scores()[0][-1])
        _back_legend(leg)
        relayout()
        return
    # 3) too big even as a compact key: one backed line "n series" instead of squeezing
    n = len(leg.get_texts())
    loc = _inside_scores()[0][-1]
    leg.set_visible(False)
    x, y, va, ha = _ANNOTATION_ANCHORS.get(loc, _ANNOTATION_ANCHORS["upper right"])
    note = ax.text(x, y, _LEGEND_NOTE.format(n=n), transform=ax.transAxes, va=va, ha=ha,
                   fontsize=max(size, min(st["sizes"] or [size]) - 1.0), gid=LEGEND_SUMMARY_GID,
                   bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 1.5})
    note.set_in_layout(False)
    relayout()
    # on a free corner only (scored like a fit annotation: no data/fit ink under it); a
    # card with no free corner shows no key at all rather than one on the data
    if _place_annotation(note, strict=True) is None:
        note.remove()
    relayout()


_LEGEND_CARD_MAX_AREA = 0.35          # a backed card legend may cover at most this much axes
LEGEND_SUMMARY_GID = "legend-summary"


def _back_legend(leg):
    leg.set_frame_on(True)
    fr = leg.get_frame()
    fr.set_facecolor("white"); fr.set_alpha(0.85); fr.set_edgecolor("none")


def _is_twin(fig):
    """A twin/offset composite: several axes sharing the first one's frame."""
    return len(fig.axes) > 1 and all(
        np.allclose(a.get_position().bounds, fig.axes[0].get_position().bounds)
        for a in fig.axes[1:])


def _card_drop_twin_labels(fig, labels, relayout):
    """Card rule for a twin-axis composite: two y-axis decorations eat ~100 px of a 240 px
    card and the plot fell to 0.44 of it. When the host axes are under half the card, the
    right-hand axis labels go (ticks stay colour-matched to their series and the legend names
    each series); the full label is back at export size."""
    if not labels or _axes_frac_of_canvas(fig.axes[0]) >= _LEGEND_MIN_AXES_FRAC:
        return
    host = fig.axes[0]
    for k, lab in enumerate(labels):
        lab.set_visible(False)
        # the axis must still say what it is: its quantity (the label up to the unit), in the
        # axis colour, above the top-right corner -- off the data and the tick labels, and in
        # the layout so the card keeps room for it
        short = lab.get_text().split(" (")[0].strip() or lab.get_text()
        ident = host.text(1.0, 1.0, short, transform=host.transAxes, ha="right", va="bottom",
                          color=lab.get_color(), fontsize=lab.get_fontsize(),
                          fontfamily=lab.get_fontfamily(), gid=TWIN_ID_GID)
        ident.set_in_layout(True)
    relayout()
    # the identifier took height from the axes: an "n series" key placed before it is
    # re-scored on the new geometry -- a free corner, or gone
    for a in fig.axes:
        for t in [t for t in a.texts if t.get_gid() == LEGEND_SUMMARY_GID]:
            if _place_annotation(t, strict=True) is None:
                t.remove()
    relayout()


TWIN_ID_GID = "twin-axis-id"


_CARD_SHRINK_FRAC = 0.02      # smaller than the render size by more than this -> a card
_SIZE_TOL_IN = 0.01           # export px snapping moves the size by < 1 px / dpi


def _near_size(a, b):
    return abs(a[0] - b[0]) <= _SIZE_TOL_IN and abs(a[1] - b[1]) <= _SIZE_TOL_IN


def _size_key(fig):
    w, h = fig.get_size_inches()
    return (round(float(w), 3), round(float(h), 3))


def _install_resize_fit(fig):
    """Re-fit annotations and outside legends whenever the figure is drawn at a size other
    than its render size (a GUI card; an export resize), and put the render-time layout back
    exactly when it is drawn at its render size again.

    Runs INSIDE the draw, wrapped around the layout engine's `execute` (Figure.draw calls it
    before painting), so the first paint at a new size is already fitted -- savefig included,
    which a post-draw `draw_event` hook could not fix. A draw at an unchanged size does
    nothing, so a figure that is never resized renders byte-identical."""
    eng = fig.get_layout_engine()
    if eng is None or getattr(fig, "_cryosweep_resize_fit", False):
        return
    legs = []
    try:
        # MEASURE without drawing: a full draw here runs the layout engine once more and
        # moved antialiasing on every figure with a legend (35 exports changed by bytes)
        rend = _realize_layout(fig)
        if rend is None:
            return
        # a block placed below the axes was offset from the x-axis decorations as they were
        # THEN -- before `_finish` set the axis label: re-measure on the finished figure
        for t, (v, bl) in getattr(fig, "_cryosweep_ann_fits", []):
            if t.axes is not None and getattr(t, "_cryosweep_below", False):
                # the first placement ran before `_finish` sized the axis labels: record the
                # label sizes the card rule restores from the FINISHED figure
                if hasattr(fig, "_cryosweep_ylab0"):
                    del fig._cryosweep_ylab0
                # back to the pre-block rect, but keep the width an outside legend (or its
                # "n series" note) reserved on the right: resetting it put the note on the data
                cur = tuple(eng.get().get("rect", (0, 0, 1, 1)))
                r0 = getattr(fig, "_cryosweep_rect0", cur)
                eng.set(rect=(r0[0], r0[1], cur[2], r0[3]))
                _annotation_below_axes(t, v + bl, fig.canvas.get_renderer())
                fig.canvas.draw()
        anns = [(t, v, _annotation_state(t))
                for t, v in getattr(fig, "_cryosweep_ann_fits", []) if t.axes is not None]
        for ax in fig.axes:
            leg = ax.get_legend()
            fitted = leg is not None and getattr(leg, "_cryosweep_fit", False)
            if leg is not None and (leg.get_visible() or fitted):
                outside = fitted or (leg._bbox_to_anchor is not None and
                                     leg.get_window_extent(rend).x0 >= ax.get_window_extent(rend).x1)
                # inside legends only on a figure whose fit annotation this hook owns: other
                # kinds keep their own small-canvas dodge (rho(T) also hides its inset)
                if outside or getattr(fig, "_cryosweep_ann_fits", None) or _is_twin(fig):
                    legs.append((ax, leg, _legend_state(leg), outside))
    except Exception:
        return
    # right-hand y labels of twin/offset axes: the one thing a card may drop to keep the axes
    # (ticks stay colour-coded to their series; the legend names them)
    twin_labels = [a.yaxis.label for a in fig.axes[1:] if a.yaxis.label.get_text()
                   and np.allclose(a.get_position().bounds, fig.axes[0].get_position().bounds)]
    if not anns and not legs and not twin_labels:
        return
    fig._cryosweep_resize_fit = True
    orig = eng.execute
    ylabs = [(a_.yaxis.label, a_.yaxis.label.get_fontsize()) for a_ in fig.axes]
    ylab0 = getattr(fig, "_cryosweep_ylab0", ylabs)       # sizes before any below-axes cap
    rect0 = getattr(fig, "_cryosweep_rect0", None)
    state = {"key": _size_key(fig), "render": _size_key(fig), "busy": False, "dirty": False,
             "rect": tuple(eng.get().get("rect", (0, 0, 1, 1))) if hasattr(eng, "get") else None,
             "below": {id(t): getattr(t, "_cryosweep_below", False) for t, _v, _s in anns}}

    def execute(f):
        orig(f)
        if state["busy"]:
            return
        key = _size_key(f)
        if key == state["key"]:
            return
        if _near_size(key, state["render"]) and not state["dirty"]:
            # the render layout is still in place (an export's px snapping): touch nothing --
            # even a restore re-runs the layout engine and moves antialiasing (byte drift)
            state["key"] = key
            return
        state["busy"] = True
        try:
            state["key"] = key
            for t, _v, st in anns:
                _restore_annotation(t, st)
                t._cryosweep_below = state["below"][id(t)]
            if state["rect"] is not None:
                eng.set(rect=state["rect"])
            for lab, sz in ylabs:
                lab.set_fontsize(sz)
            for _ax, leg, st, _out in legs:
                _restore_legend(leg, st)
            for lab in twin_labels:
                lab.set_visible(True)
            for t in [t for t in fig.axes[0].texts if t.get_gid() == TWIN_ID_GID]:
                t.remove()
            orig(f)
            f._cryosweep_card = False
            if _near_size(key, state["render"]):
                for ax_, leg_, _st, _o in legs:      # back at the render size: its own fit
                    if getattr(leg_, "_cryosweep_fit", False):
                        _fit_outside_legend(ax_, leg_, AXES_MIN_FRAC_WIDE, lambda: orig(f))
            # export snaps the mm size to whole pixels (a few thousandths of an inch): that
            # is the render size, not a resize -- the render layout stands (VERIFY-O7F)
            state["dirty"] = not _near_size(key, state["render"])
            if state["dirty"]:
                smaller = (key[0] < (1 - _CARD_SHRINK_FRAC) * state["render"][0] or
                           key[1] < (1 - _CARD_SHRINK_FRAC) * state["render"][1])
                if smaller:
                    # card rule: no block below the axes, one axis-label size -- undo the
                    # render-time below placement (layout rect + y-label cap) first
                    if rect0 is not None:
                        eng.set(rect=rect0)
                    for lab, sz in ylab0:
                        lab.set_fontsize(sz)
                    for t, _v, _st in anns:
                        t.set_transform(t.axes.transAxes); t.set_in_layout(False)
                    orig(f)
                # the legend dodge stands down where this hook fits the card itself
                f._cryosweep_card = smaller and bool(anns)
                for ax, leg, _st, outside in legs:
                    force = False
                    if getattr(leg, "_cryosweep_fit", False):
                        # an outside legend is fitted at EVERY size (Focus, export, card):
                        # its budget leaves the plot >= 60 % (cards: >= 50 %) of the width
                        shown = _fit_outside_legend(
                            ax, leg, AXES_MIN_FRAC_CARD if smaller else AXES_MIN_FRAC_WIDE,
                            lambda: orig(f))
                        if shown or not smaller:
                            continue
                        # a card where it cannot fit outside: the card ladder (inside on a
                        # free corner, smaller, compact key, "n series") from a clean start
                        _clear_legend_note(ax)
                        leg.set_visible(True)
                        _legend_rect(f, None)
                        orig(f)
                        force = True
                    if smaller:
                        hidden = [t for t in ax.texts
                                  if t.get_gid() == ANNOTATION_GID and t.get_visible()]
                        for t in hidden:             # placed AFTER the legend, around it
                            t.set_visible(False)
                        try:
                            _fit_card_legend(ax, leg, lambda: orig(f), outside, force=force)
                        finally:
                            for t in hidden:
                                t.set_visible(True)
                        pre = getattr(f, "_cryosweep_rect_pre_legend", None)
                        if outside and pre is not None and (
                                not leg.get_visible() or leg._bbox_to_anchor is None):
                            # the outside legend's margin is not needed: give the width back
                            _legend_rect(f, None)
                            orig(f)
                if smaller:
                    _card_drop_twin_labels(f, twin_labels, lambda: orig(f))
                for t, (v, bl), _st in anns:
                    if not t.get_visible():
                        continue
                    if smaller:
                        _layout_annotation_card(t, v, getattr(t, "_cryosweep_compact", []))
                    else:
                        _layout_annotation(t, v, below=bl)
                orig(f)
        except Exception:
            pass                            # a canvas that cannot measure: leave it as drawn
        finally:
            state["busy"] = False

    eng.execute = execute


def _data_line_endpoints_in_host_frac(ax_host):
    """First and last finite point of every visible DATA line (reflines and fit overlays
    excluded), in host axes-fraction coords. Used by the inset fallback: a box hiding a
    line's terminal point makes the curve appear to stop there."""
    ends = []
    inv = ax_host.transAxes.inverted()
    for ax in ax_host.get_figure().axes:
        if not ax.get_visible():
            continue
        for ln in ax.get_lines():
            if ln.get_gid() in NON_DATA_GIDS:
                continue
            xy = np.asarray(ln.get_xydata(), float)
            if xy.size == 0:
                continue
            xy = xy[np.isfinite(xy).all(axis=1)]
            if not len(xy):
                continue
            for pnt in (xy[0], xy[-1]):
                fx, fy = inv.transform(ax.transData.transform(pnt))
                ends.append((float(fx), float(fy)))
    return ends


def _place_refline_labels(ax, style):
    """Slide every reference-line label along ITS OWN LINE to the clearest stretch (a 1-D
    search — the line is the constraint, position along it the free parameter; a label
    that leaves its line loses the association with the line it names). Labels are found
    by gid `refline-label:h` / `refline-label:v` and processed in creation order.

    The CURRENT position is always the first candidate, so a label that is already clear
    keeps its exact position and no golden image moves. A candidate is clear by the
    shipped standard (no obstacle-box intersection; covered points < 3 or <= 2%); when no
    stretch is clear the minimum-coverage candidate wins (ties -> earliest). A label is
    never dropped: unlike the inset it is the only thing tying the line to its meaning.

    Runs inside `_finish` AFTER `_apply_robust_view` (final limits — scoring stale
    pre-robust geometry misplaced both the legend and the inset during their fixes) and
    BEFORE `_draw_legend`, giving the pinned order inset -> labels -> legend. The one
    late-created label (tto_lorenz_t's WF label, drawn after `_finish` because its
    in-view guard needs the settled ylim) calls this again itself; the already-drawn
    legend is then treated as an obstacle, so nothing sits on anything either way."""
    labels = [t for t in ax.texts if (t.get_gid() or "").startswith("refline-label:")]
    if not labels:
        return
    fig = ax.get_figure()
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = ax.transAxes.inverted()

    def _frac(bb):
        (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))

    pts = _axes_points_in_host_frac(ax)
    total = max(len(pts), 1)
    leg = ax.get_legend()

    for t in labels:
        horizontal = t.get_gid().endswith(":h")
        t.set_visible(False)                       # a label is not its own obstacle
        try:
            obstacles = _obstacle_boxes_in_host_frac(ax)
        finally:
            t.set_visible(True)
        if leg is not None and leg.get_visible():
            obstacles.append(_frac(leg.get_window_extent(rend)))
        box = _frac(t.get_window_extent(rend))
        w, h = box[2] - box[0], box[3] - box[1]
        px, py = t.get_position()                  # blended: one coord frac, one data
        free0 = box[0] if horizontal else box[1]
        extent = w if horizontal else h
        anchor_off = (px - box[0]) if horizontal else (py - box[1])

        def _cand_box(lo):
            return (lo, box[1], lo + w, box[3]) if horizontal else \
                   (box[0], lo, box[2], lo + h)

        def _coverage(b):
            if not len(pts):
                return 0
            return int(((pts[:, 0] >= b[0]) & (pts[:, 0] <= b[2]) &
                        (pts[:, 1] >= b[1]) & (pts[:, 1] <= b[3])).sum())

        hi = 1.0 - extent - 0.02
        cands = [free0] + [float(c) for c in np.arange(0.02, hi + 1e-9, 0.04)
                           if abs(c - free0) > 1e-9]
        placed, best, best_n = None, None, None
        for c in cands:
            b = _cand_box(c)
            if any(_rects_overlap(b, ob) for ob in obstacles):
                continue
            n = _coverage(b)
            if n < 3 or n / total <= _LEGEND_MULTIAXIS_OVERLAP_MAX:
                placed = c
                break
            if best_n is None or n < best_n:
                best, best_n = c, n
        if placed is None:
            placed = best if best is not None else free0
        if abs(placed - free0) > 1e-9:
            if horizontal:
                t.set_position((placed + anchor_off, py))
            else:
                t.set_position((px, placed + anchor_off))


#: Inset corner preference: lower right FIRST — the shipped journal default — so every
#: figure whose corner was already genuinely clear keeps its position; stability is the
#: tiebreak, not re-optimization. Corners only: a 42%x40% panel at an edge-centre is not a
#: journal idiom (unlike a legend, which considers all nine positions).
_INSET_CORNERS = ("lower right", "upper right", "upper left", "lower left")


_INSET_LABEL_MARGIN_X = 0.09     # axes fraction taken by the inset's y tick labels
_INSET_LABEL_MARGIN_Y = 0.07     # ... and by its x tick labels
_INSET_LABEL_MARGIN_TOP = 0.03   # ... and the top y tick label, half a glyph above the frame


def _inset_spot(ax, w=0.42, h=0.40, pad=0.05):
    """Measured position for a w x h (axes-fraction) low-T inset (KNOWN-ISSUES 1). The fixed
    lower-right corner hid 35% of the reproducer's curve — the curve appeared to STOP where
    the inset started. Reuses the legend chooser's machinery: plotted points (union over
    axes, reflines excluded) and text-annotation obstacle boxes. A position is clear by the
    same standard the legend ships: no text intersection, and <=2% of all points or <3
    points under the box.

    Two candidate tiers. First the four corners in `_INSET_CORNERS` order (lower right = the
    shipped journal default, so figures whose corner was already genuinely clear keep it
    byte-similar) — a clear corner returns its loc STRING. When no corner is clear, a coarse
    anchor grid (columns right-to-left, rows bottom-to-top) is scanned and the first clear
    (x0, y0) TUPLE is returned — on the SC reproducer the only clear region is the right
    mid-band between the curve top and the wide Tc annotation, which no rigid corner box can
    reach (measured: the annotation clips the upper-right box by ~2% of the axes). Third, a
    LEAST-BAD corner fallback: the lowest-coverage non-text-vetoed corner is accepted when it
    covers <=10% of the points AND hides NO data line's terminal point — a grazed midsection
    reads as a curve passing behind a panel (the shipped look on the ACT fixture, measured
    5.25%), while a hidden endpoint is exactly the "curve stops here" illusion of the
    original defect, so endpoint containment is a hard veto that a bare coverage percentage
    cannot express. None means genuinely nowhere: the caller then DROPS the inset (with an
    on-figure note) — a supplement must never hide the primary data.

    Placed BEFORE the legend by construction (renderer body vs _finish), and the legend
    chooser treats the resulting inset bbox as a hard obstacle — so ordering is acyclic and
    deterministic. Draws the canvas to realize transforms."""
    fig = ax.get_figure()
    fig.canvas.draw()
    pts = _axes_points_in_host_frac(ax)
    total = max(len(pts), 1)
    obstacles = _obstacle_boxes_in_host_frac(ax)

    def _clear(box):
        # The inset's own tick labels hang below and left of its frame: a text obstacle
        # must clear them too (a full-range rho(T) put the RRR line across them, 2026-11-14).
        lab = (box[0] - _INSET_LABEL_MARGIN_X, box[1] - _INSET_LABEL_MARGIN_Y, box[2], box[3])
        if any(_rects_overlap(lab, ob) for ob in obstacles):
            return False
        lab = (lab[0], lab[1], lab[2], lab[3] + _INSET_LABEL_MARGIN_TOP)   # data: tick glyphs
        # ... and so must the data: the tick labels sit on whatever runs under them (figure
        # review: Ch1 points ran under the inset's x tick labels on the SC example)
        covered = int(((pts[:, 0] >= lab[0]) & (pts[:, 0] <= lab[2]) &
                       (pts[:, 1] >= lab[1]) & (pts[:, 1] <= lab[3])).sum()) if len(pts) else 0
        return covered == 0         # figure review: an inset hides no measured point (was <3 or <=2%)

    cx0, cx1 = 1 - pad - w, 1 - pad
    boxes = {
        "lower right": (cx0, pad, cx1, pad + h),
        "upper right": (cx0, 1 - pad - h, cx1, 1 - pad),
        "upper left":  (pad, 1 - pad - h, pad + w, 1 - pad),
        "lower left":  (pad, pad, pad + w, pad + h),
    }
    for loc in _INSET_CORNERS:
        if _clear(boxes[loc]):
            return loc
    step = 0.05
    xs = np.arange(cx0, pad - 1e-9, -step)           # columns: right to left
    ys = np.arange(pad, 1 - pad - h + 1e-9, step)    # rows: bottom to top
    for x0 in xs:
        for y0 in ys:
            if _clear((x0, y0, x0 + w, y0 + h)):
                return (float(x0), float(y0))
    # least-bad corner fallback: midsection grazing only, never a hidden endpoint.
    # The veto box is padded by ~a marker width: matplotlib's 5% axis margins put a
    # full-range curve's terminal point at frac 0.9545, a hair OUTSIDE the pad=0.05
    # chooser box (right edge 0.95) — unpadded, the veto is geometrically dead for
    # exactly the full-range sweep it was written for, while the curve's run-in still
    # vanishes under the drawn panel with one lone marker peeking past its edge.
    eps = 0.02
    ends = _data_line_endpoints_in_host_frac(ax)

    def _coverage(box):
        if not len(pts):
            return 0.0
        return float(((pts[:, 0] >= box[0]) & (pts[:, 0] <= box[2]) &
                      (pts[:, 1] >= box[1]) & (pts[:, 1] <= box[3])).sum()) / total

    best, best_cov = None, None
    for loc in _INSET_CORNERS:
        box = boxes[loc]
        if any(_rects_overlap(box, ob) for ob in obstacles):
            continue
        if any(box[0] - eps <= ex <= box[2] + eps and
               box[1] - eps <= ey <= box[3] + eps for ex, ey in ends):
            continue                                 # would hide where a curve STOPS
        cov = _coverage(box)
        if cov <= 0.10 and (best_cov is None or cov < best_cov - 1e-12):
            best, best_cov = loc, cov
    return best


_INSET_W_FRAC, _INSET_H_FRAC = 0.42, 0.40   # the inset box, as a share of the host axes
_INSET_MIN_W_EM, _INSET_MIN_H_EM = 8.0, 6.0  # smallest inset box, in inset-font ems


def _lowt_inset_axes(ax, spec, style, what="low-T inset", role_hint="tdep",
                     note_lines=1):
    """Create the shared 42%x40% low-T inset at the measured corner (KNOWN-ISSUES 1), or —
    when no corner is clear — draw a small grey note and return None: dropping must be said
    on the figure, never silent, so a reader does not mistake a missing inset for missing
    data. Callers run their own data guards first, so the note only ever appears where an
    inset was actually warranted.

    The view is settled FIRST: insets are created in the renderer body, before `_finish`
    applies the robust view / explicit spec limits, and on the SC reproducer the robust view
    moves ylim from (-4, 107) to (44, 178) — a corner scored against the creation-time
    autoscale is stale (measured; the same staleness class the legend chooser fixed by
    drawing after `_apply_robust_view`). Both calls are idempotent — `_finish` re-applies
    them to the identical result."""
    if not getattr(style, "insets", True):           # switched off (figure request 5): no note
        return None
    if spec.xscale is not None:
        ax.set_xscale(spec.xscale)
    if spec.yscale is not None:                      # BEFORE the robust view: it must see the
        ax.set_yscale(spec.yscale)                   # final scale (it skips log-y by contract)
    if spec.ymin is not None or spec.ymax is not None:
        ax.set_ylim(bottom=spec.ymin, top=spec.ymax)
    if spec.xmin is not None or spec.xmax is not None:
        ax.set_xlim(left=spec.xmin, right=spec.xmax)
    # the low-T inset only ever sits on a temperature axis: settle the drawn points first,
    # BEFORE the robust view, which _finish recomputes from the same (binned) points.
    # P4: the fit inset sits on a T^2 axis, which no role restyles (role_hint=None): a "tdep"
    # hint there would restyle the host's points before its x label exists
    if role_hint is not None:
        from cryosweep_core.plotting.roles import apply_style_roles
        apply_style_roles(ax.get_figure(), style, spec, hint=role_hint)
    _apply_robust_view(ax, spec, style)
    spot = _inset_spot(ax)
    reason = "no clear corner" if spot is None else None
    if reason is None:
        # figure request 5: inset text is never below inset_font_pt (>= 7 pt by default). An inset
        # box too small to hold its ticks and label at that size is dropped, not shrunk.
        insz = inset_font_pt(style)
        bb = ax.get_window_extent()
        to_pt = 72.0 / ax.get_figure().dpi
        if (_INSET_W_FRAC * bb.width * to_pt < _INSET_MIN_W_EM * insz
                or _INSET_H_FRAC * bb.height * to_pt < _INSET_MIN_H_EM * insz):
            reason = f"too small for {insz:g} pt text"
    if reason is not None:
        # P4: note_lines=2 puts the reason on its own line, so on a small canvas the note is
        # no wider than the axes (one long line collapsed the layout at 50x40 mm)
        sep = "\n" if note_lines == 2 else " "
        ax.text(0.99, 1.01, f"{what} omitted{sep}({reason})", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=inset_font_pt(style), color="0.45",
                gid="inset_note")
        return None
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes as _inset_axes
    if isinstance(spot, str):                        # a clear corner: the shipped geometry
        iax = _inset_axes(ax, width="42%", height="40%", loc=spot, borderpad=1.4)
    else:                                            # grid anchor: exact fractional box
        x0, y0 = spot
        iax = _inset_axes(ax, width="100%", height="100%", loc="lower left",
                          bbox_to_anchor=(x0, y0, 0.42, 0.40),
                          bbox_transform=ax.transAxes, borderpad=0)
    iax.set_label("inset")   # identifies the inset to the visual gate; never drawn
    return iax


def _occupancy_legend_loc(ax_host, handles, legend_prop, style):
    """Choose an inside legend position from what is actually drawn (KNOWN-ISSUES 4/11).

    Scores the nine matplotlib inside positions for THIS legend's measured bbox against the
    figure's ink: the fraction of plotted points covered (union over all axes, reflines
    excluded) plus hard vetoes for intersecting any text annotation or inset — both invisible
    to matplotlib's own 'best'. Returns (loc, clear): loc is the least-covered candidate in
    preference order (corners, edge-centres, centre); clear is False when even that candidate
    covers >2% of the points or sits on a text/inset — the 'best' caller then relocates
    outside-right, which is the honest answer when the figure has no room.

    A render-time decision by design: font size and canvas size (the owner's screen-size
    point) enter through the measured legend extent, and the choice never shifts under the
    user without a re-render."""
    fig = ax_host.get_figure()
    kw = {"prop": legend_prop, "frameon": style.legend_frame, "loc": "upper right"}
    if handles is not None:
        kw["handles"] = handles
    tmp = ax_host.legend(**kw)
    fig.canvas.draw()                                  # realize transforms + legend extent
    bb = tmp.get_window_extent()
    inv = ax_host.transAxes.inverted()
    (fx0, fy0), (fx1, fy1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
    w, h = abs(fx1 - fx0), abs(fy1 - fy0)
    tmp.remove()
    pts = _axes_points_in_host_frac(ax_host)
    total = max(len(pts), 1)
    obstacles = _obstacle_boxes_in_host_frac(ax_host)
    boxes = _candidate_boxes(w, h)
    ink_xy, ink_r = _ink_samples_px(ax_host)
    clearance_px = _LEGEND_CLEARANCE_PT * fig.dpi / 72.0
    to_px = ax_host.transAxes.transform
    best, best_key = None, None
    for loc in _LEGEND_INSIDE_LOCS:
        x0, y0, x1, y1 = boxes[loc]
        vetoed = any(_rects_overlap((x0, y0, x1, y1), ob) for ob in obstacles)
        frac = (((pts[:, 0] >= x0) & (pts[:, 0] <= x1) &
                 (pts[:, 1] >= y0) & (pts[:, 1] <= y1)).sum() / total) if len(pts) else 0.0
        (px0, py0), (px1, py1) = to_px([(x0, y0), (x1, y1)])
        touched = _ink_touches((px0, py0, px1, py1), ink_xy, ink_r, clearance_px)
        # clear-of-text first, then a spot touching NO ink (segments, marker rims, error
        # bars), then least covered data points, then least touched ink
        key = (vetoed, touched > 0, frac, touched)
        if best_key is None or key[:2] < best_key[:2] or (
                key[:2] == best_key[:2] and (key[2] < best_key[2] - 1e-12 or (
                    abs(key[2] - best_key[2]) <= 1e-12 and key[3] < best_key[3]))):
            best, best_key = loc, key
    if best_key is None:
        return "upper right", False
    vetoed, touching, frac, _touched = best_key
    sparse = len(pts) <= _LEGEND_SPARSE_MAX
    area = max(w * h, 1e-9)
    covered = frac * (len(pts) if len(pts) else 0)
    # Occupied = EITHER the absolute >2%-of-all-points rule (with a 3-point floor: on a
    # sparse synthetic curve one marker is already >2% and would exile every legend) OR a
    # DENSITY rule — a small legend over uniformly dense data covers few of the total points
    # yet sits fully on ink, which the absolute rule cannot see. Same legend size at every
    # candidate, so the frac ordering above already minimizes both.
    # Sparse figures (<= _LEGEND_SPARSE_MAX vertices): the floor is gone -- touching any ink
    # (a segment, a marker rim, an error bar) is occupied, so 'best' relocates outside.
    absolute = frac > _LEGEND_MULTIAXIS_OVERLAP_MAX and covered >= 3
    dense = (frac / area) > 0.30 and covered >= 5
    sparse_hit = sparse and touching
    clear = bool(not vetoed and not absolute and not dense and not sparse_hit
                 and w < 1.0 and h < 1.0)
    return best, clear

def _merged_legend(ax_host, handles, labels, style, spec):
    """One legend on ax_host combining handles gathered from twin/offset axes. Assigns labels
    onto the handles (matplotlib legend reads Artist.get_label()) and reuses `_draw_legend`
    for on/off toggle, placement, and the >11-entry relocation rule (PQ-1).

    For a "best"-placed legend on a multi-axes composite (twin/offset), matplotlib's own "best"
    only dodges the HOST axis' artists — so the merged legend can land squarely on a twin curve.
    Here we evaluate the four inside corners against the union of ALL axes' visible data and pin
    the clearest one; if the plot leaves no clear corner, we reuse the outside-right relocation.
    Explicit "inside"/"outside" overrides pass straight through unchanged."""
    for h, l in zip(handles, labels):
        h.set_label(l)
    legend_sz = style.legend_size if style.legend_size is not None else style.font_pt - 1
    legend_prop = {"size": legend_sz}
    if style.font_family:
        legend_prop["family"] = style.font_family
    # _draw_legend's occupancy chooser already scores the union of ALL axes' data (twin/offset
    # included) and falls back to the outside-right relocation when nothing inside is clear —
    # the multiaxis special case this function used to carry is now the general path.
    _draw_legend(ax_host, legend_prop, style, spec, handles)


from cryosweep_core.fitting.transport import (POWER_LAW_DECLINE_FLAGS,
                                              NO_FIT_LINE_FLAGS)

_RHO_T2_FITS = ("linear", "power_law")

_LOWT_FIT_KEYS = LOWT_MODEL_KEYS       # single-sourced from fitting.heat_capacity._LOWT_MODELS
_LOWT_FIT_STYLE = {                                        # distinct colour + linestyle per model
    "debye_t3": ("#d62728", "-"),
    "debye_t3_t5": ("#2ca02c", "--"),
    "spin_fluct_noninteracting": ("#9467bd", "-."),
    "spin_fluct_weak": ("#ff7f0e", ":"),
}

def _fit_lines_wanted(spec, supported):
    """Which fit-line names to draw. None -> all supported; subset -> intersection; () -> none."""
    if spec.fit_lines is None:
        return set(supported)
    return set(spec.fit_lines) & set(supported)

_FIT_ENVELOPE_PAD = 0.10      # +-10% of the data span padded around the y envelope
_FIT_MIN_SUBSPAN_FRAC = 0.05  # skip if the clipped in-envelope B sub-span is < 5% of the full span

def _clip_fit_to_envelope(Bspan, b0, slope, y_data, robust_k=8.0):
    """Clip a fit line (y = b0 + slope*B) drawn over Bspan=[B0,B1] to the sub-span that falls
    inside the paired series' own data envelope (padded +-10% of the span). Returns (xs, ys) --
    the two endpoints of the clipped segment -- or None if the in-envelope sub-span is empty or
    < 5% of the full B span (display-only clip; fixes the full-height stripe artifact from a
    pathological Stage-B fit whose line is off-scale for its own data).

    The envelope uses the same robust range as the robust y-view (`cryosweep_core.robust.robust_range`,
    median +- k*MAD) rather than literal min/max: on real data a pathological Stage-B fit can
    itself poison a couple of antisymmetrized points near B~0 (division by a near-zero
    denominator) to values orders of magnitude past the bulk of that same series -- using literal
    min/max as the envelope would then always contain the equally-extreme fit line and never clip
    it. Falls back to literal min/max when the robust estimate degenerates (e.g. too few points,
    zero MAD)."""
    y_data = np.asarray(y_data, float)
    y_data = y_data[np.isfinite(y_data)]
    if y_data.size == 0:
        return None
    ylo, yhi = robust_range(y_data, k=robust_k)
    if not (np.isfinite(ylo) and np.isfinite(yhi)) or yhi <= ylo:
        ylo, yhi = float(y_data.min()), float(y_data.max())
    span = yhi - ylo
    pad = _FIT_ENVELOPE_PAD * span if span > 0 else _FIT_ENVELOPE_PAD * max(abs(yhi), 1e-30)
    ylo -= pad; yhi += pad
    B0, B1 = float(Bspan[0]), float(Bspan[1])
    if B1 <= B0:
        return None
    Bfull = B1 - B0
    if slope == 0:
        return (B0, B1) if ylo <= b0 <= yhi else None
    # solve b0 + slope*B in [ylo, yhi] for B (swap bounds if slope < 0)
    Ba, Bb = (ylo - b0) / slope, (yhi - b0) / slope
    Blo, Bhi = (Ba, Bb) if Ba <= Bb else (Bb, Ba)
    lo, hi = max(B0, Blo), min(B1, Bhi)
    if hi <= lo or (hi - lo) < _FIT_MIN_SUBSPAN_FRAC * Bfull:
        return None
    return (lo, hi)


def _draw_asym_fit_lines(ax, results, spec, style, plotted):
    """Overlay the exact Stage-B regression line (intercept + slope*B) on each asym
    series, colour-matched to that T's markers. Non-overlay only: plotted is 1:1 with
    the marker lines (reflines/fit lines excluded below). No label -> excluded from the
    legend."""
    if not _acted.flag(spec, "fit_line"):
        return
    # marker snapshot: exclude reflines (e.g. the H=0 axhline drawn before the data) and
    # any already-appended fit lines so plotted[i] stays 1:1 with markers[i]
    markers = [ln for ln in ax.lines if ln.get_gid() not in NON_DATA_GIDS]
    for i, (r, s) in enumerate(plotted):
        if not s.key.startswith("asym:"):
            continue
        _pts = (r.data or {}).get("points", [])
        pmap = {hall_point_tag(p, _pts): p for p in _pts}
        p = pmap.get(s.group)
        if not p:
            continue
        slope = p.get("slope_ohm_per_T"); b0 = p.get("asym_intercept_ohm")
        B = p.get("field_asym_T") or []
        if slope is None or b0 is None or len(B) < 2:
            continue
        # the line covers the window it was fitted on (HallCfg.fit_bmax_T), not beyond
        fb = p.get("fit_bmax_T")
        Bspan = (min(B), min(max(B), fb) if fb is not None else max(B))
        clip = _clip_fit_to_envelope(Bspan, b0, slope, s.y, style.robust_k)
        if clip is None:
            continue
        xs = np.array(clip, float)
        _fit_plot(ax, xs, b0 + slope * xs, style, series_color=markers[i].get_color(),
                  series_of=markers[i])

def _draw_branch_fit_lines(ax, results, spec, style, plotted):
    """Port of Step_2_Hall_fit_temp_dep.py's per-branch dashed fit (b--/r--): overlay the
    Stage-B regression line (asym_intercept_ohm + slope_ohm_per_T * B) on each ±branch series
    (rawpos:/rawneg:), colour-matched to that branch's own markers, evaluated over that
    branch's |B| span. Always dashed regardless of style.fit_linestyle (matches the reference
    figure). Non-overlay only: plotted is 1:1 with the marker lines (reflines/fit lines
    excluded below)."""
    if not _acted.flag(spec, "fit_line"):
        return
    # marker snapshot: exclude reflines (the H=0 axhline precedes the data at ax.lines[0])
    # and any fit lines so plotted[i] stays 1:1 with markers[i]
    markers = [ln for ln in ax.lines if ln.get_gid() not in NON_DATA_GIDS]
    for i, (r, s) in enumerate(plotted):
        if not (s.key.startswith("rawpos:") or s.key.startswith("rawneg:")):
            continue
        _pts = (r.data or {}).get("points", [])
        pmap = {hall_point_tag(p, _pts): p for p in _pts}
        p = pmap.get(s.group)
        if not p:
            continue
        slope = p.get("slope_ohm_per_T"); b0 = p.get("asym_intercept_ohm")
        if slope is None or b0 is None or len(s.x) < 2:
            continue
        Bspan = (min(s.x), max(s.x))
        fb = p.get("fit_bmax_T")                 # the fitted window, |B| <= fit_bmax_T
        if fb is not None:
            Bspan = (max(Bspan[0], -fb), min(Bspan[1], fb))
            if Bspan[1] <= Bspan[0]:
                continue
        clip = _clip_fit_to_envelope(Bspan, b0, slope, s.y, style.robust_k)
        if clip is None:
            continue
        xs = np.array(clip, float)
        _fit_plot(ax, xs, b0 + slope * xs, style,
                  series_color=markers[i].get_color(), linestyle="--", series_of=markers[i])

def _draw_rxy_mirror_fit_lines(ax, results, spec, style, plotted):
    """Sub-feature A: on hall_rxy_vs_B (raw R_xy vs SIGNED B), overlay each temperature's
    antisymmetrized Stage-B slope (slope_ohm_per_T) as two MIRROR fit lines — one over its
    +B raw branch, one over its -B raw branch. Both branches share the same slope
    (Step_2-faithful mirror), but each line is anchored to that branch's OWN centroid
    (median B, median R_xy of that T's raw points on that side) so it overlays the raw data,
    which carries the even-in-B R_xx offset. Colour-matched to that T's raw markers, dashed,
    gid='fit'. Drawn only where the point is antisymmetrized with a finite slope and the
    branch has >=1 raw point. Not envelope-clipped: the centroid anchor keeps it on-scale."""
    if not _acted.flag(spec, "fit_line"):
        return
    markers = [ln for ln in ax.lines if ln.get_gid() not in NON_DATA_GIDS]
    for i, (r, s) in enumerate(plotted):
        if not s.key.startswith("raw:"):
            continue
        _pts = (r.data or {}).get("points", [])
        pmap = {hall_point_tag(p, _pts): p for p in _pts}
        p = pmap.get(s.group)
        if not p or not p.get("antisymmetrized"):
            continue
        slope = p.get("slope_ohm_per_T")
        if slope is None or not np.isfinite(slope):
            continue
        B = np.asarray(p.get("field_raw_T") or [], float)
        Rxy = np.asarray(p.get("R_xy_raw") or [], float)
        if B.size == 0 or B.size != Rxy.size:
            continue
        for mask in (B > 0, B < 0):
            bb, rr = B[mask], Rxy[mask]
            if bb.size < 1:
                continue
            b0 = float(np.median(bb)); y0 = float(np.median(rr))
            intercept = y0 - slope * b0            # centroid anchor as an (intercept, slope) line
            # Clip to THIS branch's own raw envelope: a good Hall slope stays on the band and
            # draws fully; a blown-up antisym fit (e.g. garbage sparse-300K slope ~1e6 Ω/T)
            # exits the envelope immediately -> None -> skipped (no near-vertical artifact).
            clip = _clip_fit_to_envelope((float(bb.min()), float(bb.max())),
                                         intercept, slope, rr, style.robust_k)
            if clip is None:
                continue
            xs = np.array(clip, float)
            _fit_plot(ax, xs, intercept + slope * xs, style,
                      series_color=markers[i].get_color(), linestyle="--",
                      series_of=markers[i])

def _fit_plot(ax, x, y, style, series_color=None, label=None, linestyle="-", series_of=None):
    """Draw a fit line: colour = fit_color override else the paired series colour else default;
    style = fit_linestyle (override via `linestyle` arg for a secondary model). Tagged gid='fit'.
    `series_of`: the data line it was fitted to; the fit carries that line's family key."""
    color = style.fit_color if style.fit_color is not None else series_color
    ls = linestyle if linestyle != "-" else style.fit_linestyle
    # final polish D1: every fit line sits ABOVE its data markers (Line2D default zorder 2);
    # under them a fit over the data it was fitted to is invisible and reads as missing
    kw = dict(lw=style.line_width, gid="fit", zorder=_FIT_ABOVE_DATA_Z)
    if color is not None:
        kw["color"] = color
    if label is not None:
        kw["label"] = label
    ln = ax.plot(x, y, ls, **kw)[0]
    if series_of is not None:
        _tag_family(ln, getattr(series_of, FAMILY_KEY_ATTR, None))
    return ln

# F5 (O7f2): a fit line drawn above its data markers (Line2D default zorder 2), so a fit over
# a narrow window is not buried under the points it was fitted to.
_FIT_ABOVE_DATA_Z = 2.6
FIT_WINDOW_GID = "fit-window"


_FIT_WINDOW_GREY = "0.55"


def _fit_window_bracket(ax, lo, hi, color=None, y0=0.0, dashed=False):
    """F5 / final polish D1: mark the x-range a fit actually used, as an AXIS annotation: a
    light grey band laid ON the bottom spine with two short end ticks, in data-x / axes-y
    coordinates. Neutral grey, never the fit's colour, and no legend entry: drawn in the
    fit's colour along the bottom of the axes it read as a second, flat fit curve at the
    axis floor (the tour's "Curie-Weiss fit at 1/chi = 0"). `color` is accepted for the
    callers' signature and deliberately ignored.

    A LineCollection (not a Line2D) so the view and robust-range helpers, which read
    ax.lines, never mistake its axes-fraction y for data; the occupancy chooser does see it
    as ink. Drawn ONLY from the result's own fit range: a fit without one gets no marker.
    Not a shaded span: window shading stays the owner's opt-in (`spec.fit_window_shade`)."""
    if lo is None or hi is None or not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        return None
    if ax.get_xscale() == "log" and lo <= 0:
        return None
    from matplotlib.collections import LineCollection
    from matplotlib.transforms import blended_transform_factory
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    # y0/dashed (R9 round 7): a second fit's window (modified CW) sits raised and dashed
    band = LineCollection([[(lo, y0), (hi, y0)]], transform=tr, colors=[_FIT_WINDOW_GREY],
                          linewidths=(1.5 if dashed else 3.0), capstyle="butt", zorder=2.55,
                          clip_on=False, gid=FIT_WINDOW_GID, label="_nolegend_",
                          linestyles=("--" if dashed else "solid"))
    ticks = LineCollection([[(lo, y0), (lo, y0 + 0.018)], [(hi, y0), (hi, y0 + 0.018)]],
                           transform=tr, colors=[_FIT_WINDOW_GREY], linewidths=1.0,
                           zorder=2.55, gid=FIT_WINDOW_GID, label="_nolegend_")
    ax.add_collection(band, autolim=False)
    ax.add_collection(ticks, autolim=False)
    return band


_FIT_WINDOW_BAND_RGBA = (0.5, 0.5, 0.5, 0.10)


def _fit_window_band(ax, lo, hi):
    """C1 (inverse_chi, 2026-11-22): the fit window as a light neutral-grey band over the full
    axes height, under every line (the bar on the bottom spine read like a stray legend
    handle). A PolyCollection in data-x / axes-y, no legend entry, no autoscale."""
    if lo is None or hi is None or not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        return None
    if ax.get_xscale() == "log" and lo <= 0:
        return None
    from matplotlib.collections import PolyCollection
    from matplotlib.transforms import blended_transform_factory
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    band = PolyCollection([[(lo, 0.0), (hi, 0.0), (hi, 1.0), (lo, 1.0)]], transform=tr,
                          facecolors=[_FIT_WINDOW_BAND_RGBA], edgecolors="none",
                          linewidths=0.0, zorder=0.5, gid=FIT_WINDOW_GID, label="_nolegend_")
    ax.add_collection(band, autolim=False)
    return band


def _windowed_model_line(ax, T, Y, lo, hi, style, color, label):
    """C1: a model curve solid inside its fit window [lo, hi] and dotted, lighter, outside it
    (gid fit-extrap): the part outside the window is an extrapolation of the model, and the
    legend label says so. Returns the solid line."""
    T = np.asarray(T, float); Y = np.asarray(Y, float)
    o = np.argsort(T, kind="stable")
    T, Y = T[o], Y[o]
    cuts = [c for c in (lo, hi) if T[0] < c < T[-1] and not np.any(np.isclose(T, c))]
    if cuts:
        Yc = np.interp(cuts, T, Y)
        T = np.concatenate([T, cuts]); Y = np.concatenate([Y, Yc])
        o = np.argsort(T, kind="stable")
        T, Y = T[o], Y[o]
    tol = 1e-9 * max(1.0, abs(hi))
    inside = (T >= lo - tol) & (T <= hi + tol)
    extrap = bool(np.any(T < lo - tol) or np.any(T > hi + tol))
    lab = label + (" (··· extrap.)" if extrap else "")
    ln = _fit_plot(ax, T[inside], Y[inside], style, series_color=color, label=lab)
    if extrap:
        # one line per side (below lo, above hi): never one line with a NaN gap, whose
        # finite points the obstacle scorers would join straight across the window
        lw = ln.get_linewidth()
        for side in (T <= lo + tol, T >= hi - tol):
            if np.count_nonzero(side) >= 2:
                ax.plot(T[side], Y[side], color=ln.get_color(), linestyle=":", linewidth=lw,
                        alpha=0.6, zorder=ln.get_zorder(), gid="fit-extrap",
                        label="_nolegend_")
    return ln


def _extrap_plot(ax, x, y, style, color, y_ref):
    """Extrapolated continuation of a fit line down to its 0-intercept — a claim about
    behaviour OUTSIDE the fitted window, so it must never read as fit: dotted, thinner
    (0.75x), half-alpha, the SAME color as its fit line, no legend entry, gid="fit-extrap"
    (excluded from the robust view and the legend-marker snapshots like gid="fit").

    `x` runs TOWARD the fitted segment: its last sample is the one next to the fit (every
    caller builds it that way).

    Insurance against pathological parameter sets (a modified-CW pole, a runaway power
    law): the line may not leave cap = 3*max|y_ref| (the fitted segment's own values), so an
    extrapolation can never blow up the axis. Where it would, it is CUT AT THE CROSSING:
      * only the run attached to the fitted segment is kept — samples beyond a blow-up lie
        on the far side of a pole, and joining them to the near side would draw a straight
        line through it;
      * the cut end is the interpolated point where the line reaches the cap, clamped to
        exactly +/-cap, so the line visibly runs off instead of stopping one sample short;
      * no interpolation across a non-finite sample — there the kept run simply ends.
    The number of samples cut is left on the artist as `_extrap_cut` (0 = untouched), so a
    truncation is never silent to a caller or a test."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    ref = np.asarray(y_ref, float)
    cap = 3.0 * float(np.nanmax(np.abs(ref[np.isfinite(ref)])))
    ok = np.isfinite(x) & np.isfinite(y) & (np.abs(y) <= cap)
    bad = np.flatnonzero(~ok)
    start = int(bad[-1]) + 1 if bad.size else 0          # first sample of the attached run
    xs, ys = x[start:], y[start:]
    if start > 0 and xs.size:
        xp, yp = x[start - 1], y[start - 1]              # the sample that left the cap
        if np.isfinite(xp) and np.isfinite(yp) and yp != ys[0]:
            edge = cap if yp > 0 else -cap
            t = (edge - ys[0]) / (yp - ys[0])
            xs = np.concatenate([[xs[0] + t * (xp - xs[0])], xs])
            ys = np.concatenate([[edge], ys])
    kw = dict(lw=0.75 * style.line_width, ls=":", alpha=0.5, gid="fit-extrap",
              label="_nolegend_", color=color)
    ln = ax.plot(xs, ys, **kw)[0]
    ln._extrap_cut = start
    return ln


# ---- VSM renderers ----
_INVCHI_FITS = ("cw", "cw_modified")      # per-fit toggle set for inverse_chi (_fit_lines_wanted)


def _vsm_is_si(results):
    """Unit system inferred from the analyzer's exported inv_chi_unit ('mol/m^3' -> SI).
    The renderer never sees cfg, so labels/data selection are sourced from the result."""
    for r in results:
        u = (r.data or {}).get("inv_chi_unit")
        if u:
            return u == "mol/m^3"
    return False


def _chi_labels(is_si):
    """Unit-true axis labels for χ and 1/χ (PQ-3 M1 — no hardcoded CGS)."""
    if is_si:
        return "χ (m³/mol)", "1/χ (mol/m³)"
    return "χ (emu/(mol·Oe))", "1/χ (mol·Oe/emu)"


def _mcw_published(fitmod, name) -> bool:
    """A modified-CW parameter is published when its value is a finite number and its sigma,
    where given, does not swamp it. The analyzer already nulls declined values (D5); the
    sigma check keeps a hand-built or pre-decline payload honest on this surface too."""
    v = ((fitmod or {}).get("params") or {}).get(name)
    s = ((fitmod or {}).get("sigma") or {}).get(name)
    if v is None or not np.isfinite(v):
        return False
    return s is None or (np.isfinite(s) and abs(s) < abs(v))


# A flagged Curie-Weiss fit says so on the figure, not only in the CSV: the legend label and
# the annotation carry these tags (a number with a flag must never be printed bare).
_CW_FLAG_TAGS = {"theta_out_of_range": "θ out of range", "C_nonpositive": "C ≤ 0",
                 "theta_in_window": "θ inside the fit window",
                 "chi0_unresolved": "χ₀ unresolved", "chi0_at_bound": "χ₀ at its bound",
                 "C_unresolved": "C unresolved", "C_at_bound": "C at its bound",
                 "theta_unresolved": "θ unresolved", "theta_at_bound": "θ at its bound"}


def _cw_flag_tag(fit):
    tags = []
    for f in (fit or {}).get("quality_flags") or []:
        t = _CW_FLAG_TAGS.get(f)
        if t and t not in tags:
            tags.append(t)
    return f" ({', '.join(tags)})" if tags else ""


def _cw_annotation(ax, fit, fitmod, drew_mod, style, spec=None, kind=None, mod_declined=None):
    """Frameless θ/C[/χ₀] text box, fontsize font_pt-1, placed by `_place_annotation`. Units come
    from FitResult.units (never hardcoded). One labelled block per fit; the modified-CW block
    (θ, C, χ₀) only when the modified line was drawn AND all three are published (not
    declined, sigma below |value|). A flagged fit's line carries its flag tag; a modified fit
    the analyzer declined says so in one line (`mod_declined` = the flag)."""
    p = (fit or {}).get("params") or {}
    if p.get("C") is None or p.get("theta") is None:
        return
    u = (fit or {}).get("units") or {}
    # One block per fit, labelled by model (same names as the legend): the plain CW's θ/C
    # and the modified CW's θ/C/χ₀ are different fits and must never share a line.
    c_txt = f"C = {p['C']:.3g} {_display_unit(u.get('C', ''))}".rstrip()
    tag = _cw_flag_tag(fit)
    # R9 round 7: a theta flagged out of range is not a measurement -- no number on the figure
    cw_declined = "theta_out_of_range" in ((fit or {}).get("quality_flags") or [])
    # T2: spec.annotation False hides the values; a decline is never hidden (it is not a value)
    values = _acted.flag(spec, "annotation") if spec is not None else True
    if not values:
        lines = (["CW fit declined (θ out of range)"] if cw_declined else [])
        if mod_declined and not (drew_mod and all(_mcw_published(fitmod, k)
                                                  for k in ("C", "theta", "chi0"))):
            lines.append(f"modified CW declined "
                         f"({_CW_FLAG_TAGS.get(mod_declined, mod_declined)})")
        if not lines:
            return None
        cw_declined, drew_mod, mod_declined = True, False, None
        lines = ["\n".join(lines)]
    else:
        lines = (["CW fit declined (θ out of range)"] if cw_declined
                 else [f"CW: θ = {p['theta']:.3g} K, {c_txt}{tag}"])
    mod_shown = False
    if drew_mod and all(_mcw_published(fitmod, k) for k in ("C", "theta", "chi0")):
        pm = (fitmod or {}).get("params") or {}
        um = (fitmod or {}).get("units") or {}
        tag_m = _cw_flag_tag({"quality_flags": [f for f in (fitmod or {}).get("quality_flags")
                                                or [] if not f.startswith("chi0")]})
        # θ alone on the label line, C and χ₀ indented below: one line with all three ran
        # past the right spine of a default-size figure (looked at, 2026-11-15)
        lines.append(f"modified CW: θ = {pm['theta']:.3g} K{tag_m}")
        lines.append(f"    C = {pm['C']:.3g} {_display_unit(um.get('C', ''))}".rstrip())
        lines.append(f"    χ₀ = {pm['chi0']:.3g} {_display_unit(um.get('chi0', ''))}".rstrip())
        mod_shown = True
    elif mod_declined:                       # its parameters are not measurements: say so
        lines.append(f"modified CW declined ({_CW_FLAG_TAGS.get(mod_declined, mod_declined)})")
    fam = {"fontfamily": style.font_family} if style.font_family else {}
    t = ax.text(0.02, 0.98, "\n".join(lines), transform=ax.transAxes, va="top", ha="left",
                fontsize=style.font_pt - 1, gid=ANNOTATION_GID, **fam)
    # Placed in axes coordinates, so it claims no layout space: in layout, its overflow on a
    # narrow GUI grid card collapsed constrained layout and pushed the y label off the canvas.
    t.set_in_layout(False)
    # Wrap variants, least-wrapped first: at a large font (or in a GUI card) the one-line CW
    # block is wider than the panel and ran past the right spine, off the canvas and through
    # an outside-right legend (font 14, looked at 2026-11-15). `_layout_annotation` keeps the
    # first variant that fits on a clear corner, so every figure that already fitted keeps
    # its exact text; nothing clear -> below the axes.
    wrapped = (lines if cw_declined
               else [f"CW: θ = {p['theta']:.3g} K", f"    {c_txt}{tag}"] + lines[1:])
    variants = ["\n".join(lines), "\n".join(wrapped)]
    # below the axes the width is free: one line per fit
    below = ["\n".join(lines[:2])]
    if mod_shown:                               # the modified-CW block: one line, or two
        mod = [lines[1]] + [ln.strip() for ln in lines[2:]]
        below = ["\n".join([lines[0], ", ".join(mod)]),
                 "\n".join([lines[0], ", ".join(mod[:2]) + ",", "    " + ", ".join(mod[2:])])]
    _layout_annotation(t, variants, spec, style, kind, below=below)
    # a GUI card with no free corner: one line naming each fit's theta (the table has the rest)
    compact = (lines[0].split("\n")[0] if not values else
               "CW declined" if cw_declined else f"CW θ = {p['theta']:.3g} K")
    if mod_shown:
        compact += f" · mod. CW θ = {((fitmod or {}).get('params') or {})['theta']:.3g} K"
    _register_annotation_fit(t, variants, below=below, compact=[compact])
    return t


def _cw_fitted_block_suffix(d, style):
    """F5: on a multi-field file, which field block the CW fit used -- ' (100 Oe)' -- so the
    fit line is not read as belonging to whichever series shares its colour. The analyzer
    exports the fitted rows' own field (`data.field`); the label is the nearest held-field
    setpoint among `t_blocks` (the same values the data legend shows). '' on a single-field
    file (label unchanged) or when the field is not in the result (never guessed)."""
    blocks = d.get("t_blocks") or []
    sets = sorted({float(b.get("field_oe")) for b in blocks
                   if b.get("field_oe") is not None and np.isfinite(b.get("field_oe"))})
    if len(sets) < 2:
        return ""
    h = np.asarray(d.get("field") or [], float)
    h = h[np.isfinite(h)]
    if not h.size:
        return ""
    med = float(np.median(h))
    near = min(sets, key=lambda v: abs(v - med))
    from cryosweep_core.plotting.catalog import fmt_field_setpoint
    return f" ({fmt_field_setpoint(near, style.field_unit)})"


def _draw_stored_cw_curves(ax, d, want, style):
    """Draw each fit from the curve the analyzer stored (theta -> top of the data) as ONE
    line: no separate continuation, since the curve itself reaches 1/chi = 0 at its theta.
    The modified fit keeps its dashed grey style -- that marks which model, not an
    extrapolation. Returns (drew_any, drew_modified)."""
    drew_any = drew_mod = False
    cw = d.get("fit_curve") or {}
    if "cw" in want and cw.get("t_grid") and len(cw.get("inv_chi_fit") or []) == len(cw["t_grid"]):
        sfx = _cw_fitted_block_suffix(d, style)
        # F5: on a multi-field figure the fit takes the colour of the block it was fitted to
        fcol = None
        if sfx:
            tag = sfx.strip(" ()")
            fcol = next((l.get_color() for l in ax.lines if l.get_gid() is None
                         and (str(l.get_label()).startswith(tag + " ")
                              or l.get_label() == tag)), None)
        ln = _fit_plot(ax, cw["t_grid"], cw["inv_chi_fit"], style, series_color=fcol,
                       label="Curie-Weiss fit" + sfx + _cw_flag_tag(d.get("fit")))
        fr = (d.get("fit") or {}).get("fit_range") or []
        if len(fr) == 2:                     # F5 / C1: the window the fit used, a light band
            _fit_window_band(ax, float(fr[0]), float(fr[1]))
        drew_any = True
    mc = d.get("fit_modified_curve") or {}
    fm = d.get("fit_modified") or {}
    # D5: drawn only when every parameter of the curve is published
    if ("cw_modified" in want and all(_mcw_published(fm, k) for k in ("C", "theta", "chi0"))
            and mc.get("t_grid")
            and len(mc.get("inv_chi_fit") or []) == len(mc["t_grid"])):
        fr_m = fm.get("fit_range") or []
        lab = "modified CW" + _cw_flag_tag(d.get("fit_modified"))
        if len(fr_m) == 2:
            # C1 (2026-11-22): solid over the window it was fitted on, dotted and lighter
            # outside it, where the curve is the model's extrapolation (said in the legend);
            # the window is the solid part, no second band
            _windowed_model_line(ax, mc["t_grid"], mc["inv_chi_fit"], float(fr_m[0]),
                                 float(fr_m[1]), style, "0.45", lab)
        else:
            _fit_plot(ax, mc["t_grid"], mc["inv_chi_fit"], style, series_color="0.45",
                      label=lab, linestyle="--")
        drew_any = drew_mod = True
    return drew_any, drew_mod


def render_inverse_chi(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "inverse_chi", spec, style)
    _plot_data(ax, results, kind, spec, style, overlay, skip_roles=("fit",))
    _, inv_lbl = _chi_labels(_vsm_is_si(results))
    ann = None                               # the upper-left CW annotation, when one is drawn
    framed = False                           # a stored curve was drawn -> frame y on the data
    if overlay is None and _acted.flag(spec, "fit_line", has=any(
            k in (r.data or {}) for r in results
            for k in ("fit_curve", "fit_modified_curve"))):
        want = _fit_lines_wanted(spec, _INVCHI_FITS)
        annotated = False
        for r in results:
            d = r.data or {}
            fit = d.get("fit") or {}
            p = fit.get("params") or {}
            fitmod = d.get("fit_modified") or {}
            pm = fitmod.get("params") or {}
            if "fit_curve" in d or "fit_modified_curve" in d:
                drew, drew_mod = _draw_stored_cw_curves(ax, d, want, style)
                framed = framed or drew
                mc = d.get("fit_modified_curve") or {}
                declined = (mc.get("reason") if "cw_modified" in want and not mc.get("t_grid")
                            and str(mc.get("reason") or "").endswith(("_unresolved", "_at_bound"))
                            else None)
                if not annotated and "C" in p and "theta" in p:
                    ann = _cw_annotation(ax, fit, fitmod, drew_mod, style, spec, kind,
                                         mod_declined=declined)
                    annotated = True
                continue
            # Results saved before the curves were stored (old JSON, overlays of them): the
            # previous drawing -- fit over the data T plus a dotted continuation to theta.
            T = np.asarray(d.get("temperature") or [], float)
            if not (T.size and "C" in p and "theta" in p):
                continue
            # extrapolation target: through T = 0 to the theta crossing (1/chi = 0 at
            # T = theta) — the intercept the CW annotation already claims in text
            t_lo = float(np.nanmin(T))
            x_end = min(0.0, float(p["theta"]))
            if "cw" in want:
                sfx = _cw_fitted_block_suffix(d, style)
                # F5: on a multi-field figure the fit takes the colour of the block it was
                # fitted to (it used to take C0 = the first, 100 Oe, series' colour while
                # fitting another block). A user fit_color still wins (inside _fit_plot).
                fcol = None
                if sfx:
                    tag = sfx.strip(" ()")
                    fcol = next((l.get_color() for l in ax.lines if l.get_gid() is None
                                 and (str(l.get_label()).startswith(tag + " ")
                                      or l.get_label() == tag)), None)
                ln = _fit_plot(ax, T, (T - p["theta"]) / p["C"], style, series_color=fcol,
                               label="Curie-Weiss fit" + sfx)
                # F5: the window the fit used, from the result's own fit_range
                fr = fit.get("fit_range") or []
                if len(fr) == 2:
                    _fit_window_band(ax, float(fr[0]), float(fr[1]))      # C1
                if t_lo > x_end:
                    Tx = np.linspace(x_end, t_lo, 60)
                    _extrap_plot(ax, Tx, (Tx - p["theta"]) / p["C"], style,
                                 ln.get_color(), (T - p["theta"]) / p["C"])
            drew_mod = False
            # drawn only when every parameter of the curve is PUBLISHED (D5): a declined or
            # sigma-swamped value is not a fit, so no line is drawn from it
            if "cw_modified" in want and all(_mcw_published(fitmod, k)
                                             for k in ("C", "theta", "chi0")):
                with np.errstate(divide="ignore", invalid="ignore"):
                    y = 1.0 / (pm["chi0"] + pm["C"] / (T - pm["theta"]))
                # dashed grey ("0.45") second model; gid='fit' -> excluded from robust view
                lnm = _fit_plot(ax, T, y, style, series_color="0.45", label="modified CW", linestyle="--")
                # the modified-CW curve has a pole below theta (where chi0 + C/(T-theta)
                # crosses 0): never extend past theta itself, where 1/chi -> 0 from above
                xm_end = max(x_end, float(pm["theta"]) + 1e-9)
                if t_lo > xm_end:
                    Tx = np.linspace(xm_end, t_lo, 60)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        ym = 1.0 / (pm["chi0"] + pm["C"] / (Tx - pm["theta"]))
                    _extrap_plot(ax, Tx, ym, style, lnm.get_color(), y)
                drew_mod = True
            if not annotated:                    # one box (first fitted result) — avoid stacking
                ann = _cw_annotation(ax, fit, fitmod, drew_mod, style, spec, kind)
                annotated = True
    if overlay is None and not spec.fit_line:
        # stage C (T2): the value block has its own switch (annotation); with the fit lines
        # off it stays, worded exactly as with the lines on (a modified CW the lines would
        # draw keeps its values; a declined one keeps its decline line)
        want = _fit_lines_wanted(spec, _INVCHI_FITS)
        for r in results:
            d = r.data or {}
            fit = d.get("fit") or {}
            p = fit.get("params") or {}
            fm = d.get("fit_modified") or {}
            if not ("C" in p and "theta" in p):
                continue
            pub = all(_mcw_published(fm, k) for k in ("C", "theta", "chi0"))
            if "fit_curve" in d or "fit_modified_curve" in d:
                mc = d.get("fit_modified_curve") or {}
                would = ("cw_modified" in want and pub and bool(mc.get("t_grid"))
                         and len(mc.get("inv_chi_fit") or []) == len(mc["t_grid"]))
                declined = (mc.get("reason") if "cw_modified" in want and not mc.get("t_grid")
                            and str(mc.get("reason") or "").endswith(("_unresolved",
                                                                      "_at_bound"))
                            else None)
                ann = _cw_annotation(ax, fit, fm, would, style, spec, kind,
                                     mod_declined=declined)
            else:
                ann = _cw_annotation(ax, fit, fm, "cw_modified" in want and pub, style, spec,
                                     kind)
            break
    if framed:
        # A curve carried out to the top of the data can overshoot it, and its start at
        # 1/chi = 0 lies below the data: frame y on the data AND zero (owner call 2026-10-01,
        # as for Cp(T)); x keeps autoscaling so a negative theta stays in view.
        _frame_y_on_data(ax, kind, spec, include_zero=True)
    _finish(ax, kind, spec, style, "Temperature (K)", inv_lbl)
    # The CW annotation is pinned at axes upper-left with ax.text, and matplotlib's legend
    # placement scores DATA artists only — text is invisible to it. On a real multi-field M(T)
    # (one legend entry per held field plus the two fit lines) "best" lands the legend straight
    # on top of the annotation, leaving both unreadable. Re-place it only when the two text
    # blocks ACTUALLY overlap, the same rule as the rho(T) dodge: every figure whose legend was
    # already clear — including the pinned single-curve oracles — stays byte-identical.
    if ann is not None:
        _install_legend_dodge(fig, ax, ann)
    return fig

def render_vsm_moment_t(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "vsm_moment_t", spec, style)
    _plot_data(ax, results, kind, spec, style, overlay)
    _finish(ax, kind, spec, style, "Temperature (K)", "Moment (μ_B/f.u.)")
    return fig

def _plot_marker_series(ax, r, s, style, spec, kind_key, color, linestyle=None):
    """Draw one marker(+optional connect) series on `ax` with a forced colour; returns the
    Line2D. Mirrors _plot_data's per-series styling for the twin-axis composite. `linestyle`
    (PQ-3 Task 4 ramp split) overrides the connected line style when connect is on."""
    x, y = np.asarray(s.x, float), np.asarray(s.y, float)
    connect = eff_connect(style, spec) \
        and kind_key in _CONNECT_KINDS
    if connect and x.size:
        x, y = _connect_sort(x, y)
    ls = "-" if connect else "none"
    if connect and linestyle:
        ls = linestyle
    kw = dict(marker=style.marker, ls=ls,
              ms=eff_marker_size(style), color=color, label=series_label(r, s))
    if connect:
        kw["lw"] = style.line_width
    if style.edge_color is not None:
        kw["markeredgecolor"] = style.edge_color
    if style.edge_width is not None:
        kw["markeredgewidth"] = style.edge_width
    return ax.plot(x, y, **kw)[0]


def render_vsm_chi_t(results, spec=None, style=None, overlay=None):
    """χ (left, C0) + χ⁻¹ (right twin, C3) vs T — PQ-3 Item 2. Twin axis only when both the χ
    (key "curve") and the "inv_chi" series are selected; deselecting inv_chi ⇒ plain single-axes
    χ exactly as before (no dead right spine). Overlay (file comparison) ⇒ single-axes fallback
    drawing only the χ series (PQ-2 convention)."""
    results, kind, spec, style, fig, ax = _setup(results, "vsm_chi_t", spec, style)
    is_si = _vsm_is_si(results)
    chi_lbl, inv_lbl = _chi_labels(is_si)
    if overlay is not None:
        # single-axes fallback: draw only χ (drop inv_chi via a filtered view of the kind)
        chi_kind = dataclasses.replace(
            kind, series=lambda r, _k=kind, field_unit="Oe": [
                s for s in _k.series(r, field_unit=field_unit) if s.role != "inv_chi"])
        _plot_data(ax, results, chi_kind, spec, style, overlay)
        _finish(ax, kind, spec, style, "Temperature (K)", chi_lbl)
        return fig
    selected = [(r, s) for r in results for s in select_series(kind.series(r, field_unit=style.field_unit), spec)]
    if not selected:
        raise NothingToPlot(f"no series selected for kind {kind.key}")
    chi_items = [(r, s) for (r, s) in selected if s.role != "inv_chi"]
    inv_items = [(r, s) for (r, s) in selected if s.role == "inv_chi"]
    if not (chi_items and inv_items):
        # single axes: whichever set is selected, drawn exactly as the legacy path
        _plot_data(ax, results, kind, spec, style, overlay)
        _finish(ax, kind, spec, style, "Temperature (K)",
                chi_lbl if chi_items else inv_lbl)
        return fig
    # --- twin axes: χ left (C0), χ⁻¹ right (C3) ---
    fam = {"fontfamily": style.font_family} if style.font_family else {}
    label_sz = style.label_size if style.label_size is not None else style.font_pt
    handles, labels = [], []
    # χ (left) all C0, χ⁻¹ (right) all C3 — one colour per quantity even when ramp-split
    # into ↑/↓ series (PQ-3 Task 4); the ramp is encoded by linestyle, not colour.
    for r, s in chi_items:
        ln = _plot_marker_series(ax, r, s, style, spec, kind.key, "C0",
                                 linestyle=getattr(s, "linestyle", None))
        handles.append(ln); labels.append(series_label(r, s))
    ax.set_ylabel(chi_lbl, color="C0", fontsize=label_sz, **fam)
    ax.tick_params(axis="y", colors="C0")
    ax.spines["left"].set_color("C0")
    tax = _twin_axis(ax, style, "C3")
    for r, s in inv_items:
        ln = _plot_marker_series(tax, r, s, style, spec, kind.key, "C3",
                                 linestyle=getattr(s, "linestyle", None))
        handles.append(ln); labels.append(series_label(r, s))
    tax.set_ylabel(inv_lbl, color="C3", fontsize=label_sz, **fam)
    ax.set_xscale(spec.xscale if spec.xscale is not None else kind.default_xscale)
    if spec.xmin is not None or spec.xmax is not None:
        ax.set_xlim(left=spec.xmin, right=spec.xmax)
    ax.set_xlabel("Temperature (K)", fontsize=label_sz, **fam)
    _draw_reference_lines(ax, spec)
    _tick_font(ax, style)
    if spec.title:
        title_sz = style.title_size if style.title_size is not None else style.font_pt
        ax.set_title(spec.title, fontsize=title_sz, **fam)
    _apply_robust_view(ax, spec, style)      # per-axis robust view (PQ-2 composite rule)
    _apply_robust_view(tax, spec, style)
    _apply_frame(ax, style, spec)
    _merged_legend(ax, handles, labels, style, spec)
    return fig

def render_vsm_chi_t_product(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "vsm_chi_t_product", spec, style)
    _plot_data(ax, results, kind, spec, style, overlay)
    _finish(ax, kind, spec, style, "Temperature (K)", "χT (emu·K/mol·Oe)")
    return fig


def _field_axis_label(prefix, style):
    """'{prefix} (Oe)' vs '{prefix} (T)' from the display unit. style may be None -> Oe."""
    unit = getattr(style, "field_unit", "Oe") if style is not None else "Oe"
    return f"{prefix} ({unit})"


def _mh_xlabel(style):
    return _field_axis_label("Magnetic Field", style)


_MH_YLABEL = "Moment (μ_B/f.u.)"         # moment uses moment_per_fu convention
_MH_ZOOM_FRAC = 0.10                      # low-field zoom half-width = 10% of max|field|


def _mh_group_label(group):
    """'{T}K' group tag -> a '{T:.1f} K' legend label; falls back to the raw tag if unparseable."""
    try:
        return f"{float(group[:-1]):.1f} K"
    except (ValueError, IndexError):
        return group


def render_vsm_mh(results, spec=None, style=None, overlay=None):
    """M(H) hysteresis: full-range main panel + a low-field zoom companion panel
    (PQ-3 Task 2). Connected line+markers, categorical colour per T group (shared across
    both panels), H=0/M=0 reference lines on both panels, one legend of T labels. spec
    xmin/xmax apply to the MAIN panel only; the zoom panel is always ±10% of max|field|.
    Overlay (file comparison) falls back to a single main-panel axes (PQ-2 convention)."""
    if overlay is not None:
        results, kind, spec, style, fig, ax = _setup(results, "vsm_mh", spec, style)
        ax.axvline(0, color="black", lw=0.8, gid="refline")
        ax.axhline(0, color="black", lw=0.8, gid="refline")
        _plot_data(ax, results, kind, spec, style, overlay)
        _finish(ax, kind, spec, style, _mh_xlabel(style), _MH_YLABEL)
        return fig

    spec = spec or PlotSpec(); style = style or GlobalStyle()
    kind = _KIND["vsm_mh"]
    results = _as_list(results)

    plotted = []
    for r in results:
        for s in select_series(kind.series(r, field_unit=style.field_unit), spec):
            plotted.append((r, s))
    if not plotted:
        raise NothingToPlot(f"no series selected for kind {kind.key}")

    # distinct T groups (first-appearance order) -> one colour + one legend entry each
    groups = []
    for _, s in plotted:
        if s.group not in groups:
            groups.append(s.group)
    gcolor = _group_color_map(groups, style)

    connect = eff_connect(style, spec)

    # zoom half-width from the selected loops' max |field| (constant 10% of it)
    maxabs = 0.0
    for _, s in plotted:
        xa = np.abs(np.asarray(s.x, float))
        xa = xa[np.isfinite(xa)]
        if xa.size:
            maxabs = max(maxabs, float(xa.max()))
    zoom_half = _MH_ZOOM_FRAC * maxabs

    _, _, spec, style, fig, axes = _setup_panels(results, "vsm_mh", spec, style, 2)
    main_ax, zoom_ax = axes

    fam = {"fontfamily": style.font_family} if style.font_family else {}
    label_sz = style.label_size if style.label_size is not None else style.font_pt
    title_sz = style.title_size if style.title_size is not None else style.font_pt

    for ax in axes:
        ax.axvline(0, color="black", lw=0.8, gid="refline")   # H = 0
        ax.axhline(0, color="black", lw=0.8, gid="refline")   # M = 0
        for _, s in plotted:
            kw = dict(marker=style.marker, ms=eff_marker_size(style),
                      color=gcolor[s.group], label="_nolegend_")
            if connect:
                kw["ls"] = "-"; kw["lw"] = style.line_width   # row-order preserved (no x-sort)
            else:
                kw["ls"] = "none"
            if style.edge_color is not None:
                kw["markeredgecolor"] = style.edge_color
            if style.edge_width is not None:
                kw["markeredgewidth"] = style.edge_width
            ax.plot(s.x, s.y, **kw)
        ax.set_xscale(spec.xscale if spec.xscale is not None else kind.default_xscale)
        ax.set_yscale(spec.yscale if spec.yscale is not None else kind.default_yscale)
        ax.set_xlabel(_mh_xlabel(style), fontsize=label_sz, **fam)
        _draw_reference_lines(ax, spec)
        _tick_font(ax, style)
        if ax is main_ax:
            if spec.xmin is not None or spec.xmax is not None:
                ax.set_xlim(left=spec.xmin, right=spec.xmax)
            if spec.ymin is not None or spec.ymax is not None:
                ax.set_ylim(bottom=spec.ymin, top=spec.ymax)
            # Cap x-tick count so wide 6-digit field labels (e.g. 50000 / 100000) don't collide
            # on the narrow half-width main panel. The panel is only ~1.24 in wide (two panels in
            # a 90 mm figure), which fits ~2 six-digit labels; nbins=5 (spec's first suggestion)
            # and even 3 overlap on the real VSM_N ±136 kOe range (measured), so a tighter cap is
            # the working equivalent. nice steps keep round ticks; composes with the thousands
            # FuncFormatter set by _apply_frame (locator + formatter are independent). Zoom panel
            # keeps its own auto locator (its ±10% window is already sparse).
            ax.xaxis.set_major_locator(MaxNLocator(nbins=2, steps=[1, 2, 2.5, 5, 10]))
        else:
            ax.set_title("low field", fontsize=title_sz, **fam)
            if zoom_half > 0:
                ax.set_xlim(-zoom_half, zoom_half)
                # symmetric -z, 0, +z ticks: the auto locator put 5-7 labels on a ~25 mm
                # panel and they ran together ("-0.50.0 0.5"; figure request 5)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=2, steps=[1, 2, 2.5, 5, 10],
                                                       symmetric=True))
        _apply_robust_view(ax, spec, style)
        if ax is zoom_ax and zoom_half > 0:
            # KNOWN-ISSUES #13: a zoom panel must zoom in y too. It used to inherit the
            # full-range autoscale (0-0.55 µ_B on the multifield example) while its own
            # window held 0-0.06, leaving the panel ~80% empty. Fit the y-view to the data
            # INSIDE the ±10% window, padded like the robust view. AFTER _apply_robust_view,
            # which scores the lines' FULL ydata and would re-frame the whole loop.
            wy = []
            for _, s in plotted:
                sx = np.asarray(s.x, float); sy = np.asarray(s.y, float)
                m = np.isfinite(sx) & np.isfinite(sy) & (np.abs(sx) <= zoom_half)
                wy.append(sy[m])
            wy = np.concatenate(wy) if wy else np.array([])
            if wy.size:
                wlo, whi = float(wy.min()), float(wy.max())
                pad = _ROBUST_PAD * (whi - wlo) if whi > wlo else max(abs(whi), 1e-12) * 0.1
                ax.set_ylim(wlo - pad, whi + pad)
        _apply_frame(ax, style, spec)

    main_ax.set_ylabel(_MH_YLABEL, fontsize=label_sz, **fam)

    handles = [Line2D([], [], ls=("-" if connect else "none"), marker=style.marker,
                      color=gcolor[g], ms=eff_marker_size(style),
                      label=_mh_group_label(g)) for g in groups]
    legend_sz = style.legend_size if style.legend_size is not None else style.font_pt - 1
    legend_prop = {"size": legend_sz}
    if style.font_family:
        legend_prop["family"] = style.font_family
    _draw_legend(main_ax, legend_prop, style, spec, handles)
    for ax in axes:
        _thin_colliding_xticks(ax)
    return fig


def _thin_colliding_xticks(ax, gap_pt=2.0):
    """Drop x ticks until the visible labels no longer run together: every tick, then every
    other one (keeping 0 when it is a tick), then the two ends, then 0 alone. Measured on the
    drawn labels -- a narrow M(H) panel holds two or three 6-digit field labels (figure request 5)."""
    if ax.get_xscale() != "linear":
        return
    fig = ax.get_figure()
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    lo, hi = sorted(ax.get_xlim())
    vals = [v for v in ax.get_xticks() if lo <= v <= hi]
    if len(vals) < 2:
        return
    gap = gap_pt * fig.dpi / 72.0

    def _clear(vs):
        ax.xaxis.set_major_locator(FixedLocator(vs))
        bbs = sorted((t.get_window_extent(rend) for t in ax.get_xticklabels()
                      if t.get_text() and lo <= t.get_position()[0] <= hi), key=lambda b: b.x0)
        return all(a.x1 + gap <= b.x0 for a, b in zip(bbs, bbs[1:]))

    loc = ax.xaxis.get_major_locator()
    try:
        if _clear(vals):
            return
    finally:
        ax.xaxis.set_major_locator(loc)
    i0 = next((i for i, v in enumerate(vals) if abs(v) < 1e-12), 0)
    every_other = [v for i, v in enumerate(vals) if (i - i0) % 2 == 0]
    for vs in (every_other, [vals[0], vals[-1]], [vals[i0]]):
        if len(vs) and _clear(vs):
            return
    ax.xaxis.set_major_locator(FixedLocator([vals[i0]]))

# ---- Heat capacity renderers ----
_SPIN_FLUCT_KEYS = ("spin_fluct_noninteracting", "spin_fluct_weak")


def _hc_lowt_annotation(ax, d, style, spec=None, kind=None):
    """Frameless γ/β/θ_D text box (corner chosen by `_place_annotation`), matching _cw_annotation
    pattern. θ_D renders as 'n/a' when non-finite or the chosen model is spin-fluctuation
    (β is not a lattice property there, so θ_D is undefined)."""
    fit = d.get("fit") or {}
    p = fit.get("params") or {}
    gamma = p.get("gamma")
    beta = p.get("beta")
    theta_D = p.get("theta_D")
    if gamma is None or beta is None:
        return
    # T2/T3: spec.annotation False hides the block, its WINDOW-SENSITIVE spread lines with it;
    # a decline-like flag stays as one short line (physics rule, like the CW decline line):
    # the fit is still drawn, so its verdict must travel with the figure (verify round 1, S6)
    if spec is not None and not _acted.flag(spec, "annotation"):
        qf0 = set(fit.get("quality_flags") or [])
        marks = (["γ unphysical"] if "gamma_negative" in qf0 else []) + (
            ["window-sensitive"] if any(
                f in qf0 and d.get(k) is not None
                for f, k in (("gamma_window_sensitive", "gamma_spread"),
                             ("theta_D_window_sensitive", "theta_D_spread_k"))) else [])
        if not marks:
            return
        txt = " · ".join(marks) + " (see JSON)"
        fam = {"fontfamily": style.font_family} if style.font_family else {}
        t = ax.text(0.02, 0.98, txt, transform=ax.transAxes, va="top", ha="left",
                    fontsize=style.font_pt - 1, gid=ANNOTATION_GID, **fam)
        t.set_in_layout(False)
        _layout_annotation(t, [txt], spec, style, kind, below=[txt])
        _register_annotation_fit(t, [txt], below=[txt], compact=[txt])
        return t
    # A flagged value carries its verdict onto the figure — the artifact that travels into
    # a talk without the status bar. The value stays (it IS what was measured; this is not
    # the decline case), the tag rides its own line, Tc "(low confidence)" idiom.
    gamma_tag = " (unphysical)" if "gamma_negative" in (fit.get("quality_flags") or []) else ""
    lines = [f"γ = {gamma:.1e} J/mol·K²{gamma_tag}", f"β = {beta:.1e} J/mol·K⁴"]
    spin = d.get("model") in _SPIN_FLUCT_KEYS
    if theta_D is None or not np.isfinite(theta_D) or spin:
        lines.append("θ_D = n/a")
    else:
        lines.append(f"θ_D = {theta_D:.3g} K")
    # Low-T fit-window ladder (review D3b): a window-sensitive value says so on the figure,
    # with how far the window moves it -- a spread, labelled as one, not a ± (Arrhenius idiom,
    # wrapped: one line clips at the default 90 mm canvas).
    # Each flagged value is quoted with its statistical σ AND its window spread, side by side
    # and labelled -- never merged ("θ_D = 227 ± 3 K (window spread 5 K)").
    qf = set(fit.get("quality_flags") or [])
    sig = fit.get("sigma") or {}
    one, two = [], []
    narrow = {}             # HC2S: symbol -> (head line, spread line) of a flagged value
    for flag, key, sym, pkey, fmt_, unit in (
            ("gamma_window_sensitive", "gamma_spread", "γ", "gamma", "{:.1e}", "J/mol·K²"),
            ("theta_D_window_sensitive", "theta_D_spread_k", "θ_D", "theta_D", "{:.3g}", "K")):
        if flag not in qf or d.get(key) is None:
            continue
        val, s_ = p.get(pkey), sig.get(pkey)
        head = f"  {sym} = {fmt_.format(val)}" if val is not None and np.isfinite(val)             else f"  {sym}"
        if s_ is not None and np.isfinite(s_):
            head += f" ± {fmt_.format(s_)}"
        tail = f"(window spread {fmt_.format(d[key])} {unit})"
        one.append(f"{head} {unit} {tail}")
        two += [f"{head} {unit}", f"    {tail}"]
        narrow[sym] = (f"{head.strip()} {unit}", f"  {tail}")
    fam ={"fontfamily": style.font_family} if style.font_family else {}
    t = ax.text(0.02, 0.98, "\n".join(lines), transform=ax.transAxes, va="top", ha="left",
                fontsize=style.font_pt - 1, gid=ANNOTATION_GID, **fam)
    t.set_in_layout(False)
    hdr = ["WINDOW-SENSITIVE (± is σ, statistical;", "spread is across fit windows):"]
    if one:
        variants = ["\n".join(lines + hdr + one), "\n".join(lines + hdr + two)]
    else:
        variants = ["\n".join(lines)]
    t.set_text(variants[0])
    flat = ["\n".join([", ".join(lines).replace(":, ", ": ", 1)] + ([hdr[0] + " " + hdr[1]] + one if one else []))]
    # HC2S (O8P): below the axes on a narrow canvas, where `flat` is too wide, the stacked
    # variants repeat each flagged value (its plain line, then again with σ and spread): 9
    # lines with two flags collapsed the plot at 60x50 mm. The narrow form quotes each value
    # ONCE -- a flagged one with its σ, its window spread on the next line (side by side and
    # labelled, never merged) -- and the WINDOW-SENSITIVE line says which is which.
    if narrow:
        bodies = ([], [], [])   # the γ verdict on its value line / its spread line / its own
        for ln_ in lines:
            sym = ln_.split(" = ", 1)[0]
            if sym in narrow:
                h_, sp_ = narrow[sym]
                tag = gamma_tag.strip()[1:-1] if sym == "γ" and gamma_tag else ""
                bodies[0].extend([h_ + (f" ({tag})" if tag else ""), sp_])
                bodies[1].extend([h_, f"  ({tag}; {sp_.strip()[1:]}" if tag else sp_])
                bodies[2].extend([h_, f"  ({tag})", sp_] if tag else [h_, sp_])
            else:
                for b_ in bodies:
                    b_.append(ln_)
        # the explanation CLOSES the values (after them, no colon: the stacked block's
        # "...):" header introduces lines that here come before it)
        close = (["WINDOW-SENSITIVE · ± is σ (statistical), spread across fit windows"],
                 ["WINDOW-SENSITIVE · ± is σ (statistical),", "spread is across fit windows"])
        hc2s = list(dict.fromkeys("\n".join(b_ + l_) for b_ in bodies for l_ in close))
        t._cryosweep_below_looks = {v_: "HC2S" for v_ in hc2s}
        t._cryosweep_below_first = list(flat)   # the one-line-per-group form keeps priority
        flat = flat + hc2s
        # ... and where even that squeezes the plot (`_annotation_below_axes`): the values
        # and the verdict, the σ and the window spreads pointed to (never dropped silently)
        verdict = "WINDOW-SENSITIVE (σ and window spread: see JSON)"
        # last level, the --no-annotation one-liner: the verdicts only, the values pointed to
        marks = (["γ unphysical"] if gamma_tag else []) + ["window-sensitive"]
        t._cryosweep_below_short = [
            ["\n".join([", ".join(lines), verdict]),
             "\n".join(lines + [verdict]),
             "\n".join(lines + ["WINDOW-SENSITIVE", "(σ and window spread: see JSON)"])],
            [" · ".join(marks) + " (see JSON)", " · ".join(marks) + "\n(see JSON)"]]
    _layout_annotation(t, variants, spec, style, kind, below=flat)
    # a GUI card with no free corner: one line, the window verdict kept (the table has the σ)
    compact = f"γ = {gamma:.1e} J/mol·K²{gamma_tag}" + (
        "" if theta_D is None or not np.isfinite(theta_D) or spin else f" · θ_D = {theta_D:.3g} K")
    if one:
        compact += " · WINDOW-SENSITIVE"
    _register_annotation_fit(t, variants, below=flat, compact=[compact])
    return t


def _hc_fit_window_shade(ax, values):
    """Light vertical shade over [min, max] of the windowed x-values (T² for cp_over_t, T for
    the linear kind), marking the fitted low-T region. gid='refline' so it is excluded from the
    robust-view autoscale union."""
    v = np.asarray(values or [], float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return
    lo, hi = float(v.min()), float(v.max())
    if hi > lo:
        ax.axvspan(lo, hi, alpha=0.1, color="0.5", gid="refline", zorder=0)


def _lowt_fit_declined(f) -> bool:
    """A low-T fit counts as declined (D4) when it failed, or when any parameter is declined
    for a reason other than "undefined by definition" (theta_D of a non-lattice model, or at
    beta <= 0, is named in declined_reasons and does not decline the fit)."""
    if not f.get("ok"):
        return True
    reasons = f.get("declined_reasons") or {}
    return any(nm not in reasons for nm in (f.get("declined") or []))


# How the analyzer picks the low-T model (fitting.heat_capacity.fit_lowt_models): the simplest
# model whose R^2 clears the parsimony threshold, else the best adjusted R^2. No AICc there.
_LOWT_SELECTION_WORDING = "selected by analysis"   # short: a longer legend label collapses the legend into a margin note and narrows the axes under the fit block


def _selected_lowt_fit(d, want):
    """D4b: (the fit the ANALYSIS selected, criterion wording), or (None, None) when it selected
    none, or declined it, or it is not among the wanted models. The line drawn and the
    gamma/beta/theta_D the text block prints are then always the same fit."""
    key = d.get("model") or (d.get("fit") or {}).get("model")
    f = next((f for f in (d.get("lowt_fits") or []) if f.get("key") == key), None)
    if f is None or key not in want or _lowt_fit_declined(f):
        return None, None
    return f, _LOWT_SELECTION_WORDING


def _cp_fit_note(ax, style, text):
    fam = {"fontfamily": style.font_family} if style.font_family else {}
    ax._add_text(_FitNote(0.0, 1.015, text[0], variants=list(text), transform=ax.transAxes,
                          va="bottom", ha="left", fontsize=max(style.font_pt - 2, 7),
                          color="0.3", gid="cp_fit_note", **fam))


def render_cp_over_t(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "cp_over_t", spec, style)
    _plot_data(ax, results, kind, spec, style, overlay)
    if overlay is None:
        _acted.mark("spec.cp_fits")             # D4: the low-T fit selection is honoured
    if overlay is None and spec.cp_fits != "none" and _acted.flag(
            spec, "fit_line", has=any(f.get("ok") for r in results
                                      for f in ((r.data or {}).get("lowt_fits") or []))):
        want = _fit_lines_wanted(spec, _LOWT_FIT_KEYS)
        for r in results:
            fits = (r.data or {}).get("lowt_fits") or []
            best = crit = None
            if spec.cp_fits == "best":                 # D4b: the fit the analysis selected
                best, crit = _selected_lowt_fit(r.data or {}, want)
                if best is None:
                    if any(f.get("key") in want for f in fits):
                        _cp_fit_note(ax, style, ("no fit drawn: every low-T fit declined",
                                                 "every fit declined"))
                    continue
            for mfit in fits:
                if not mfit.get("ok") or mfit.get("key") not in want:
                    continue
                if best is not None and mfit is not best:
                    continue
                x = np.asarray(mfit.get("t2_grid") or [], float)
                y = np.asarray(mfit.get("cp_over_t_fit") or [], float)
                if x.size and y.size == x.size:
                    color, ls = _LOWT_FIT_STYLE.get(mfit["key"], (None, "-"))
                    r2 = mfit.get("r2")
                    label = f'{mfit.get("label", mfit["key"])} (R²={r2:.3f})' if r2 is not None else mfit.get("label")
                    if best is not None:
                        label = f"{label}, {crit}"
                    ln = _fit_plot(ax, x, y, style, series_color=color, label=label, linestyle=ls)
                    # continue the model to T² = 0: the intercept IS gamma, the number the
                    # annotation prints (incl. a negative/unphysical one — the reader must
                    # see the crossing the flag talks about, not just be told of it)
                    fn = _LOWT_FUNCS.get(mfit["key"]); prm = mfit.get("params") or {}
                    x_lo = float(x.min())
                    if fn is not None and prm and x_lo > 0.0:
                        xg = np.linspace(0.0, x_lo, 40)
                        _extrap_plot(ax, xg, fn(xg, prm), style, ln.get_color(), y)
    if overlay is None and results:
        d0 = results[0].data or {}
        if spec.fit_window_shade:      # opt-in (owner: useful, but OFF by default)
            _hc_fit_window_shade(ax, d0.get("t_squared"))
        _hc_lowt_annotation(ax, d0, style, spec, kind)
    _finish(ax, kind, spec, style, "T² (K²)", "Cp/T (J/mol·K²)")
    return fig

def _frame_y_on_data(ax, kind, spec, include_zero=False):
    """Frame the y-axis on the measured data (and reference lines), not on fit curves.

    A heat-capacity curve is drawn beyond its fit window (0 K to the highest data T), and a
    fit to a narrow window can overshoot the data there by 2x — plain autoscale would then
    squeeze the measurement into half the panel. Owner call 2026-09-30: keep the axis on the
    data and let the curve run off the frame; the user can widen the axis when needed. Call
    BEFORE _finish, so a user ymin/ymax (applied there) and the robust view still win; with
    only one user limit, the other end is still framed on the data. Log y is framed the
    same way, in decades: there the curve's approach to Cp(0) = 0 would otherwise add
    empty decades below the data. `include_zero` (linear y only) also keeps y = 0 on the
    frame -- for 1/chi, where each fit curve starts at 1/chi = 0."""
    if spec.ymin is not None and spec.ymax is not None:
        return
    log = (spec.yscale if spec.yscale is not None else kind.default_yscale) == "log"
    dy = [np.asarray(ln.get_ydata(), float) for ln in ax.lines
          if ln.get_gid() is None or ln.get_gid() == "refline"]
    dy = np.concatenate(dy) if dy else np.array([])
    dy = dy[np.isfinite(dy) & (dy > 0)] if log else dy[np.isfinite(dy)]
    if not dy.size:
        return
    dlo, dhi = float(dy.min()), float(dy.max())
    if log:
        span = np.log10(dhi / dlo)
        f = 10 ** (_ROBUST_PAD * span) if span > 0 else 10 ** 0.1
        lo, hi = dlo / f, dhi * f
    else:
        pad = _ROBUST_PAD * (dhi - dlo) if dhi > dlo else max(abs(dhi), 1e-12) * 0.1
        lo, hi = dlo - pad, dhi + pad
        if include_zero:
            lo, hi = min(0.0, lo), max(0.0, hi)
    # a lone user limit beyond the data's far end cannot be framed against: leave it alone
    if (spec.ymin is not None and spec.ymin >= hi) or (spec.ymax is not None and spec.ymax <= lo):
        return
    ax.set_ylim(lo, hi)


def render_cp_vs_t(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "cp_vs_t", spec, style)
    _plot_data(ax, results, kind, spec, style, overlay)
    if overlay is None and _acted.flag(spec, "fit_line", has=any(
            ((r.data or {}).get("full_fit") or {}).get("ok") for r in results)):
        for r in results:
            ff = (r.data or {}).get("full_fit") or {}
            if not ff.get("ok"):
                continue
            x = np.asarray(ff.get("t_grid") or [], float)
            y = np.asarray(ff.get("cp_fit") or [], float)
            if x.size and y.size == x.size:
                r2 = ff.get("r2")
                label = f"Debye-Einstein (R²={r2:.3f})" if r2 is not None else "Debye-Einstein"
                _fit_plot(ax, x, y, style, label=label)
        _frame_y_on_data(ax, kind, spec)
    _finish(ax, kind, spec, style, "Temperature (K)", "Cp (J/mol·K)")
    return fig

_FULL_CP_FIT_COLOR = "#d62728"       # solid-red Debye-Einstein overlay (journal target)


def _add_lowt_inset(ax, d, spec, style):
    """Low-T (0→~10 K) inset: the ≤10 K Cp(T) subset as open squares + the chosen low-T fit
    line evaluated over that range. Self-contained — draws on its own `ax.inset_axes` panel
    (excluded from constrained layout, so the global frame/layout is untouched). Returns the
    inset axis, or None when there is no low-T data."""
    T = np.asarray(d.get("temperature") or [], float)
    cp = np.asarray(d.get("cp") or [], float)
    m = np.isfinite(T) & np.isfinite(cp)
    T, cp = T[m], cp[m]
    if T.size == 0:
        return None
    if not _acted.flag(spec, "lowt_inset"):    # gap fix (stage C): as on rho(T) / kappa(T)
        return None
    iax = _lowt_inset_axes(ax, spec, style)    # measured corner, or dropped-with-note (None)
    if iax is None:
        return None
    iax.plot(T, cp, marker="s", markerfacecolor="none", ls="none",
             ms=max(eff_marker_size(style) - 1.0, 2.0), color="0.2",
             markeredgewidth=(style.edge_width if style.edge_width is not None else 0.8))
    # chosen low-T fit (cp = (Cp/T)·T), reconstructed from its Cp/T-vs-T² grid
    model = d.get("model")
    lf = next((f for f in (d.get("lowt_fits") or [])
               if f.get("key") == model and f.get("ok")), None)
    if lf and lf.get("t2_grid") and lf.get("cp_over_t_fit"):
        t2 = np.asarray(lf["t2_grid"], float)
        cot = np.asarray(lf["cp_over_t_fit"], float)
        good = np.isfinite(t2) & (t2 >= 0) & np.isfinite(cot)
        Tg = np.sqrt(t2[good])
        iax.plot(Tg, cot[good] * Tg, ls="-", color=_FULL_CP_FIT_COLOR, lw=style.line_width)
    insz = inset_font_pt(style)
    _inset_ticks(iax, style, insz)
    # no x-label (figure request 5): at >= 7 pt "T (K)" dropped onto the host's x tick labels;
    # the host axis already reads "Temperature (K)" (the rho/kappa insets made the same call)
    iax.set_ylabel("Cp (J/mol·K)", fontsize=insz, labelpad=1, **_fam(style))
    for sp in iax.spines.values():
        sp.set_linewidth(0.5)
    return iax


def render_hc_full_cp_t(results, spec=None, style=None, overlay=None):
    """PQ-5 Task 5 headline journal figure. Full Cp(T) vs T: open-square data (colour-by-field
    viridis when >1 field group), a solid-red Debye-Einstein fit overlay (when full_fit ok), a
    labelled dashed Dulong–Petit line at 3nR (only when n_atoms is known), and a low-T inset
    (≤10 K data + chosen low-T fit). Overlay/file-comparison mode falls back to the generic
    marker plot."""
    results, kind, spec, style, fig, ax = _setup(results, "hc_full_cp_t", spec, style)
    if overlay is not None:
        _plot_data(ax, results, kind, spec, style, overlay)
        _finish(ax, kind, spec, style, "Temperature (K)", "Cp (J/mol·K)")
        return fig

    plotted = []
    for r in results:
        for s in select_series(kind.series(r, field_unit=style.field_unit), spec):
            plotted.append((r, s))
    if not plotted:
        raise NothingToPlot(f"no series selected for kind {kind.key}")
    data_items = [(r, s) for (r, s) in plotted if s.role != "fit"]
    fit_items = [(r, s) for (r, s) in plotted if s.role == "fit"]

    # colour-by-field (viridis) when >1 data group; else a single colour
    groups = []
    for _, s in data_items:
        if s.group not in groups:
            groups.append(s.group)
    multi = len(groups) > 1
    if multi:
        cmap_name = style.colormap or "viridis"
        cols = _cmap_colors(cmap_name, len(groups), style.colormap_reverse) or []
        if cmap_name in ("viridis", "viridis_r"):
            _look(fig, "V1C")                   # open squares: viridis without its pale end
        gcolor = {g: cols[i] for i, g in enumerate(groups)} if cols else {}
    else:
        gcolor = {}
    for r, s in data_items:
        color = gcolor.get(s.group) if multi else style.color
        kw = dict(marker="s", markerfacecolor="none", ls="none",
                  ms=eff_marker_size(style), label=series_label(r, s))
        if color is not None:
            kw["color"] = color
        if style.edge_width is not None:
            kw["markeredgewidth"] = style.edge_width
        ax.plot(np.asarray(s.x, float), np.asarray(s.y, float), **kw)
    # solid-red Debye-Einstein overlay (role='fit' -> gid='fit', excluded from robust view)
    for r, s in fit_items:
        ax.plot(np.asarray(s.x, float), np.asarray(s.y, float), ls="-",
                color=_FULL_CP_FIT_COLOR, lw=style.line_width, gid="fit",
                label=series_label(r, s))

    # Dulong–Petit line at 3nR (only when n_atoms known)
    d0 = (results[0].data or {}) if results else {}
    if d0.get("n_atoms_available"):
        dp = dulong_petit_limit(d0.get("n_atoms"))
        if dp is not None:
            ax.axhline(dp, ls="--", color="0.4", lw=1.0, gid="refline")
            # Label at the LEFT edge (small x-fraction) near the DP line rather than in the
            # legend, so it can't collide with the low-T inset that sits at the lower-right.
            ax.text(0.02, dp, "Dulong–Petit", transform=ax.get_yaxis_transform(),
                    va="top", ha="left", fontsize="small", gid="refline-label:h")

    _hc_iax = _add_lowt_inset(ax, d0, spec, style)
    _frame_y_on_data(ax, kind, spec)
    _finish(ax, kind, spec, style, "Temperature (K)", "Cp (J/mol·K)")
    # loc='best' cannot see the inset (a separate Axes); at 12pt+ the legend lands under
    # it. Conditional on real overlap, so the 9 pt gallery render is untouched.
    _legend_clear_of_inset(ax, _hc_iax)
    return fig

def render_hc_entropy_vs_t(results, spec=None, style=None, overlay=None):
    """PQ-5 Task 4 (+ task-9 twin-axis vizfix): entropy S(T). Total S (solid) on the LEFT axis,
    full-range ylim so the cumulative headline curve is never clipped. When magnetic entropy is
    MEANINGFULLY resolved (see gate below), the magnetic S (dashed) + the Rln(2J+1) reference
    line move onto a right-hand TWIN axis auto-scaled to the magnetic data, so the approach to
    the Rln plateau is readable even on lattice-dominated samples (where S_magnetic ~ 0 sits
    thousands of times below S_total and would otherwise collapse into an invisible bottom band).

    Meaningful-magnetic gate: `entropy_magnetic` is not None AND has >=1 finite entry AND
    max(finite magnetic) > 0.05 * Rln. When NOT meaningful (magnetic None, or trivially ~0),
    fall back to the current single-axis total-only behaviour: NO twin, NO Rln line (this also
    preserves the HC_N bbox-blowup fix — an off-scale Rln label would blow up bbox_inches).

    Reuses the shared _twin_axis / _merged_legend machinery (unchanged) from the Hall twin plots.
    Overlay/file-comparison mode falls back to the generic marker plot."""
    results, kind, spec, style, fig, ax = _setup(results, "hc_entropy_vs_t", spec, style)
    if overlay is not None:
        _plot_data(ax, results, kind, spec, style, overlay)
        _finish(ax, kind, spec, style, "Temperature (K)", "S (J/mol·K)")
        return fig

    plotted = []
    for r in results:
        for s in select_series(kind.series(r, field_unit=style.field_unit), spec):
            plotted.append((r, s))
    if not plotted:
        raise NothingToPlot(f"no series selected for kind {kind.key}")

    # Rln(2J+1) suggestion (from the first result carrying one)
    sug = None
    for r in results:
        s0 = (r.data or {}).get("entropy_rln_suggestion")
        if s0 and s0.get("value") is not None:
            sug = s0; break
    rln_val = float(sug["value"]) if (sug is not None and sug.get("value")) else None
    rln_lbl = sug.get("label", "Rln") if sug is not None else "Rln"

    # meaningful-magnetic gate on the primary result's entropy_magnetic
    d0 = (results[0].data or {}) if results else {}
    mag0 = d0.get("entropy_magnetic")
    mag_finite = ([float(v) for v in mag0 if v is not None and np.isfinite(float(v))]
                  if mag0 is not None else [])
    meaningful = bool(rln_val is not None and mag_finite
                      and max(mag_finite) > 0.05 * rln_val)

    magnetic_roles = {"magnetic", "magnetic_field"}

    # colour by group: total/magnetic (group None) share one colour in the single-axis case;
    # on the twin, the main total is pinned C0 (left) and the main magnetic C3 (right) so each
    # axis reads as belonging to its series. Per-field overlays keep their own group colour.
    groups = []
    for _, s in plotted:
        if s.group not in groups:
            groups.append(s.group)
    gcolor = _group_color_map(groups, style)

    def _color(s):
        if meaningful and s.group is None:
            return "C3" if s.role in magnetic_roles else "C0"
        return gcolor[s.group]

    fam = {"fontfamily": style.font_family} if style.font_family else {}
    label_sz = style.label_size if style.label_size is not None else style.font_pt

    if meaningful:
        # ---- TWIN-AXIS path: total (left) + magnetic/Rln (right) ------------------------------
        tax = _twin_axis(ax, style, "C3")
        handles, labels = [], []
        left_y, right_y = [], []
        for r, s in plotted:
            x = np.asarray(s.x, float); y = np.asarray(s.y, float)
            host = tax if s.role in magnetic_roles else ax
            ln, = host.plot(x, y, marker="none", ls=(getattr(s, "linestyle", None) or "-"),
                            lw=style.line_width, color=_color(s), label=series_label(r, s))
            handles.append(ln); labels.append(series_label(r, s))
            (right_y if host is tax else left_y).append(y[np.isfinite(y)])

        ax.set_ylabel("S (J/mol·K)", color="C0", fontsize=label_sz, **fam)
        ax.tick_params(axis="y", colors="C0")
        ax.spines["left"].set_color("C0")
        tax.set_ylabel("S magnetic (J/mol·K)", fontsize=label_sz, **fam)

        # Rln reference line on the RIGHT (magnetic) axis
        tax.axhline(rln_val, color="0.4", linestyle="--", linewidth=1.0, gid="refline")

        # x-axis / frame (mirror the Hall-twin manual finish; no _finish so our explicit
        # per-axis ylims survive)
        ax.set_xscale(spec.xscale if spec.xscale is not None else kind.default_xscale)
        if spec.xmin is not None or spec.xmax is not None:
            ax.set_xlim(left=spec.xmin, right=spec.xmax)
        ax.set_xlabel("Temperature (K)", fontsize=label_sz, **fam)
        _draw_reference_lines(ax, spec)
        _tick_font(ax, style)
        if spec.title:
            title_sz = style.title_size if style.title_size is not None else style.font_pt
            ax.set_title(spec.title, fontsize=title_sz, **fam)
        _apply_frame(ax, style, spec)

        # LEFT (total) ylim: full-range, never clip the cumulative curve
        lfin = [a for a in left_y if a.size]
        if spec.ymin is not None or spec.ymax is not None:
            ax.set_ylim(bottom=spec.ymin, top=spec.ymax)
        elif lfin:
            allcat = np.concatenate(lfin)
            lo = min(0.0, float(allcat.min())); hi = float(allcat.max())
            if hi > lo:
                ax.set_ylim(bottom=lo, top=hi * 1.05)

        # RIGHT (magnetic) ylim: span [min(0, mag_min), max(mag_max, Rln)] * small pad so both
        # the magnetic curve AND the Rln line are on-scale and the plateau approach is readable
        rfin = [a for a in right_y if a.size]
        rcat = np.concatenate(rfin) if rfin else np.array([0.0])
        rmin = min(0.0, float(rcat.min()))
        rmax = max(float(rcat.max()), rln_val)
        pad = 0.05 * (rmax - rmin) if rmax > rmin else max(abs(rmax), 1.0) * 0.05
        tax.set_ylim(bottom=rmin - pad, top=rmax + pad)

        # Rln label: place in axes-fraction (clamped) so it can NEVER sit outside the right axes
        # and blow up savefig(bbox_inches="tight"). Anchored right (near its own axis) so it
        # stays clear of the top-left saturation annotation.
        if rln_lbl:
            ylo, yhi = tax.get_ylim()
            frac = (rln_val - ylo) / (yhi - ylo) if yhi > ylo else 0.5
            frac = min(max(frac, 0.02), 0.97)
            va = "top" if frac > 0.9 else "bottom"
            tax.text(0.98, frac, rln_lbl, transform=tax.transAxes,
                     va=va, ha="right", fontsize="small", color="0.4")

        # The saturation annotation sits top-left; default the (2-entry) merged legend to the
        # lower-right so they never collide. An explicit user legend_loc still passes through.
        legspec = spec
        if spec.legend_loc in (None, "best"):
            legspec = spec.model_copy(update={"legend_loc": "lower right"})
        _merged_legend(ax, handles, labels, style, legspec)
        _entropy_saturation_annotation(ax, d0, rln_val, rln_lbl, style, spec, kind)
        return fig

    # ---- SINGLE-AXIS path (non-meaningful magnetic): total-only, no twin, no Rln --------------
    # KNOWN-ISSUES 12: this branch is taken exactly when magnetic entropy is NOT meaningfully
    # resolved, so the headline "S magnetic" series is a flat ~0 line crushed invisibly on the
    # x-axis — yet it used to be drawn and legended, sending the reader hunting for a curve
    # that is not visible. Skip it here (display-only: entropy_magnetic still reaches the CSV
    # and JSON). Per-field magnetic overlays (role "magnetic_field") are default-off explicit
    # user selections and stay drawable.
    plotted = [(r, s) for (r, s) in plotted if s.role != "magnetic"]
    ally = []
    for r, s in plotted:
        x = np.asarray(s.x, float); y = np.asarray(s.y, float)
        kw = dict(marker="none", ls=(getattr(s, "linestyle", None) or "-"),
                  lw=style.line_width, color=_color(s), label=series_label(r, s))
        ax.plot(x, y, **kw)
        ally.append(y[np.isfinite(y)])

    # full-range y-view (mirrors the override applied after _finish)
    y_bottom = y_top = None
    if spec.ymin is not None or spec.ymax is not None:
        y_bottom, y_top = spec.ymin, spec.ymax
    else:
        finite = [a for a in ally if a.size]
        if finite:
            allcat = np.concatenate(finite)
            lo = min(0.0, float(allcat.min())); hi = float(allcat.max())
            if hi > lo:
                y_bottom, y_top = lo, hi * 1.05

    _entropy_saturation_annotation(ax, d0, rln_val, rln_lbl, style, spec, kind)
    _finish(ax, kind, spec, style, "Temperature (K)", "S (J/mol·K)")
    # Override AFTER _finish so full-range wins over _apply_robust_view (robust clipping is wrong
    # for a cumulative monotone S_total). Respect an explicit user ymin/ymax.
    if spec.ymin is None and spec.ymax is None and y_bottom is not None and y_top is not None:
        ax.set_ylim(bottom=y_bottom, top=y_top)
    return fig


def _entropy_saturation_annotation(ax, d0, rln_val, rln_lbl, style, spec=None, kind=None):
    """Saturation annotation for hc_entropy_vs_t (on the LEFT axis, corner chosen by
    `_place_annotation`): TOTAL saturation is
    the headline (always); the magnetic saturation and its % of the Rln plateau are shown ONLY
    when magnetic entropy was actually resolved (last finite S_magnetic > 5% of the Rln value).
    On a fixture where the fitted lattice ~ total Cp, S_magnetic ~ 0 (or slightly negative), so a
    "% Rln" comparison would be meaningless."""
    tot = d0.get("entropy_total") or []
    mag = d0.get("entropy_magnetic")
    sat_tot = float(tot[-1]) if tot else None
    sat_mag = None
    if mag is not None:
        mfin = [float(v) for v in mag if v is not None and np.isfinite(v)]
        if mfin:
            sat_mag = mfin[-1]
    lines_txt = []
    if sat_tot is not None:
        lines_txt.append(f"S_total(T_max) = {sat_tot:.1f} J/mol·K")
    if sat_mag is not None and rln_val is not None and sat_mag > 0.05 * rln_val:
        lines_txt.append(
            f"S_mag(T_max) = {sat_mag:.2f} J/mol·K ({100.0 * sat_mag / rln_val:.0f}% {rln_lbl})")
    if lines_txt and (spec is None or _acted.flag(spec, "annotation")):     # T2
        fam = {"fontfamily": style.font_family} if style.font_family else {}
        _place_annotation(
            ax.text(0.02, 0.98, "\n".join(lines_txt), transform=ax.transAxes, va="top",
                    ha="left", fontsize=style.font_pt - 1, gid=ANNOTATION_GID, **fam), spec, style, kind)


def render_hc_c_over_t_linear(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "hc_c_over_t_linear", spec, style)
    _plot_data(ax, results, kind, spec, style, overlay)
    if overlay is None and results:
        d0 = results[0].data or {}
        if spec.fit_window_shade:      # opt-in (owner: useful, but OFF by default)
            _hc_fit_window_shade(ax, d0.get("temperature"))
        _hc_lowt_annotation(ax, d0, style, spec, kind)
    _finish(ax, kind, spec, style, "Temperature (K)", "Cp/T (J/mol·K²)")
    return fig

# #15: model -> linestyle on hc_lowt_multifield (colour is taken by the field group).
# Display names match the GUI's fit-line checkbox labels (plot_controls.py).
# model->linestyle is ONE fact: derived from _LOWT_FIT_STYLE, never retyped.
_LOWT_MODEL_LS = {k: ls for k, (_c, ls) in _LOWT_FIT_STYLE.items()}
_LOWT_MODEL_NAMES = LOWT_MODEL_LABELS  # single-sourced from fitting.heat_capacity._LOWT_MODELS


def render_hc_lowt_multifield(results, spec=None, style=None, overlay=None):
    """KNOWN-ISSUES #15: four fields x four models is sixteen fit curves — readable only if
    the fit wears its FIELD's colour (matching its data series) and its MODEL's linestyle,
    with grey linestyle proxies naming the models in the legend (the tto_wf_t field-proxy
    idiom). The y-view is framed by the DATA: a diverging spin-fluctuation fit used to
    stretch the axes around its own overshoot and crush every data series."""
    results, kind, spec, style, fig, ax = _setup(results, "hc_lowt_multifield", spec, style)
    if overlay is None and kind.group_colored:
        plotted, handles = _plot_data_grouped(ax, results, kind, spec, style)
    else:
        plotted = _plot_data(ax, results, kind, spec, style, overlay); handles = None
    if overlay is None and _acted.flag(spec, "fit_line", has=any(       # N3: master toggle
            g.get("status") == "ok" and any(f.get("ok") for f in g.get("fits") or [])
            for r in results for g in (r.data or {}).get("field_groups", []))):
        from cryosweep_core.plotting.catalog import (fmt_field_setpoint, lowt_fit_key,
                                                     lowt_field_token)
        # rebuild the SAME group->colour map _plot_data_grouped used (first-appearance order)
        groups = []
        for _, s in plotted:
            if s.group not in groups:
                groups.append(s.group)
        gcolor = _group_color_map(groups, style)
        models_drawn = []
        want = spec.fit_lines                              # None => all per-(model,field) lines
        for r in results:
            for g in (r.data or {}).get("field_groups", []):
                if g["status"] != "ok":
                    continue
                for f in g["fits"]:
                    if not f.get("ok"):
                        continue
                    lkey = lowt_fit_key(f['key'], lowt_field_token(g['field_oe']))
                    if want is not None and lkey not in want:
                        continue
                    xg = np.asarray(f["t2_grid"], float)
                    yg = np.asarray(f["cp_over_t_fit"], float)
                    tag = fmt_field_setpoint(g['field_oe'], style.field_unit)
                    ln = _fit_plot(ax, xg, yg, style, series_color=gcolor.get(tag),
                                   label=lkey, linestyle=_LOWT_MODEL_LS.get(f["key"], "-"))
                    if f["key"] not in models_drawn:
                        models_drawn.append(f["key"])
                    fn = _LOWT_FUNCS.get(f["key"]); prm = f.get("params") or {}
                    if fn is not None and prm and xg.size and float(xg.min()) > 0.0:
                        xe = np.linspace(0.0, float(xg.min()), 40)
                        _extrap_plot(ax, xe, fn(xe, prm), style, ln.get_color(), yg)
        if handles is not None and models_drawn:
            handles = handles + [Line2D([], [], color="0.35", ls=_LOWT_MODEL_LS.get(k, "-"),
                                        label=_LOWT_MODEL_NAMES.get(k, k))
                                 for k in models_drawn]
    _finish(ax, kind, spec, style, "T² (K²)", "Cp/T (J/mol·K²)", legend_handles=handles)
    # Frame the view by the data series alone (fits clip at the panel edge instead of
    # stretching the axes around their own overshoot). After _finish: its robust view
    # already excludes gid="fit", but plain autoscale does not.
    if spec.ymin is None and spec.ymax is None and ax.get_yscale() == "linear":
        dy = [np.asarray(ln.get_ydata(), float) for ln in ax.lines if ln.get_gid() is None]
        dy = np.concatenate(dy) if dy else np.array([])
        dy = dy[np.isfinite(dy)]
        if dy.size:
            dlo, dhi = float(dy.min()), float(dy.max())
            pad = _ROBUST_PAD * (dhi - dlo) if dhi > dlo else max(abs(dhi), 1e-12) * 0.1
            ax.set_ylim(dlo - pad, dhi + pad)
    return fig

def _render_param_vs_field(results, kind_key, ylabel, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, kind_key, spec, style)
    _plot_data(ax, results, kind, spec, style, overlay)
    _finish(ax, kind, spec, style, _field_axis_label("Field", style), ylabel)
    return fig

def render_hc_gamma_vs_field(results, spec=None, style=None, overlay=None):
    return _render_param_vs_field(results, "hc_gamma_vs_field", "γ (J/mol·K²)", spec, style, overlay)

def render_hc_thetaD_vs_field(results, spec=None, style=None, overlay=None):
    return _render_param_vs_field(results, "hc_thetaD_vs_field", "θ_D (K)", spec, style, overlay)

def render_hc_A_vs_field(results, spec=None, style=None, overlay=None):
    return _render_param_vs_field(results, "hc_A_vs_field", "A (J/mol·K⁴)", spec, style, overlay)

def render_hc_T0_vs_field(results, spec=None, style=None, overlay=None):
    return _render_param_vs_field(results, "hc_T0_vs_field", "T₀ (K)", spec, style, overlay)

# ---- HC Schottky plot-kind renderers (HC slice 3 / Task 7) ----

def render_hc_f_vs_field(results, spec=None, style=None, overlay=None):
    return _render_param_vs_field(results, "hc_f_vs_field", "f (TLS / f.u.)", spec, style, overlay)

def render_hc_alphaN_vs_field(results, spec=None, style=None, overlay=None):
    return _render_param_vs_field(results, "hc_alphaN_vs_field", "αN (J·K/mol)", spec, style, overlay)

def render_hc_delta_vs_field(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "hc_delta_vs_field", spec, style)
    _plot_data(ax, results, kind, spec, style, overlay)
    if overlay is None:                                    # optional Zeeman/ZFS overlay line
        for r in results:  # results is already a list after _setup
            ov = (r.data or {}).get("schottky_overlay")
            if not (ov and ov.get("ok")):
                continue
            fields = [g["field_oe"] for g in (r.data or {}).get("field_groups", [])
                      if g.get("status") == "ok"
                      and g.get("schottky", {}).get("delta_determined")]
            if not fields:
                continue
            B = np.linspace(min(fields), max(fields), 50) / 1e4   # Oe -> T
            g_ = ov["g_factor"]
            D0 = ov.get("Delta0") or 0.0
            if ov["model"] == "zeeman":
                y = g_ * MU_B_OVER_KB * B + D0
            else:
                y = np.sqrt(D0 ** 2 + (g_ * MU_B_OVER_KB * B) ** 2)
            disp = _field_scale(getattr(style, "field_unit", "Oe"))   # Oe*1 or Oe*1e-4
            _fit_plot(ax, (B * OE_PER_T * disp).tolist(), y.tolist(), style,
                      label=f"{ov['model']} g={g_:.2g}")
    _finish(ax, kind, spec, style, _field_axis_label("Field", style), "Δ (K)")
    return fig

def render_hc_schottky_multifield(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "hc_schottky_multifield", spec, style)
    if overlay is None and kind.group_colored:
        plotted, handles = _plot_data_grouped(ax, results, kind, spec, style)
    else:
        plotted = _plot_data(ax, results, kind, spec, style, overlay)
        handles = None
    _finish(ax, kind, spec, style, "T (K)", "Cp (J/mol·K)", legend_handles=handles)
    return fig

# ---- HC transition-search plot-kind renderers (HC slice 4 / Task 10) ----

def render_hc_tc_vs_field(results, spec=None, style=None, overlay=None):
    return _render_param_vs_field(results, "hc_tc_vs_field", "T_c (K)", spec, style, overlay)

def render_hc_transition_multifield(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "hc_transition_multifield", spec, style)
    if overlay is None and kind.group_colored:
        plotted, handles = _plot_data_grouped(ax, results, kind, spec, style)
    else:
        plotted = _plot_data(ax, results, kind, spec, style, overlay); handles = None
    _finish(ax, kind, spec, style, "T (K)", "Cp (J/mol·K)", legend_handles=handles)
    return fig

def render_hc_transition_signal(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "hc_transition_signal", spec, style)
    if overlay is None and kind.group_colored:
        plotted, handles = _plot_data_grouped(ax, results, kind, spec, style)
    else:
        plotted = _plot_data(ax, results, kind, spec, style, overlay); handles = None
    _finish(ax, kind, spec, style, "T (K)", "Cp − background (J/mol·K)", legend_handles=handles)
    return fig

# ---- Resistivity renderers ----
_RHO_UNIT_LADDER = ((1e-3, 1e6, "µΩ·cm"), (1.0, 1e3, "mΩ·cm"))   # (median cut, factor, label)


def _rho_axis_autoscale(ax):
    """Auto engineering prefix for the ρ axis (spec D3): pick µΩ·cm / mΩ·cm / Ω·cm from the
    median |ρ| of the plotted DATA lines (gid None) and multiply every non-refline line's
    y-data by the factor (fit lines scale with the data). Call after all data+fit lines are
    drawn and BEFORE reflines/annotations/inset/_finish, so robust-view sees scaled data and
    axvline reflines (y-data in axes coords) are never touched. Returns (factor, unit_label)."""
    ys = [np.asarray(ln.get_ydata(), float) for ln in ax.lines if ln.get_gid() is None]
    ys = np.concatenate(ys) if ys else np.array([])
    ys = ys[np.isfinite(ys)]
    factor, unit = 1.0, "Ω·cm"
    if ys.size:
        med = float(np.median(np.abs(ys)))
        for cut, f, u in _RHO_UNIT_LADDER:
            if med < cut:
                factor, unit = f, u
                break
    if factor != 1.0:
        for ln in ax.lines:
            if ln.get_gid() != "refline":
                ln.set_ydata(np.asarray(ln.get_ydata(), float) * factor)
        ax.relim()
        ax.autoscale_view()
    return factor, unit


_RHO_T_FITS = ("power_law",)


def _best_tc_curve(b):
    """Widest rho(T) ramp of bridge dict `b` that carries a detected Tc, else None."""
    for c in sorted(b.get("rho_t_curves", []), key=lambda c: -(c.get("n_points") or 0)):
        if c.get("tc_mid_k") is not None:
            return c
    return None


def _rho_bridge_color(ax, b):
    """Colour of the bridge's plotted data lines. Multi-channel series labels start 'Ch{n} '
    (catalog _chan_prefix); single-channel plots carry one bridge, so the sole data line wins.
    Returns None when no line matches the prefix (multi-channel: never paint one bridge's fit/
    marker in another bridge's colour — let the style layer pick a colour instead)."""
    pre = f"Ch{b.get('channel')} "
    data = [ln for ln in ax.lines if ln.get_gid() is None]
    for ln in data:
        if str(ln.get_label()).startswith(pre):
            return ln.get_color()
    for ln in data:                     # a channel label replaced the prefix (figure request 2a)
        if b.get("channel") is not None and getattr(ln, "_cryosweep_channel", None) == b.get("channel"):
            return ln.get_color()
    if len(data) == 1 and not str(data[0].get_label()).startswith("Ch"):
        return data[0].get_color()                   # single-channel plot: unprefixed sole line
    return None


def _rho_tc_markers(ax, d, spec, style):
    """Vertical dashed T_c line + rotated label per bridge with a detected transition, in that
    bridge's series colour. gid='refline' keeps them out of robust-view/prefix scaling.
    A low-confidence detection (tc_low_confidence — e.g. a noisy plateau that bypasses the
    narrowness gate) renders visually WEAKER (dotted, thinner, semi-transparent) so the doubt
    is visible on the figure, not only flagged in the data (whole-branch review N1)."""
    if not any(_best_tc_curve(b) is not None for b in d.get("bridges", [])):
        return
    if not _acted.flag(spec, "tc_marker"):
        return
    for b in d.get("bridges", []):
        c = _best_tc_curve(b)
        if c is None:
            continue
        col = _rho_bridge_color(ax, b) or "black"
        if c.get("tc_low_confidence"):
            ax.axvline(c["tc_mid_k"], color=col, ls=":", lw=0.6, alpha=0.5, gid="refline")
            ax.text(c["tc_mid_k"], 0.02, f" $T_c$ = {c['tc_mid_k']:.2f} K?",
                    transform=ax.get_xaxis_transform(), rotation=90, va="bottom", ha="left",
                    fontsize=style.font_pt - 2, color=col, alpha=0.6, gid="refline-label:v")
        else:
            ax.axvline(c["tc_mid_k"], color=col, ls="--", lw=0.8, gid="refline")
            ax.text(c["tc_mid_k"], 0.02, f" $T_c$ = {c['tc_mid_k']:.2f} K",
                    transform=ax.get_xaxis_transform(), rotation=90, va="bottom", ha="left",
                    fontsize=style.font_pt - 2, color=col, gid="refline-label:v")


def _rho_annotation(ax, d, style, factor=1e6, unit="µΩ·cm", spec=None, kind=None):
    """Frameless rho0/n/RRR (+ Tc onset/mid/zero) box — _hc_lowt_annotation pattern, with
    the corner chosen by `_place_annotation` (this box is the one that shipped across the
    T_c guide line). ρ₀/n/RRR from the first bridge carrying any of them (box stays compact); the Tc
    line is taken from whichever bridge actually has a transition, so a Tc on bridge 2 (which
    _rho_tc_markers already marks) is never dropped just because bridge 1 supplied the scalars.
    Omitted when there is nothing to say. ρ₀ is shown in the SAME engineering unit the y-axis was
    autoscaled to (`factor`/`unit` from _rho_axis_autoscale), so the annotation never disagrees
    with the axis; `.3g` keeps the number non-scientific whenever the scaled value is compact."""
    lines = []
    bridges = d.get("bridges", [])
    for b in bridges:                                # scalars: first bridge that carries any
        _pl = b.get("power_law") or {}
        # A declined fit publishes no number: a search bound or an unresolved exponent is not
        # a measurement (POWER_LAW_DECLINE_FLAGS — the TTO kappa_ph rule applied here).
        p = ({} if set(_pl.get("quality_flags") or []) & POWER_LAW_DECLINE_FLAGS
             else (_pl.get("params") or {}))
        seg = []
        if b.get("residual_rho") is not None:
            seg.append(f"ρ₀ = {b['residual_rho'] * factor:.3g} {unit}")
        if p.get("n") is not None:
            seg.append(f"n = {p['n']:.2f}")
        if b.get("rrr") is not None:
            rr = f"RRR = {b['rrr']:.3g}"
            if b.get("rrr_basis") == "normal_state_above_tc":
                rr += f" (ρ_N at {b['rrr_t_low']:.3g} K)"
            seg.append(rr)
        elif b.get("rho_ratio") is not None:      # partial ramp: not an RRR, say what it is
            seg.append(f"ρ({b['rho_ratio_t_high']:.3g} K)/ρ({b['rho_ratio_t_low']:.3g} K)"
                       f" = {b['rho_ratio']:.3g}")
        if seg:
            lines.extend(seg)
            break
    for b in bridges:                                # Tc: first bridge (any) with a transition
        c = _best_tc_curve(b)
        if c is not None:
            t = f"$T_c$ = {c['tc_mid_k']:.2f} K"
            if c.get("tc_onset_k") is not None and c.get("tc_zero_k") is not None:
                t += f" (onset {c['tc_onset_k']:.2f}, zero {c['tc_zero_k']:.2f})"
            if c.get("tc_low_confidence"):           # N1: doubt visible on the figure, not
                t += " (low confidence)"             # only in the data/CSV
            lines.append(t)
            break
    if not lines:
        return None
    fam = {"fontfamily": style.font_family} if style.font_family else {}
    t = ax.text(0.02, 0.98, "\n".join(lines), transform=ax.transAxes, va="top", ha="left",
                fontsize=style.font_pt - 1, gid=ANNOTATION_GID, **fam)
    _place_annotation(t, spec, style, kind)
    return t


def _ann_hits_legend_text(leg, ann, renderer):
    """True when the annotation's text block overlaps any of the legend's TEXT glyph boxes.
    Deliberately ignores the legend frame and handles: the shipped gallery figure sits with the
    annotation tail inside the legend's padding by design, and only text-through-text is the
    render defect (D4)."""
    ab = ann.get_window_extent(renderer)
    for t in leg.get_texts():
        b = t.get_window_extent(renderer)
        if b.x0 <= ab.x1 and ab.x0 <= b.x1 and b.y0 <= ab.y1 and ab.y0 <= b.y1:
            return True
    return False


def _install_legend_dodge(fig, ax, ann, inset_ax=None):
    """Keep an annotated panel readable at ANY canvas size.

    Written for the rho(T) headline; the 1/chi panel reuses it unchanged (inset_ax=None)
    for the identical defect on a different plot kind.

    Placement is decided once at the creation size (90x70 mm), where annotation, legend and
    the low-T inset all clear each other — but a GUI card canvas is smaller, fonts keep their
    point size, and the annotation's longest line then runs THROUGH the legend text
    (matplotlib re-anchors the legend on resize but is blind to text artists), while the
    42%x40% inset covers the very curves it supplements. So re-check at every realized draw;
    a genuine text-on-text hit is the "this canvas is too small for the full journal layout"
    signal: hide the inset (Focus mode / export sizes re-render it fresh) and move the legend
    to whichever lower corner covers fewer data points (upper left IS the annotation). A draw
    with no collision changes nothing, keeping every fixed-size export byte-identical."""
    state = {"busy": False}

    def _leg_area_frac():
        leg = ax.get_legend()
        if leg is None:
            return None
        lb = leg.get_window_extent()
        ab = ax.get_window_extent()
        area = ab.width * ab.height
        return (lb.width * lb.height) / area if area > 0 else None

    # Baseline: the legend's area fraction of the axes AT RENDER SIZE — the as-designed
    # layout (the occupancy chooser accepted it, or _legend_avoiding pinned it inside as the
    # owner's least-bad call). The second trigger below is pure geometry: fonts keep their
    # point size while a realized canvas shrinks, so the legend's area fraction GROWS in
    # exact proportion to the lost axes area; >1.25× the baseline (~12% linear shrink) is
    # the "this canvas is too small for the journal layout" signal in a form that cannot
    # fire at the creation size (ratio 1.0) and needs no absolute magic fraction. Measured
    # now, while the figure still has its render geometry — a GUI canvas realizes its first
    # draw at the card size, which must not become the baseline.
    try:
        fig.canvas.draw()
        state["base_area"] = _leg_area_frac()
    except Exception:
        state["base_area"] = None

    def _on_draw(event):
        if state["busy"]:
            return
        leg = ax.get_legend()
        if leg is None or not ann.get_visible():
            return
        if (getattr(leg, "_cryosweep_dodged", False) or getattr(fig, "_cryosweep_card", False)
                or getattr(leg, "_cryosweep_k1", False)):   # rule B: placed clear already
            return                       # a card is fitted by `_install_resize_fit` instead
        # the event's own renderer first; vector canvases (PDF/SVG) have no get_renderer()
        renderer = getattr(event, "renderer", None) or \
            getattr(fig.canvas, "get_renderer", lambda: None)()
        try:
            hit = renderer is not None and _ann_hits_legend_text(leg, ann, renderer)
            if not hit and renderer is not None and state["base_area"]:
                now = _leg_area_frac()
                hit = now is not None and now > 1.25 * state["base_area"]
        except Exception:      # a renderer that cannot measure text extents -> leave layout alone
            return
        if not hit:
            return
        state["busy"] = True
        try:
            if inset_ax is not None and inset_ax.get_visible():
                inset_ax.set_visible(False)
            # legend size in axes fraction -> candidate lower-corner boxes -> fewest points
            bb = leg.get_window_extent(renderer)
            inv = ax.transAxes.inverted()
            (fx0, fy0), (fx1, fy1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
            w, h = abs(fx1 - fx0), abs(fy1 - fy0)
            pts = _axes_points_in_host_frac(ax)
            pad = 0.02
            boxes = {"lower right": (1 - pad - w, pad, 1 - pad, pad + h),
                     "lower left":  (pad, pad, pad + w, pad + h)}

            def _count(box):
                if len(pts) == 0:
                    return 0
                x0, y0, x1, y1 = box
                return int(((pts[:, 0] >= x0) & (pts[:, 0] <= x1)
                            & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)).sum())
            # the corner boxes are AXES corners: an outside-right legend is anchored at a
            # point past the spine, against which "lower right" would land it mid-panel
            leg.set_bbox_to_anchor(None)
            leg.set_loc(min(boxes, key=lambda k: _count(boxes[k])))
            # on a canvas this crowded no corner is guaranteed data-free: back the legend
            # with a soft white patch so its text stays readable over markers (the journal
            # frameless default is for full-size figures, which never reach this branch)
            leg.set_frame_on(True)
            fr = leg.get_frame()
            fr.set_facecolor("white"); fr.set_alpha(0.85); fr.set_edgecolor("none")
            leg._cryosweep_dodged = True
            fig.canvas.draw_idle()
        finally:
            state["busy"] = False

    fig.canvas.mpl_connect("draw_event", _on_draw)


def channel_name(ch, style) -> str:
    """Display name of bridge channel `ch`: GlobalStyle.channel_labels[ch], else "Ch{ch}".
    Display only (figure request 2a) -- never written to an export or the JSON."""
    labels = getattr(style, "channel_labels", None) or {}
    try:
        key = int(ch)
    except (TypeError, ValueError):
        return f"Ch{ch}"
    if labels.get(key):
        _acted.mark("style.channel_labels")  # D4
    return labels.get(key) or f"Ch{ch}"


def _power_law_drawable(b) -> bool:
    pl = b.get("power_law") or {}
    return bool(pl.get("params") and pl.get("fit_range")) and         not (set(pl.get("quality_flags") or []) & NO_FIT_LINE_FLAGS)


def _inset_label_corner(iax, pts):
    """Top corner of the inset (axes fraction) holding fewer drawn points: the channel name
    goes there."""
    if not len(pts):
        return 0.04, "left"
    (x0, x1), (y0, y1) = iax.get_xlim(), iax.get_ylim()
    fx = (pts[:, 0] - x0) / ((x1 - x0) or 1.0)
    fy = (pts[:, 1] - y0) / ((y1 - y0) or 1.0)
    top = fy > 0.65
    left = int(np.count_nonzero(top & (fx < 0.45)))
    right = int(np.count_nonzero(top & (fx > 0.55)))
    return (0.04, "left") if left <= right else (0.96, "right")


def _rho_lowt_inset(ax, d, spec, style, factor, unit, shown=None):
    """Self-contained low-T inset (PQ-5 _add_lowt_inset pattern): the widest rho(T) ramp as
    open squares + dashed power-law fit + Tc marker, over [0, max(30 K, fit-window top,
    Tc+5 K)]. Suppressed when spec.lowt_inset is False, data starts above 30 K, or fewer than
    5 points fall in the window. y shares the main axis' engineering prefix (`factor`/`unit`
    from _rho_axis_autoscale).

    Which bridge (figure request 1b): the one bridge that carries a drawn power-law fit; when several
    do, or none does, every bridge with a rho(T) ramp, each in its main-axes colour. The inset
    names what it shows -- channel_name(): the user's channel label, else "Ch{n}".
    `shown` (channels whose series are drawn) limits it to those: a channel the user hid is
    not drawn or named in the inset either, so its checkbox owns the inset's label."""
    if not _acted.flag(spec, "lowt_inset"):
        return None
    have = [bb for bb in d.get("bridges", []) if bb.get("rho_t_curves")
            and (shown is None or bb.get("channel") in shown)]
    if not have:
        return None
    fitted = [bb for bb in have if _power_law_drawable(bb)]
    chosen = fitted if len(fitted) == 1 else have
    hi = 30.0
    for b in chosen:
        pl = b.get("power_law") or {}
        if pl.get("fit_range"):
            hi = max(hi, float(pl["fit_range"][1]))
        tc = _best_tc_curve(b)
        if tc is not None:
            hi = max(hi, float(tc["tc_mid_k"]) + 5.0)
    rows = []
    for b in chosen:
        curve = max(b["rho_t_curves"], key=lambda c: len(c.get("temperature") or []))
        T = np.asarray(curve.get("temperature") or [], float)
        R = np.asarray(curve.get("rho") or [], float) * factor
        if T.size != R.size:
            continue
        m = np.isfinite(T) & np.isfinite(R)
        T, R = T[m], R[m]
        if T.size == 0 or float(T.min()) > 30.0:
            continue
        w = (T >= 0) & (T <= hi)
        if int(np.count_nonzero(w)) < 5:
            continue
        rows.append((b, T[w], R[w]))
    if not rows:
        return None
    iax = _lowt_inset_axes(ax, spec, style)    # measured corner, or dropped-with-note (None)
    if iax is None:
        return None
    single = len(rows) == 1
    for b, Tw, Rw in rows:
        col = "0.2" if single else (_rho_bridge_color(ax, b) or "0.2")
        iax.plot(Tw, Rw, marker="s", markerfacecolor="none", ls="none",
                 ms=max(eff_marker_size(style) - 1.0, 2.0), color=col,
                 markeredgewidth=(style.edge_width if style.edge_width is not None else 0.8))
        if _power_law_drawable(b):
            pl = b["power_law"]
            lo_f, hi_f = pl["fit_range"]
            p = pl["params"]
            Tg = np.linspace(lo_f, hi_f, 50)
            _mark_fit(iax.plot(Tg, (p["rho0"] + p["A"] * np.power(Tg, p["n"])) * factor, "--",
                               color=col, lw=style.line_width)[0])
        tc = _best_tc_curve(b)
        if tc is not None:
            iax.axvline(tc["tc_mid_k"], color=col, ls="--", lw=0.6)
    pts = np.concatenate([np.column_stack([Tw, Rw]) for _, Tw, Rw in rows])
    names = ", ".join(channel_name(b.get("channel"), style) for b, _, _ in rows)
    _style_rho_inset(iax, style, pts, f"{names} ({unit})" if unit else names)
    return iax


def _style_rho_inset(iax, style, pts, label, xunit="K"):
    """The rho inset look shared by the rho(T) low-T inset and the rho(T^2) fit inset (P4):
    inset ticks inside the frame, a small `xunit` at the x-axis end, `label` (channel names
    and unit) in the emptier top corner, >= 2 clear tick labels per axis. `pts` = the drawn
    data points (N x 2, inset data coordinates)."""
    insz = inset_font_pt(style)
    _inset_ticks(iax, style, insz)
    # No axis labels: an "T (K)" xlabel drops into the host's x-tick band, and the "ρ (unit)"
    # ylabel ran over the inset's own tick labels (figure review). The inset shares the host's
    # axes and engineering prefix (`unit`), which the host labels carry.
    # R9 round 7 (figure requests): tick labels INSIDE the inset frame (outside they sat on the host's
    # data), inward ticks; the corner labels are pruned so x and y never meet, and the units
    # are named compactly: a small "K" at the x-axis end, the rho unit beside the channel.
    from matplotlib.ticker import FuncFormatter

    def _inner(get_lim, lo_frac, hi_frac):
        # a label too near an end of the axis would cross the inset frame (or meet the other
        # axis' labels / the "K" / the channel label): left blank, the tick stays
        def f(v, _pos):
            lo, hi = get_lim()
            span = (hi - lo) or 1.0
            if (v - lo) < lo_frac * span or (hi - v) < hi_frac * span:
                return ""
            return f"{v:g}"
        return FuncFormatter(f)
    if iax.xaxis.get_scale() == "linear":
        iax.xaxis.set_major_formatter(_inner(iax.get_xlim, 0.18, 0.18))
    if iax.yaxis.get_scale() == "linear":
        iax.yaxis.set_major_formatter(_inner(iax.get_ylim, 0.22, 0.25))
    iax.tick_params(axis="x", direction="in", pad=-(insz + 3.0))
    iax.tick_params(axis="y", direction="in", pad=-3.0)
    for lab in iax.get_yticklabels():
        lab.set_horizontalalignment("left")
    for sp in iax.spines.values():
        sp.set_linewidth(0.5)
    # the "K" is the inset x axis' own label, pinned inside the frame (not a free text): it
    # belongs to the axis, so it follows no channel checkbox (each owns only its own artists)
    xl = iax.set_xlabel(xunit, loc="right", fontsize=insz, color="0.2", **_fam(style))
    iax.xaxis.set_label_coords(0.985, 0.03)
    xl.set_verticalalignment("bottom")
    xl.set_gid("inset-unit-x")
    x, ha = _inset_label_corner(iax, pts)
    iax.text(x, 0.94, label,
             transform=iax.transAxes, ha=ha, va="top", fontsize=insz, color="0.2", **_fam(style),
             gid="inset-channel")
    _inset_clear_ticks(iax)                       # C2: >= 2 labels per axis, off the data


def _inset_ink_px(iax):
    """The inset's own ink in display px: marker centres with their radius and samples along
    every drawn line (the dashed fit, a Tc line), half the line width."""
    k = iax.get_figure().dpi / 72.0
    xs, rs = [], []
    for ln in iax.get_lines():
        if not ln.get_visible():
            continue
        xy = np.asarray(ln.get_xydata(), float)
        xy = xy[np.isfinite(xy).all(axis=1)] if xy.size else xy
        if not len(xy):
            continue
        p = iax.transData.transform(xy)
        if ln.get_marker() not in (None, "None", "none", "", " "):
            xs.append(p); rs.append(np.full(len(p), 0.5 * ln.get_markersize() * k + 0.5))
        if ln.get_linestyle() not in ("None", "none", "", " ") and len(p) > 1:
            for a, b in zip(p[:-1], p[1:]):
                n = int(np.clip(np.ceil(np.hypot(*(b - a)) / _INK_SAMPLE_STEP_PX), 1, 400))
                s = a + np.linspace(0.0, 1.0, n + 1)[:, None] * (b - a)
                xs.append(s); rs.append(np.full(len(s), 0.5 * ln.get_linewidth() * k))
    if not xs:
        return np.empty((0, 2)), np.empty(0)
    return np.vstack(xs), np.concatenate(rs)


def _inset_clear_ticks(iax):
    """C2 (figure check, 2026-11-21): label at least two ticks per inset axis, none on the
    inset's data, the frame, the other axis' labels, the "K" or the channel name. The
    candidates are a denser tick set (MaxNLocator nbins=6, never an end tick); each axis
    tries its side (x: bottom, y: left) and the opposite one (x: top, y: right) and keeps the
    side with more clear labels. Fewer than two clear inside: the labels go outside the
    inset frame (`_inset_outside_labels`, projfix 2026-11-29: an inside label had landed on
    the data). Fewer than two clear there too: the two best spaced inside labels on the
    better side get a white backing so they stay readable. Ticks stay at every
    candidate; only the labels are chosen. Chosen at DRAW time (the inset's draw is wrapped):
    the layout is final then, at whatever size the figure is drawn (render, GUI card,
    export), so the choice is never measured on a stale layout."""
    orig = iax.draw

    def draw(renderer, *a, **k):
        try:
            _choose_inset_ticks(iax, renderer)
        except Exception:                      # never let a label choice break a draw
            pass
        return orig(renderer, *a, **k)
    iax.draw = draw


def _inset_outside_labels(iax, axis, name, rend, taken, pad):
    """The inset's `name` axis labelled OUTSIDE its frame (ticks stay inward): x below, else
    above; y left, else right -- keeping the labels that lie inside the host plot and clear
    of every axes' ink, the host's texts and legend, and `taken`. Returns their boxes when at
    least two are clear on one side (the axis is then set up to show exactly those), else
    None with the inside settings restored."""
    from matplotlib.ticker import FuncFormatter
    fig = iax.get_figure()
    ib = iax.get_window_extent(rend)
    host = next((a for a in fig.axes if a is not iax and a.get_visible()
                 and a.get_label() not in ("inset", "<colorbar>")
                 and a.get_window_extent(rend).contains(0.5 * (ib.x0 + ib.x1),
                                                        0.5 * (ib.y0 + ib.y1))), None)
    if host is None:
        return None
    hb = host.get_window_extent(rend)
    ink_xy, ink_r = _ink_samples_px(host)
    obst = [t.get_window_extent(rend) for t in host.texts if t.get_visible() and t.get_text()]
    if host.get_legend() is not None and host.get_legend().get_visible():
        obst.append(host.get_legend().get_window_extent(rend))
    obst += list(taken)
    rc = matplotlib.rcParams
    sides = ({"x": {"labelbottom": True, "labeltop": False},
              "y": {"labelleft": True, "labelright": False}},
             {"x": {"labelbottom": False, "labeltop": True},
              "y": {"labelleft": False, "labelright": True}})
    keep, ha = [], None
    for side, kw in enumerate(sides):
        iax.tick_params(axis=name, pad=rc[f"{name}tick.major.pad"], **kw[name])
        ha = ("right" if side == 0 else "left") if name == "y" else None
        keep = []
        for tk in axis._update_ticks():
            lab = tk.label2 if side == 1 else tk.label1
            if ha:
                lab.set_horizontalalignment(ha)
            lab.set_text(f"{tk.get_loc():g}")
            bb = lab.get_window_extent(rend)
            box = (bb.x0 - pad, bb.y0 - pad, bb.x1 + pad, bb.y1 + pad)
            if not (hb.x0 + 1 <= bb.x0 and bb.x1 <= hb.x1 - 1
                    and hb.y0 + 1 <= bb.y0 and bb.y1 <= hb.y1 - 1):
                continue
            if _ink_touches(box, ink_xy, ink_r, 0.0) or any(bb.overlaps(o) for o in obst):
                continue
            if any(bb.overlaps(k[1]) for k in keep):
                continue
            keep.append((tk.get_loc(), bb))
        if len(keep) >= 2:
            break
    if len(keep) < 2:
        if name == "x":
            iax.tick_params(axis="x", pad=-(axis.get_ticklabels()[0].get_fontsize() + 3.0))
        else:
            iax.tick_params(axis="y", pad=-3.0)
        return None
    if ha:
        for tk in axis.get_major_ticks():
            tk.label1.set_horizontalalignment(ha); tk.label2.set_horizontalalignment(ha)
    shown = tuple(v for v, _bb in keep)
    axis.set_major_formatter(FuncFormatter(
        lambda v, _p, shown=shown: (f"{v:g}" if any(np.isclose(v, s, rtol=0,
                                    atol=1e-9 * max(1.0, abs(s))) for s in shown) else "")))
    return [bb for _v, bb in keep]


def _choose_inset_ticks(iax, rend):
    """_inset_clear_ticks' choice on the drawn geometry (renderer `rend`)."""
    from matplotlib.ticker import FixedLocator, FuncFormatter
    fig = iax.get_figure()
    ink_xy, ink_r = _inset_ink_px(iax)
    px = fig.dpi / 72.0
    pad = 1.0 * px
    obst = [t.get_window_extent(rend) for t in iax.texts if t.get_visible() and t.get_text()]
    if iax.xaxis.label.get_text():
        obst.append(iax.xaxis.label.get_window_extent(rend))
    settings = {"x": ({"labelbottom": True, "labeltop": False},
                      {"labelbottom": False, "labeltop": True}),
                "y": ({"labelleft": True, "labelright": False},
                      {"labelleft": False, "labelright": True})}
    chosen_boxes = []
    x_row = None             # top of the chosen x labels, when the inset keeps y off that row
    for name, axis in (("x", iax.xaxis), ("y", iax.yaxis)):
        if axis.get_scale() != "linear":
            continue
        if name == "y" and getattr(iax, "_cryosweep_y_off_x_row", False) and chosen_boxes:
            x_row = max(b.y1 for b in chosen_boxes)
        lo, hi = sorted(axis.get_view_interval())
        span = (hi - lo) or 1.0
        # P4 r2: an inset may cap an axis' candidates (_cryosweep_nbins: the fit inset's T^2
        # labels are 3-4 digits wide; at nbins=6 "250 500 750" ran together)
        nb = (getattr(iax, "_cryosweep_nbins", None) or {}).get(name, 6)
        cand = [v for v in MaxNLocator(nbins=nb, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
                if lo + 0.02 * span < v < hi - 0.02 * span]
        if len(cand) < 2:
            continue
        axis.set_major_locator(FixedLocator(cand))
        axis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
        best = None
        for side, kw in enumerate(settings[name]):
            iax.tick_params(axis=name, **kw)
            if name == "x":
                iax.tick_params(axis="x", pad=-(axis.get_ticklabels()[0].get_fontsize() + 3.0))
            else:
                iax.tick_params(axis="y", pad=-3.0)
            ticks = axis._update_ticks()
            frame = iax.get_window_extent(rend)
            rows = []
            for tk in ticks:
                lab = tk.label2 if side == 1 else tk.label1
                if name == "y":
                    lab.set_horizontalalignment("right" if side == 1 else "left")
                lab.set_text(f"{tk.get_loc():g}")
                bb = lab.get_window_extent(rend)
                box = (bb.x0 - pad, bb.y0 - pad, bb.x1 + pad, bb.y1 + pad)
                inside = (frame.x0 + 1 <= bb.x0 and bb.x1 <= frame.x1 - 1
                          and frame.y0 + 1 <= bb.y0 and bb.y1 <= frame.y1 - 1)
                hits = _ink_touches(box, ink_xy, ink_r, 0.0)
                clash = any(bb.overlaps(o) for o in obst + chosen_boxes)
                if name == "y" and x_row is not None and bb.y0 < x_row + pad:
                    clash = True       # r2 (fit inset): no y label on the x label row
                rows.append((tk.get_loc(), bb, inside and not clash, hits))
            # clear labels, greedily kept apart from each other (no two boxes meet)
            keep = []
            for v, bb, ok, hits in rows:
                if ok and hits == 0 and not any(bb.overlaps(k[1]) for k in keep):
                    keep.append((v, bb))
            score = (len(keep), -side)
            if best is None or score > best[0]:
                best = (score, side, keep, rows)
        (_n, _s), side, keep, rows = best
        backed = False
        for tk in axis.get_major_ticks():                  # a previous draw's backing
            tk.label1.set_bbox(None); tk.label2.set_bbox(None)
        if len(keep) < 2:
            # projfix (2026-11-29): fewer than two clear labels inside the frame -> the plain
            # look, labels outside the inset frame (x below, y left), when at least two of
            # them sit clear of every axes' ink and text there. Never a label on the data.
            out = _inset_outside_labels(iax, axis, name, rend, chosen_boxes, pad)
            if out is not None:
                chosen_boxes.extend(out)
                continue
        if len(keep) < 2:
            # nothing better: the two usable labels with the fewest hits, kept apart, backed
            usable = sorted([r for r in rows if r[2]], key=lambda r: (r[3], r[0]))
            keep = []
            for v, bb, _ok, _h in usable:
                if not any(bb.overlaps(k[1]) for k in keep):
                    keep.append((v, bb))
                if len(keep) == 2:
                    break
            backed = True
        iax.tick_params(axis=name, **settings[name][side])
        if name == "y":
            for t in axis.get_ticklabels(which="major") + [tk.label2 for tk in axis.get_major_ticks()]:
                t.set_horizontalalignment("right" if side == 1 else "left")
        shown = [v for v, _bb in keep]
        axis.set_major_formatter(FuncFormatter(
            lambda v, _p, shown=tuple(shown): (f"{v:g}" if any(np.isclose(v, s, rtol=0,
                                               atol=1e-9 * max(1.0, abs(s))) for s in shown)
                                               else "")))
        if backed:
            for tk in axis.get_major_ticks():
                for lab in (tk.label1, tk.label2):
                    lab.set_bbox({"boxstyle": "square,pad=0.1", "facecolor": "white",
                                  "edgecolor": "none", "alpha": 0.85})
        chosen_boxes.extend(bb for _v, bb in keep)


_RHO_SPIKE_MULT = 8.0    # strip only y > this multiple of the line's p90 — real contact-glitch
_RHO_SPIKE_Q = 90.0      # spikes run ~200-340× the bulk; the strongest legitimate rho(T) rise on
                         # file (dense-low-T monotone ramps incl.) keeps max/p90 ≲ 1.2, so a whole
                         # decade+ of headroom separates the two populations.


def _rho_insulating_labels(results, kind, spec, style):
    """Legend labels of plotted rho(T) series whose underlying curve is classified 'insulating'.
    Curve identity travels on the Series.key (`b{ch}:T:{field}:{dir}`, catalog); we map each
    plotted key to its curve's classification straight from the analyzer result. A label shared
    by >1 curve is protected whenever ANY of them is insulating (conservative — worst case skips
    a glitch, never deletes a genuine low-T divergence)."""
    protected = set()
    for r in results:
        classif = {}
        for b in (r.data or {}).get("bridges", []):
            ch = b.get("channel")
            for c in b.get("rho_t_curves", []):
                key = f"b{ch}:T:{_held(c.get('held_field_oe'), '%.0f')}:{c.get('direction', 0)}"
                classif[key] = c.get("classification")
        for s in select_series(kind.series(r, field_unit=style.field_unit), spec):
            if classif.get(s.key) == "insulating":
                protected.add(_display_label(series_label(r, s), _series_channel(r, s, kind),
                                             style))
    return protected


def _rho_strip_spikes(ax, spec, style, protected=frozenset()):
    """Display-only: break each rho(T) data line at extreme UPPER spikes (contact glitches /
    instrument sentinels — real files carry points hundreds of × the bulk clustered at the ramp
    ends). A point is a spike only when it exceeds _RHO_SPIKE_MULT × the line's own upper
    quantile (p90): quantile-relative, NOT median±MAD — a median/MAD envelope mis-fires on a
    smooth monotone ramp whose sampling is dense at low T (the low-T plateau owns the median and
    the tiny MAD makes the ramp's legitimate upper half read as a "tail"; regression caught by
    the controller re-gate on rho_sc_synth ch2).

    A ≥8× excursion past p90 CAN come from a smooth curve's shape — a densely-sampled-at-high-T /
    sparse-at-low-T Arrhenius insulator (ρ ∝ e^{Ea/T}) piles its p90 near the bulk and its genuine
    diverging low-T points sit far above it. Those points are real, so curves the analyzer
    classified 'insulating' (`protected` labels) are skipped entirely — the multiple only strips
    off-scale glitches on metallic/non-monotonic ramps where the p90 headroom argument holds.
    Spikes are set to NaN so (a) the connect-line no longer draws a full-height vertical stripe and
    (b) autoscale/robust-view frame the bulk. Upper side only — a superconducting drop to ~0 is
    never removed. gid!=None (fit/refline) untouched; analyzer data + CSV unchanged. Gated on
    robust_view (off -> raw)."""
    use = spec.robust_view if spec.robust_view is not None else style.robust_view
    if not use or ax.get_yscale() != "linear":
        return
    for ln in ax.lines:
        if ln.get_gid() is not None:                 # data lines only
            continue
        if str(ln.get_label()) in protected:         # insulating curve -> real low-T divergence
            continue
        y = np.asarray(ln.get_ydata(), float)
        finite = np.isfinite(y)
        if int(finite.sum()) < 8:
            continue
        hi = float(np.percentile(y[finite], _RHO_SPIKE_Q))
        if not (np.isfinite(hi) and hi > 0):         # non-positive scale: no meaningful multiple
            continue
        spike = finite & (y > _RHO_SPIKE_MULT * hi)
        if not spike.any():
            continue
        y2 = y.copy(); y2[spike] = np.nan
        ln.set_ydata(y2)


def _legend_avoiding(ax, spec, style, inset_present=False, annotation_present=False):
    """Place a legend that must avoid a corner-pinned inset and/or annotation (PQ-4 fix wave).

    Named for rho(T), where it was first needed, but nothing in it is rho-specific — the 1/chi
    panel reuses it for the same defect: a Curie-Weiss annotation is pinned at upper-left and
    matplotlib's "best" cannot see text, so on a multi-curve file it drops the legend straight
    on top of the annotation. De-duplicates repeated fit labels (each
    channel's power-law overlay shares the one 'power-law fit' entry) and, in auto mode, chooses
    the inside corner that avoids BOTH the lower-right inset and the upper-left annotation box —
    neither of which is a line artist, so matplotlib's own 'best' cannot see them and would drop
    the legend on top of / behind them (and, when wide, off the right figure edge). Falls back to
    the shared outside-right relocation when no inside corner is clear (grows the canvas -> never
    clipped). Explicit user legend_loc still wins."""
    legend_on = spec.legend_on if spec.legend_on is not None else style.legend_on
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        _acted.mark("spec.legend_on")           # D4
    if not legend_on:
        return
    seen, H, L = set(), [], []
    for h, l in zip(handles, labels):
        if not l or l.startswith("_") or l in seen:
            continue
        seen.add(l); H.append(h); L.append(l)
    if not H:
        return
    legend_sz = style.legend_size if style.legend_size is not None else style.font_pt - 1
    prop = {"size": legend_sz}
    if style.font_family:
        prop["family"] = style.font_family
    # Placement delegates to _draw_legend's occupancy chooser, which MEASURES the inset and
    # annotation bboxes (they are obstacle rects) instead of trusting these two booleans —
    # kept in the signature so call sites don't churn, no longer read.
    #
    # "best" is no longer pinned inside (figure review, 2026-11-20; was PQ-4): a legend may not
    # sit on the data. The chooser keeps a clear inside spot when there is one, and otherwise
    # relocates the legend outside, fitted into the exact-mm canvas (2026-11-16) -- the size
    # argument for pinning is gone. The small-canvas dodge still acts on an inside legend.
    _draw_legend(ax, prop, style, spec, H)


def render_resistivity(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "resistivity_rho_t", spec, style)
    _plot_data(ax, results, kind, spec, style, overlay)
    # Effective y-scale is resolved in _finish; compute it here so spike-strip (which runs before
    # _finish) matches robust-view's "linear only" contract -- on a log request neither fires.
    eff_yscale = spec.yscale if spec.yscale is not None else kind.default_yscale
    if overlay is None and eff_yscale == "linear":
        _rho_strip_spikes(ax, spec, style, _rho_insulating_labels(results, kind, spec, style))
    if overlay is None and _acted.flag(spec, "fit_line", has=any(
            b.get("power_law") for r in results for b in (r.data or {}).get("bridges", []))):
        want = _fit_lines_wanted(spec, _RHO_T_FITS)
        for r in results:
            for b in (r.data or {}).get("bridges", []):
                f = b.get("power_law")
                if "power_law" in want and f and \
                        not (set(f.get("quality_flags") or []) & NO_FIT_LINE_FLAGS):
                    lo, hi = f["fit_range"]
                    p = f["params"]
                    T = np.linspace(lo, hi, 50)
                    yfit = p["rho0"] + p["A"] * np.power(T, p["n"])
                    ln = _fit_plot(ax, T, yfit, style,
                                   series_color=_rho_bridge_color(ax, b),
                                   label="power-law fit", linestyle="--")
                    if lo > 0.0:
                        # continuation to T = 0: the intercept is rho0, the residual
                        # resistivity the annotation reports
                        Te = np.linspace(0.0, lo, 40)
                        _extrap_plot(ax, Te, p["rho0"] + p["A"] * np.power(Te, p["n"]),
                                     style, ln.get_color(), yfit)
                    if spec.fit_window_shade:
                        _hc_fit_window_shade(ax, [lo, hi])
    _f, unit = _rho_axis_autoscale(ax)
    inset_present = False
    annotation_present = False
    ann_text = None
    hide_ann = False
    _iax = None
    if overlay is None and results:
        d0 = results[0].data or {}
        _rho_tc_markers(ax, d0, spec, style)
        # N6 (verify round 1): --no-annotation only hides the block. The block is still laid
        # out (invisible) so the inset and the legend take the places they take with it:
        # hiding it must not bring in the inset or move the legend below the plot
        ann_text = _rho_annotation(ax, d0, style, _f, unit, spec, kind)
        annotation_present = ann_text is not None
        hide_ann = (not _acted.flag(spec, "annotation", has=annotation_present)
                    and ann_text is not None)
        shown = {s.group.split()[-1] for s in
                 select_series(kind.series(results[0], field_unit=style.field_unit), spec)
                 if s.group}
        _iax = _rho_lowt_inset(ax, d0, spec, style, _f, unit,
                               shown={b.get("channel") for b in d0.get("bridges", [])
                                      if str(b.get("channel")) in shown})
        inset_present = _iax is not None
    # Draw the legend ourselves (draw_legend=False) so it can dodge the lower-right inset and the
    # upper-left annotation, which matplotlib's own placement is blind to (D2/D3 fix wave).
    _finish(ax, kind, spec, style, "Temperature (K)", f"ρ ({unit})", draw_legend=(overlay is not None))
    if overlay is None:
        _legend_avoiding(ax, spec, style, inset_present, annotation_present)
        loc = spec.legend_loc if spec.legend_loc is not None else style.legend_loc
        if annotation_present and loc == "best":       # auto placement only; a pinned loc is the user's call
            _install_legend_dodge(fig, ax, ann_text, _iax)
        if hide_ann:                                   # N6: hidden after the layout used it
            ann_text.set_visible(False)
            ann_text.set_gid("annotation_hidden")
    return fig

#: R16: viridis clipped to _ORDERED_CMAP_SPAN (no pale yellow on white), the MR kinds' default
#: T colormap -- the same span as the ordered-family colouring of the other T-coloured kinds
_MR_CMAP = "cryosweep_viridis_clipped"
if _MR_CMAP not in matplotlib.colormaps:
    matplotlib.colormaps.register(matplotlib.colors.ListedColormap(
        matplotlib.colormaps["viridis"](np.linspace(*_ORDERED_CMAP_SPAN, 256)), name=_MR_CMAP))


def _mr_journal_style(style):
    """MR default craft (PQ-4 Task 8): T-ordered colormap dark->light. R16 (2026-11-22): the
    marker edge follows the series' line colour (the temperature colour; black edges made the
    loops impossible to tell apart) and the colormap is viridis clipped to
    _ORDERED_CMAP_SPAN. Applied only when the user has set neither colormap nor palette, so
    either knob opts out; an explicit edge_color / edge_width still wins."""
    if style.colormap is not None or style.palette is not None:
        return style
    return style.model_copy(update={
        "colormap": _MR_CMAP,
        "edge_color": style.edge_color,
        "edge_width": style.edge_width if style.edge_width is not None else 0.8,
    })


def _apply_loop_lines_only(fig):
    """R16: PlotSpec.loop_lines_only -- every data line of the figure (and its legend handle)
    as a plain line without markers."""
    for ax in fig.axes:
        for ln in _plotted_data_lines(ax):
            ln.set_marker("None")
            if ln.get_linestyle() in ("None", "none", "", " "):
                ln.set_linestyle("-")
        leg = ax.get_legend()
        if leg is not None:
            # the drawn handles and the source handles a later refit rebuilds the box from
            # (an outside legend's _cryosweep_src: the T4 per-channel grey keys, say)
            src = list(getattr(leg, "_cryosweep_src", ((),))[0])
            for h in list(getattr(leg, "legend_handles", [])) + src:
                if hasattr(h, "set_marker") and hasattr(h, "get_linestyle"):
                    h.set_marker("None")
                    if h.get_linestyle() in ("None", "none", "", " "):
                        h.set_linestyle("-")

def render_resistivity_mr(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "resistivity_mr", spec, style)
    _plot_data(ax, results, kind, spec, _mr_journal_style(style), overlay)
    _finish(ax, kind, spec, style, _field_axis_label("Field", style), "ρ (Ohm·cm)")
    return fig

_MR_PART_NOTES = {
    "even": "even part (branch-paired: Hall pickup removed)",
    "raw": "raw loop (one branch: may include Hall pickup)",
    "even+raw": "filled: even part · hollow: raw loop",
    "odd": "odd part (Hall pickup) / ρ(0)",
}




def _mr_parts_note(ax, results, kind, spec, style, display=None, extra=None):
    """Say on the figure which part of the loops is drawn (PlotSpec.mr_parts). Only when a
    loop was separated: without an even part there is no choice and the figure is unchanged.
    `display` (an R13 PlotSpec.mr_display mode): its wording, with the same rho(0) clause and
    the same round-6 clause naming the loops left out (or drawn raw)."""
    from cryosweep_core.plotting.catalog import select_mr_parts
    series = [s for r in results for s in kind.series(r, field_unit=style.field_unit)]
    if not any(s.part in ("even", "odd") for s in series):
        return
    mode = "even" if display is not None else (spec.mr_parts or "even")
    if display is not None:
        text = _MR_DISPLAY_NOTES[display][0]
    else:
        text = _MR_PART_NOTES[mode]
        if mode == "even" and any(s.part == "raw" for s in select_mr_parts(series, mode)):
            text += "; “raw” = loop not separated"
    missing = _mr_no_even_clause(results, kind, spec) if mode == "even" else None
    # T1 (stage C): one caption below the figure, built from clauses (variants, longest
    # first); the mode clause is mandatory and is never dropped, at any canvas width.
    shorts = _MR_DISPLAY_NOTES[display][1:] if display is not None else _MR_PART_SHORT[mode]
    clauses = [(_CAP_MODE, [text] + [v for v in shorts if v != text], True)]
    # R9: which zero-field readings the even/odd parts are normalised by (not for the raw
    # loop, whose rho(0) is the one-branch value)
    base = _mr_rho0_baseline_label(results) if mode != "raw" else None
    if base:
        clauses.append((_CAP_RHO0, _rho0_clause(base), False))
    if missing:
        # loops left out of an even figure are ALWAYS named (R9 round 6)
        clauses.append((_CAP_MISSING, list(missing), True))
    for clause in (extra or ()):
        clauses.append((_CAP_EXTRA, list(clause), True))
    _caption_clauses(ax.get_figure(), clauses)


def _mr_no_even_clause(results, kind, spec):
    """(full, brief, count) text naming the loops an "even" MR figure leaves out (drawn raw
    with mr_raw_fallback), or None. Restricted to the loops PlotSpec.curves selects."""
    from cryosweep_core.plotting.catalog import mr_no_even_loops
    rows = [r for res in results for r in mr_no_even_loops(res, kind.key)]
    if spec.curves is not None:
        keys = set(spec.curves)
        rows = [r for r in rows if r[0] in keys or any(k.startswith(r[0] + ":") for k in keys)]
    if not rows:
        return None
    _acted.mark("spec.mr_raw_fallback")       # D4: a loop without an even part is on it
    multi = len({r[1] for r in rows}) > 1 or any(
        len((res.data or {}).get("bridges", [])) > 1 for res in results)
    def lab(r):
        t = "?" if r[2] is None else f"{r[2]:.3g} K"
        return f"Ch{r[1]} {t}" if multi else t
    by = {}
    for r in rows:
        by.setdefault(r[3], []).append(lab(r))
    head = "raw, no even part" if spec.mr_raw_fallback else "no even part"
    full = f"{head}: " + "; ".join(f"{', '.join(v)} ({k})" for k, v in by.items())
    brief = f"{head}: " + ", ".join(lab(r) for r in rows)
    count = f"{head}: {len(rows)} loop{'s' if len(rows) > 1 else ''}"
    return full, brief, count


#: figure wording of the even-MR zero-field baseline (resistivity.mr_rho0_baseline)
_MR_RHO0_LABELS = {"remanent_pair": "remanent pair", "main_post_mean": "main/post mean"}
_MR_RHO0_DOWN_LABELS = {"interpolate": "down(0) interpolated", "nearest": "down(0) nearest"}


def _mr_rho0_baseline_label(results):
    """The rho(0) baseline behind the separated loops on the figure, or None (no loop has a
    rho(0)); "mixed" when results analysed with different baselines share one figure. Loops on
    the owner-decided pre-loop fallback (flag rho0_preloop_fallback) are named in one short
    clause, "; ρ(0) pre-loop for 2 K"."""
    got, band, pre = set(), False, set()
    for r in results:
        d = r.get("data", {}) if isinstance(r, dict) else getattr(r, "data", None)
        for b in (d or {}).get("bridges", []):
            for c in b.get("rho_h_curves", []):
                sym = c.get("symmetrization") or {}
                if sym.get("rho_zero_field") is not None and sym.get("rho0_baseline"):
                    got.add((sym["rho0_baseline"], sym.get("rho0_down_method") or ""))
                    band = band or sym.get("rho0_end_reading") is not None
                    if ("rho0_preloop_fallback" in (sym.get("flags") or [])
                            and c.get("held_temp_k") is not None):
                        pre.add(float(c["held_temp_k"]))
    if not got:
        return None
    tail = ("; ρ(0) pre-loop for " + ", ".join(f"{v:g}" for v in sorted(pre)) + " K"
            if pre else "")
    if len(got) > 1:
        return "mixed" + tail
    return _mr_rho0_base_label(got.pop(), band) + tail


def _mr_rho0_base_label(got, band):
    base, down = got
    label = _MR_RHO0_LABELS.get(base, "?")
    if base == "remanent_pair" and band:
        # owner: return(0) = the last swept reading; the 0 T end-reading band is in the CSV
        return "swept pair" + ("" if down == "interpolate" else f", {_MR_RHO0_DOWN_LABELS.get(down, '?')}")             + "; end-reading band in CSV"
    if base == "remanent_pair" and down in _MR_RHO0_DOWN_LABELS:
        label += f", {_MR_RHO0_DOWN_LABELS[down]}"
    return label


#: shorter forms of the MR parts note, longest first (narrow canvases, GUI cards)
_MR_PART_SHORT = {
    "even": ("even part (Hall pickup removed)", "even part"),
    "raw": ("raw loop (may include Hall pickup)", "raw loop"),
    "even+raw": ("filled: even · hollow: raw", "even + raw"),
    "odd": ("odd part / ρ(0)", "odd part"),
}


class _FitNote(matplotlib.text.Text):
    """A one-line note above an axes that must not drive the layout. For the layout engine
    its extent is clipped to the axes' own x-span, so a long note never shrinks the axes
    (constrained layout used to give it the width, the axes shrank, the note did not:
    0.50 -> 0.23 -> 0.09 of the width over three redraws). When drawn it shows the longest
    of `variants` that fits between its anchor and the canvas edge, else nothing -- so every
    redraw is the same."""

    def __init__(self, *args, variants=(), **kwargs):
        super().__init__(*args, **kwargs)
        self._variants = list(variants) or [self.get_text()]

    def _raw_extent(self, renderer):
        return super().get_window_extent(renderer)

    def get_window_extent(self, renderer=None, dpi=None):
        # measured on the first variant whatever was drawn last: the variants differ in
        # height (parentheses, "ρ"), and a layout that followed the drawn one moved the axes
        # between redraws
        drawn = self._text
        self._text = self._variants[0]
        try:
            bb = super().get_window_extent(renderer, dpi)
        finally:
            self._text = drawn
        ax = self.axes
        if ax is None or not self.get_visible():
            return bb
        ab = ax.get_window_extent(renderer)
        x0, x1 = max(bb.x0, ab.x0), min(bb.x1, ab.x1)
        return matplotlib.transforms.Bbox([[x0, bb.y0], [max(x0, x1), bb.y1]])

    def draw(self, renderer):
        fig = self.get_figure(root=True) if hasattr(self, "get_figure") else self.figure
        limit = fig.bbox.x1 - 2.0 * fig.dpi / 72.0
        chosen = ""
        for v in self._variants:
            self._text = v
            if self._raw_extent(renderer).x1 <= limit:
                chosen = v
                break
        self._text = chosen
        if chosen:
            super().draw(renderer)
        self.stale = False


_MR_DISPLAY_NOTES = {
    "mirrored": ("even part, mirrored to ±B (Hall pickup removed)", "even part, mirrored",
                 "even, mirrored"),
    "half": ("even part, B ≥ 0 (Hall pickup removed)", "even part, B ≥ 0", "even, B ≥ 0"),
    "both_pairs": ("even part from both time-reversal pairs", "even part, both pairs",
                   "even, both pairs"),
    # keyed by code path: paired single panel (even+raw, raw lines) / paired stacked layout
    "paired_lines": ("lines: raw branches · symbols: even part", "lines raw · symbols even",
                     "raw + even"),
    "paired_stacked": ("top: even part · bottom: odd part / ρ(0)", "even (top) · odd (bottom)",
                       "even · odd"),
}


def _mr_kind_with(kind, fn):
    """`kind` whose series pass through fn(list[Series]) -> list[Series] (R13 displays)."""
    import dataclasses
    return dataclasses.replace(
        kind, series=lambda r, field_unit="Oe": fn(kind.series(r, field_unit=field_unit)))


def _mirror_caption_variants(sign):
    """Caption wording, longest first; `sign` = the sign of B the pairs were measured at."""
    m, o = ("+B", "−B") if sign > 0 else ("−B", "+B")
    first = "down" if sign > 0 else "up"
    return [f"Points at {o} are mirrored from {m}: the even part is symmetric by construction "
            f"(one measured pair, {first}({m}) and return({o}), per |B|)",
            f"Points at {o} mirrored from {m} (one measured pair, {first}({m}) and "
            f"return({o}), per |B|)",
            f"{o} points mirrored from {m} (pair {first}({m}), return({o}))",
            f"{o} points mirrored from {m}"]


class _FigCaption(matplotlib.text.Text):
    """The caption under the whole figure (R13 mirroring note; T1/L4 clauses). Registered as
    the figure's supxlabel, so constrained layout reserves its height below the axes and the
    x labels -- it never sits on the data. At draw time it prints the longest variant that
    fits the canvas width on ONE line; when no variant keeping every clause fits one line, it
    prints every clause at its SHORTEST wording on TWO lines (broken between clauses, never
    mid-clause; owner 2026-11-28/29) before it drops an optional clause; failing all, the
    shortest variant: it is never dropped. Its layout extent is the first variant's (clipped to the canvas)
    while one line is printed, else the two-line text's, so the layout reserves the second
    line and redraws (GUI resize, export) give the same layout."""

    def __init__(self, *args, variants=(), keep_all=(), short=(), **kwargs):
        super().__init__(*args, **kwargs)
        self._variants = list(variants) or [self.get_text()]
        self._keep_all = list(keep_all)  # the variants with every clause, one line
        self._short = list(short)        # every clause at its shortest (the two-line text)
        self._layout_lines = None    # the lines the last layout extent reserved

    def _raw_extent(self, renderer):
        return super().get_window_extent(renderer)

    def _fig(self):
        return self.get_figure(root=True) if hasattr(self, "get_figure") else self.figure

    def _wraps(self, renderer):
        """The shortest clauses on two lines, broken between clauses, narrowest first."""
        out = []
        for t in _two_line_texts(self._short):
            self._text = t
            out.append((self._raw_extent(renderer).width, t))
        return [t for _w, t in sorted(out, key=lambda x: x[0])]

    def _choose(self, renderer, max_lines=2, obstacles=True):
        """(text, (x, ha), lines) to print at this canvas width. Leaves the artist's text and
        place as they were. The layout extent chooses without the obstacles (they move with
        the layout, so the reserved height would change from draw to draw)."""
        fig = self._fig()
        saved = (self._text, self._x, self._horizontalalignment)
        pad = 2.0 * fig.dpi / 72.0
        # obstacles: the "n series (no legend; see CSV)" summary, which sits outside the
        # axes and is not in the layout -- the caption must never print over it
        obst = [t.get_window_extent(renderer) for a in fig.axes for t in a.texts
                if t.get_gid() == LEGEND_SUMMARY_GID and t.get_visible() and t.get_text()
                ] if obstacles else []
        x_left = pad / fig.bbox.width if fig.bbox.width else 0.0
        places = ((0.5, "center"), (x_left, "left"))

        def fits(t):
            for x, ha in places:
                self._text = t
                self._x, self._horizontalalignment = x, ha
                e = self._raw_extent(renderer)
                if (e.x0 >= fig.bbox.x0 + pad - 0.5 and e.x1 <= fig.bbox.x1 - pad
                        and not any(e.overlaps(o) for o in obst)):
                    return (x, ha)
            return None
        keep_all = self._keep_all
        chosen = None
        try:
            for v in keep_all:                         # one line, every clause
                pl = fits(v)
                if pl is not None:
                    chosen = (v, pl, 1)
                    break
            if chosen is None and max_lines >= 2:      # two lines, every clause shortest
                for t in self._wraps(renderer):
                    pl = fits(t)
                    if pl is not None:
                        chosen = (t, pl, 2)
                        break
            if chosen is None:                         # one line, today's shortening
                for v in self._variants:
                    pl = fits(v)
                    if pl is not None:
                        chosen = (v, pl, 1)
                        break
            if chosen is None:
                chosen = (self._variants[-1], places[1], 1)
        finally:
            self._text, self._x, self._horizontalalignment = saved
        return chosen

    def get_window_extent(self, renderer=None, dpi=None):
        fig = self._fig()
        drawn = self._text
        two = None
        if fig is not None:
            rend = renderer if renderer is not None else fig._get_renderer()
            t, _pl, lines = self._choose(rend, obstacles=False)
            self._layout_lines = lines
            if lines == 2:
                two = t
        try:
            self._text = self._variants[0]
            bb = super().get_window_extent(renderer, dpi)
            if two is not None:
                # the second line's height; the width stays the first variant's, so a panel-
                # mode canvas (sized from its decorations) is as wide as with one line
                self._text = two
                b2 = super().get_window_extent(renderer, dpi)
                bb = matplotlib.transforms.Bbox([[bb.x0, min(bb.y0, b2.y0)],
                                                 [bb.x1, max(bb.y1, b2.y1)]])
        finally:
            self._text = drawn
        if fig is None:
            return bb
        x0, x1 = max(bb.x0, fig.bbox.x0), min(bb.x1, fig.bbox.x1)
        return matplotlib.transforms.Bbox([[x0, bb.y0], [max(x0, x1), bb.y1]])

    def draw(self, renderer):
        fig = self._fig()
        if fig is None:                           # removed while a draw was iterating
            return
        # never more lines than the layout reserved (no overlap with the x labels)
        text, place, _lines = self._choose(renderer, max_lines=self._layout_lines or 2)
        self._text = text
        self._x, self._horizontalalignment = place     # no stale: a draw-time fit
        super().draw(renderer)
        self.stale = False


def _add_mirror_caption(fig, style, sign, mandatory=True):
    """R13: the mirroring clause of the figure caption (T1: merged into the one caption).
    Mandatory (never dropped at a small canvas) unless the mode clause itself already says
    "mirrored": a figure with mirrored points must say so at every size (both_pairs one-pair
    fallback, half)."""
    _caption_clauses(fig, [(_CAP_MIRROR, _mirror_caption_variants(sign), mandatory)])


# ---- T1 / L4 (consolidation stage C): ONE caption below the figure ----
# Every clause is (order, variants longest first, mandatory). The caption prints the longest
# composition that fits the canvas width; optional clauses go first, then every clause is
# shortened; a mandatory clause (the MR mode, the loops left out, the loop filter, "binned")
# is never dropped -- its shortest form stays at any width. The full wording of every clause
# goes into the export metadata (export.save_figure).
_CAP_MODE, _CAP_RHO0, _CAP_MISSING, _CAP_EXTRA, _CAP_FILTER, _CAP_BINNED, _CAP_MIRROR,     _CAP_KEY = range(8)
CAPTION_GID = "figure_caption"
_CAP_SEP = " · "


def _rho0_clause(base):
    short = (base.replace("remanent pair", "rem. pair")
             .replace("down(0) interpolated", "interp.").replace("down(0) nearest", "nearest")
             .replace("; end-reading band in CSV", ""))
    return [f"ρ(0): {base}"] + ([f"ρ(0): {short}"] if short != base else [])


def _caption_clauses(fig, clauses):
    """Add clauses to the figure's caption (installed by _render_kind_canvas)."""
    reg = getattr(fig, "_cryosweep_caption_clauses", None)
    if reg is None:
        reg = fig._cryosweep_caption_clauses = []
    for c in clauses:
        order, variants, mandatory = c
        v = [x for x in dict.fromkeys(variants) if x]
        if v and (order, tuple(v)) not in [(o, tuple(w)) for o, w, _m in reg]:
            reg.append((order, v, bool(mandatory)))


def compose_caption(clauses) -> list:
    """The caption variants, longest first: every clause at its longest; then the optional
    clauses' short forms, the mode clause's short forms, the optional clauses dropped (last
    first), the other mandatory clauses' short forms (the loops left out keep their reason
    the longest, R9 round 6). The last variant holds every mandatory clause at its shortest:
    the mode clause is never dropped."""
    return _compose_caption(clauses)[0]


def _two_line_texts(parts):
    """Every break of the clauses `parts` onto two lines, between clauses (a clause that holds
    a " · " itself, e.g. "filled: even part · hollow: raw loop", is never split); the first
    line keeps the separator, so the text reads the same joined."""
    return [_CAP_SEP.join(parts[:i]) + _CAP_SEP.rstrip() + "\n" + _CAP_SEP.join(parts[i:])
            for i in range(1, len(parts))]


def _shortest_clauses(clauses):
    """Every clause at its shortest wording, in caption order (the two-line caption)."""
    return [c[1][-1] for c in sorted(clauses, key=lambda c: c[0]) if c[1]]


def _compose_caption(clauses):
    """(compose_caption's variants, the variants that keep every clause): the latter are the
    variants up to the first drop, then the other mandatory clauses shortened with every
    clause kept. The caption tries those on one line, then on two lines, before it drops an
    optional clause (owner 2026-11-28)."""
    cl = sorted(clauses, key=lambda c: c[0])
    if not cl:
        return [], []
    level = [0] * len(cl)
    keep = [True] * len(cl)

    def text():
        return _CAP_SEP.join(c[1][min(level[k], len(c[1]) - 1)]
                             for k, c in enumerate(cl) if keep[k])
    out = [text()]
    opt = [k for k, c in enumerate(cl) if not c[2]]
    mode = [k for k, c in enumerate(cl) if c[2] and c[0] == _CAP_MODE]
    rest = [k for k, c in enumerate(cl) if c[2] and c[0] != _CAP_MODE]

    def shorten(group):
        for k in reversed(group):
            while level[k] < len(cl[k][1]) - 1:
                level[k] += 1
                out.append(text())
    shorten(opt)                     # the optional clauses' short forms first
    shorten(mode)                    # then the mode wording
    n_all = len(out)                 # (every clause still in)
    saved = list(level)
    shorten(rest)                    # every clause kept, the others shortened too
    keep_all = [v for v in dict.fromkeys(out) if v]
    del out[n_all:]
    level[:] = saved
    for k in reversed(opt):          # then the optional clauses go (the rho(0) clause last)
        keep[k] = False
        out.append(text())
    shorten(rest)                    # the loops left out keep their reason the longest
    return [v for v in dict.fromkeys(out) if v], keep_all


def caption_full(fig) -> str | None:
    """The caption's full wording (every clause at its longest), or None."""
    cl = getattr(fig, "_cryosweep_caption_clauses", None)
    if not cl:
        return None
    return _CAP_SEP.join(c[1][0] for c in sorted(cl, key=lambda c: c[0]))


def figure_caption(fig):
    """The figure's caption artist (T1/L4), or None."""
    c = getattr(fig, "_supxlabel", None)
    return c if c is not None and c.get_gid() == CAPTION_GID else None


def _binned_clause(fig):
    """L4: say on the figure that the drawn points are averaged (display only)."""
    out = []
    n = getattr(fig, "_cryosweep_thinned", None)
    thin = _thin_words(n) if n else None

    def with_thin(variants):
        # N1: a thinned binned figure shows every Nth bin, not every bin: say so
        if not thin:
            return list(variants)
        return [f"{v}, {thin[0]}" for v in variants[:-1]] + [f"{variants[-1]}, {thin[1]}"]
    b = getattr(fig, "_cryosweep_binned", None)
    if b:
        out.append((_CAP_BINNED, with_thin(list(b)), True))
    g = getattr(fig, "_cryosweep_gridded", None)
    if g:
        steps = sorted({float(st) for _bmax, st in g})
        w = "/".join(f"{v:g}" for v in steps)
        out.append((_CAP_BINNED, with_thin([f"points averaged on a field grid ({w} T steps)",
                                            f"field grid {w} T", "gridded"]), True))
    return out


def _thin_words(n):
    """(long, short) wording of PlotSpec.thin = n for the caption (N1)."""
    n = int(n)
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return (f"every {n}{suf} marker shown", f"every {n}{suf}")


def _look(fig, tag):
    """Record a declared look change of stage C on the figure (T1, L4, T4, fallback) for the
    tools/compare_tips.py classifier (CRYOSWEEP_LOOK_LOG); nothing else reads it."""
    looks = getattr(fig, "_cryosweep_looks", None)
    if looks is None:
        looks = fig._cryosweep_looks = set()
    looks.add(tag)


def _caption_strip(fig, on):
    """T1/L4: when a placement owns the bottom of the layout (a legend or a fit block below
    the plot), the caption leaves the layout and keeps the canvas bottom under it: the height
    (figure fraction) that placement must leave free; 0 when `on` is False or no caption."""
    cap = figure_caption(fig)
    if cap is None:
        fig._cryosweep_caption_strip = 0.0
        return 0.0
    cap.set_in_layout(not on)
    if not on:
        fig._cryosweep_caption_strip = 0.0
        return 0.0
    try:
        h = cap.get_window_extent(fig.canvas.get_renderer()).height
    except Exception:
        h = 0.0
    frac = (h + 4.0 * fig.dpi / 72.0) / max(fig.bbox.height, 1.0)
    fig._cryosweep_caption_strip = frac
    return frac


def _install_caption(fig, style):
    """T1/L4: the one caption under the figure, from the clauses its renderer and the
    binning/grid passes left. Registered as the figure's supxlabel, so constrained layout
    reserves its height below the x labels (never on the data)."""
    binned = _binned_clause(fig)
    if binned:                      # re-derived on every install (N1: thin comes later)
        reg = getattr(fig, "_cryosweep_caption_clauses", None)
        if reg:
            reg[:] = [c for c in reg if c[0] != _CAP_BINNED]
    _caption_clauses(fig, binned)
    clauses = getattr(fig, "_cryosweep_caption_clauses", None)
    if not clauses:
        return None
    variants, keep_all = _compose_caption(clauses)
    orders = {c[0] for c in clauses}
    if _CAP_MODE in orders or _CAP_FILTER in orders or _CAP_MIRROR in orders:
        _look(fig, "T1")
    if _CAP_BINNED in orders:
        _look(fig, "L4")
    if _CAP_KEY in orders:
        _look(fig, "T4")
    old = figure_caption(fig)
    if old is not None:
        old.remove()
    fam = {"fontfamily": style.font_family} if style.font_family else {}
    cap = _FigCaption(0.5, 0.01, variants[0], variants=variants, keep_all=keep_all,
                      short=_shortest_clauses(clauses),
                      ha="center", va="bottom",
                      fontsize=max(style.font_pt - 2, 7), color="0.3", gid=CAPTION_GID, **fam)
    cap.set_transform(fig.transSubfigure)
    cap.set_figure(fig)
    cap._autopos = True
    fig.texts.append(cap)
    cap._remove_method = fig.texts.remove
    fig._supxlabel = cap
    fig._cryosweep_caption_full = caption_full(fig)
    fig.stale = True
    return cap

def _mr_even_view(series_list, mode, info):
    """R13: the even series as `mode` draws them. info collects "mirrored" (signs of the
    mirrored loops) and "one_pair" (loops both_pairs had to mirror)."""
    from dataclasses import replace
    from cryosweep_core.plotting.catalog import genuine_half, mirror_half
    out = []
    for s in series_list:
        if s.part not in ("even", "odd"):
            out.append(s)
            continue
        src = getattr(s, "pair_src", None)
        if src is not None and len(src) == len(s.x):
            closed = "virgin" not in src and any(s.paired)
        else:
            closed = s.paired is not None and len(s.paired) == len(s.x) and all(s.paired)
        if mode == "both_pairs" and closed:
            # the return covers both signs: every genuine pair as measured, both signs (a
            # pair interpolated across a return gap -- "return_gap" -- is left out)
            ok = np.asarray(s.paired, bool) if s.paired is not None else np.ones(len(s.x), bool)
            sw = getattr(s, "switch_interp", None)
            sw = (np.asarray(sw, bool)[ok].tolist() if sw is not None and len(sw) == len(s.x)
                  else None)
            out.append(replace(s, x=np.asarray(s.x)[ok].tolist(),
                               y=np.asarray(s.y)[ok].tolist(), switch_interp=sw))
            continue
        b, y, sign = genuine_half(s.x, s.y, s.paired)
        if b.size == 0:
            continue
        if s.part == "even" and not np.any(b == 0):
            # the vertex: the zero-field pair of the rho(0) baseline (down(0) with the return's
            # arrival at 0), whose even value IS rho(0): MR_even(0) = 0 by definition
            b, y = np.concatenate([[0.0], b]), np.concatenate([[0.0], y])
        if mode == "paired":                            # genuine pairs, at their own sign
            o = np.argsort(sign * b, kind="stable")
            out.append(replace(s, x=(sign * b)[o].tolist(), y=y[o].tolist()))
            continue
        if mode == "half":
            out.append(replace(s, x=b.tolist(), y=y.tolist()))
            continue
        if mode == "both_pairs":
            info.setdefault("one_pair", []).append(s.label)
        x, yy = mirror_half(b, y)
        info.setdefault("mirrored", []).append(sign)
        out.append(replace(s, x=x.tolist(), y=yy.tolist()))
    return out


def _mr_auto_display(results, spec, style):
    """The display of a RESOLVED spec (mrmodel.resolve_mr). auto -> "mirrored" when a loop on
    the figure was separated and the parts are the default (owner, 2026-11-21); anything else
    keeps the pre-R13 figure ("measured")."""
    if spec.mr_display not in (None, "auto"):
        return spec.mr_display
    if spec.curves is not None or spec.mr_parts not in (None, "even"):
        return "measured"
    kind = _KIND["resistivity_mr_pct"]
    for r in _as_list(results):
        if any(s.part == "even" for s in kind.series(r, field_unit=style.field_unit)):
            return "mirrored"
    return "measured"


def _render_mr_display(results, spec, style):
    """R13: PlotSpec.mr_display on resistivity_mr_pct (the modes: _MR_DISPLAY_NOTES), from
    the resolved knobs (mrmodel.resolve_mr)."""
    from cryosweep_core.plotting.mrmodel import LOOP_KIND, resolved_spec
    spec = resolved_spec(spec or PlotSpec(), LOOP_KIND); style = style or GlobalStyle()
    mode = _mr_auto_display(results, spec, style)
    stacked = spec.mr_layout == "stacked"
    mst = _mr_journal_style(style)
    even_spec = spec.model_copy(update={"mr_parts": "even"})
    info: dict = {}
    view = _mr_kind_with(_KIND["resistivity_mr_pct"],
                         lambda ss: _mr_even_view(ss, mode, info))
    if stacked:                                    # paired, even over odd
        kind = _KIND["resistivity_mr_pct"]
        results = _as_list(results)
        fig = _new_fig(style)
        top, bot = fig.subplots(2, 1, sharex=True)
        _plot_data(top, results, view, even_spec, mst)
        odd_spec = spec.model_copy(update={"mr_parts": "odd"})
        try:
            _plot_data(bot, results, view, odd_spec, mst)
        except NothingToPlot:
            pass                                   # no loop separated: an empty odd panel
        _mr_parts_note(top, results, kind, spec, style, display="paired_stacked")
        bot.axhline(0, color="black", lw=0.8, gid="refline")
        _finish(top, kind, even_spec, style, "", "MR (%)")
        _finish(bot, kind, odd_spec, style, _field_axis_label("Field", style),
                "odd part / ρ(0) (%)", draw_legend=False)
        return fig
    results, kind, spec, style, fig, ax = _setup(results, "resistivity_mr_pct", spec, style)
    note_extra = []
    sw_marks = []
    if mode in ("mirrored", "half", "both_pairs"):
        n0 = len(ax.lines)
        plotted = _plot_data(ax, results, view, even_spec, mst)
        if mode == "both_pairs":
            sw_marks = _mr_switch_marks(ax, plotted, list(ax.lines[n0:]))
        if sw_marks:
            import warnings
            fig._cryosweep_mr_flags = [*getattr(fig, "_cryosweep_mr_flags", []),
                                       "both_pairs_interp_across_switch"]
            names = ", ".join(dict.fromkeys(lab for _l, _m, lab in sw_marks))
            warnings.warn("MR display: both_pairs: for " + names + " the mirror value of some "
                          "pairs is interpolated on the return across its switching; drawn "
                          "with × (flag both_pairs_interp_across_switch)", stacklevel=2)
            note_extra.append(_MR_SWITCH_NOTE)
        if info.get("mirrored"):
            signs = info["mirrored"]
            _add_mirror_caption(fig, style, 1.0 if signs.count(1.0) >= len(signs) / 2 else -1.0,
                                mandatory=mode != "mirrored")
        if info.get("one_pair"):
            import warnings
            fig._cryosweep_mr_flags = [*getattr(fig, "_cryosweep_mr_flags", []),
                                       "both_pairs_one_pair_mirrored"]
            warnings.warn("MR display: both_pairs: only one time-reversal pair per |B| for "
                          f"{', '.join(info['one_pair'])}; drawn mirrored "
                          "(flag both_pairs_one_pair_mirrored)", stacklevel=2)
    else:                         # paired: even+raw, raw as thin lines under even symbols
        raw_spec = spec.model_copy(update={"mr_parts": "raw"})
        n0 = len(ax.lines)
        raw_plotted = _plot_data(ax, results, kind, raw_spec, mst)
        raw = list(ax.lines[n0:])
        n1 = len(ax.lines)
        plotted = _plot_data(ax, results, view, even_spec, mst)
        sym = list(ax.lines[n1:])
        by_loop = {s.part_of: ln for (_r, s), ln in zip(plotted, sym) if s.part == "even"}
        lw = 0.6 * (style.loop.line_width if style.style_roles else style.line_width)
        for (_r, s), ln in zip(raw_plotted, raw):
            twin = by_loop.get(s.part_of)
            if twin is not None:
                ln.set_color(twin.get_color())
                ln.set_label("_nolegend_")
                ln.set_marker("None"); ln.set_linestyle("-"); ln.set_linewidth(lw)
                ln.set_zorder(1.5)
            else:          # no even part: round 6 -- left out (named by the note), or drawn
                ln.remove()  # hollow + dashed by the even selection when mr_raw_fallback
        rs = style.sparse
        for (_r, s), ln in zip(plotted, sym):
            if s.part != "even":
                if s.role == "two_point":          # round-6 fallback: hollow + dashed
                    ln.set_linestyle("--"); ln.set_markerfacecolor("none")
                    ln.set_linewidth(lw)
                    ln._cryosweep_role_done = True
                continue
            if style.style_roles:
                if rs.marker_fill == "open":
                    ln.set_markerfacecolor("none")
                size = getattr(style, "marker_size", None)      # explicit size wins
                ln.set_markersize(size if size is not None else rs.marker_size)
                ln._cryosweep_role_done = True     # symbols: never the dense loop role's line
            ln.set_linestyle("None")
            ln.set_zorder(2.5)
    if spec.curves is None or note_extra:
        _mr_parts_note(ax, results, kind, spec, style,
                       display="paired_lines" if mode == "paired" else mode, extra=note_extra)
    _finish(ax, kind, even_spec, style, _field_axis_label("Field", style), "MR (%)")
    _settle_switch_marks(sw_marks)
    return fig


#: both_pairs note clause for pairs flagged both_pairs_interp_across_switch, longest first
_MR_SWITCH_NOTE = ("×: mirror interpolated across the return's switching",
                   "×: interp. across switching", "× flagged")


def _mr_switch_marks(ax, plotted, lines):
    """both_pairs: an × over each point whose pair the analyzer flagged
    (both_pairs_interp_across_switch). The point itself stays in its series: flagged, not
    dropped. Returns [(data line, mark line, label)]."""
    out = []
    for (_r, s), ln in zip(plotted, lines):
        sw = getattr(s, "switch_interp", None)
        if sw is None or len(sw) != len(s.x) or not any(sw):
            continue
        m = np.asarray(sw, bool)
        mk, = ax.plot(np.asarray(s.x, float)[m], np.asarray(s.y, float)[m], linestyle="none",
                      marker="x", color="0.2", markeredgewidth=1.0, zorder=3.5,
                      gid="mr_switch_flag", label="_nolegend_")
        mk._cryosweep_raw_x = np.asarray(s.x, float)[m]
        out.append((ln, mk, s.label))
    return out


def _settle_switch_marks(marks):
    """After _finish: size each × to its series' final marker, and with a field grid put it on
    the drawn bin (the bin, same sign, nearest the flagged reading) -- the × always sits on a
    drawn point."""
    for ln, mk, _lab in marks:
        mk.set_markersize(max(1.5 * float(ln.get_markersize() or 4.0), 4.0))
        if not getattr(ln, "_cryosweep_grid_done", False):
            continue
        bx = np.asarray(ln.get_xdata(), float); by = np.asarray(ln.get_ydata(), float)
        ok = np.isfinite(bx) & np.isfinite(by)
        bx, by = bx[ok], by[ok]
        xs, ys = [], []
        for x in mk._cryosweep_raw_x:
            same = np.flatnonzero(np.sign(bx) == np.sign(x))
            if not same.size:
                continue
            j = same[np.argmin(np.abs(bx[same] - x))]
            if not any(np.isclose(bx[j], v) for v in xs):
                xs.append(bx[j]); ys.append(by[j])
        mk.set_data(xs, ys)


def render_resistivity_mr_pct(results, spec=None, style=None, overlay=None):
    from cryosweep_core.plotting.mrmodel import LOOP_KIND, resolved_spec
    spec = resolved_spec(spec, LOOP_KIND, decline=overlay is None)
    if overlay is None:                       # D4: compare mode ignores the display knobs
        _acted.mark("spec.mr_display", "spec.mr_layout")
        if spec is not None and spec.mr_parts == "even+raw":
            _acted.mark("spec.raw_style")
    if overlay is None and _mr_auto_display(results, spec or PlotSpec(),
                                            style or GlobalStyle()) != "measured":
        return _render_mr_display(results, spec, style)
    results, kind, spec, style, fig, ax = _setup(results, "resistivity_mr_pct", spec, style)
    _plot_data(ax, results, kind, spec, _mr_journal_style(style), overlay)
    if overlay is None:                    # curves combine with mr_parts (R9 round 6)
        _mr_parts_note(ax, results, kind, spec, style)
    ylab = "odd part / ρ(0) (%)" if spec.mr_parts == "odd" else "MR (%)"
    _finish(ax, kind, spec, style, _field_axis_label("Field", style), ylab)
    return fig

_KB_MEV_PER_K = 8.617333262e-2   # Boltzmann, meV/K (matches fitting.transport.KB_MEV_PER_K)


def render_resistivity_arrhenius(results, spec=None, style=None, overlay=None):
    """log rho vs 1000/T with the Arrhenius fit line and the E_a annotation. The gap line
    carries its assumption ON the figure ("only if intrinsic" — the factor-of-two trap);
    a declined fit (insufficient_rho_span / ea_unresolved) draws NO fit line and states the
    reason instead, the transport decline discipline."""
    results, kind, spec, style, fig, ax = _setup(results, "resistivity_arrhenius", spec, style)
    _plot_data(ax, results, kind, spec, style, overlay)
    if overlay is None:
        lines = []
        for r in results:
            for b in (r.data or {}).get("bridges", []):
                f = b.get("arrhenius")
                if not f:
                    continue
                flags = set(f.get("quality_flags") or [])
                declined = flags & {"insufficient_rho_span", "ea_unresolved"}
                # T2: annotation False hides the values (and their spread line, T3); a
                # decline stays -- it is not a value
                values = _acted.flag(spec, "annotation")
                if declined:
                    # two lines: the flag names are long and a single line clips at the
                    # right edge of the default 90 mm canvas (seen, not guessed)
                    lines.append("Arrhenius fit declined —")
                    lines.append("  " + "; ".join(sorted(declined)))
                    continue                              # a non-measurement gets no line
                p_ = f["params"]; ea = p_["e_a_mev"]
                if _acted.flag(spec, "fit_line"):
                    lo, hi = f["fit_range"]
                    Tg = np.linspace(lo, hi, 200)
                    rho_fit = np.exp(p_["ln_rho0"] + p_["e_a_mev"] / (_KB_MEV_PER_K * Tg))
                    _fit_plot(ax, 1000.0 / Tg, rho_fit, style, label="Arrhenius fit")
                if not values:
                    continue
                sig = (f.get("sigma") or {}).get("e_a_mev")
                sig_txt = f" ± {sig:.2g}" if sig is not None else ""
                lines.append(f"E$_a$ = {ea:.1f}{sig_txt} meV")
                lines.append(f"E$_g$ = 2·E$_a$ = {2 * ea:.1f} meV (only if intrinsic)")
                if "window_sensitive" in flags:
                    spread = b.get("arrhenius_ea_spread_mev")
                    if spread is not None:
                        # wrapped like the decline note: one line clips at 90 mm (seen)
                        lines.append("WINDOW-SENSITIVE:")
                        lines.append(f"  E$_a$ moves {spread:.1f} meV across windows")
        if lines:
            fam = {"fontfamily": style.font_family} if style.font_family else {}
            _place_annotation(
                ax.text(0.02, 0.98, "\n".join(lines), transform=ax.transAxes, va="top",
                        ha="left", fontsize=style.font_pt - 1, gid=ANNOTATION_GID, **fam), spec, style, kind)
    _finish(ax, kind, spec, style, "1000/T (1/K)", "ρ (Ω·cm)")
    return fig


def _render_mr_at_fields(results, spec, style):
    """R14: PlotSpec.mr_fields_T -- even MR(T) at each fixed field, one series per field."""
    import dataclasses
    _acted.mark("spec.mr_fields_T")
    from cryosweep_core.plotting.catalog import series_mr_at_fields
    results, kind, spec, style, fig, ax = _setup(results, "resistivity_mr_pct_t", spec, style)
    fields = list(spec.mr_fields_T)
    k2 = dataclasses.replace(kind, series=lambda r, field_unit="Oe":
                             series_mr_at_fields(r, fields, field_unit))
    _plot_data(ax, results, k2, spec.model_copy(update={"curves": None}), style)
    ax.axhline(0, color="black", lw=0.8, gid="refline")
    base = _mr_rho0_baseline_label(results)
    if base:                                  # T1: the caption below the figure
        _caption_clauses(fig, [(_CAP_MODE, ["even part"], True),
                               (_CAP_RHO0, _rho0_clause(base), False)])
    _finish(ax, kind, spec, style, "Temperature (K)", "MR even (%)")
    return fig


def render_resistivity_kohler(results, spec=None, style=None, overlay=None):
    """R14 Kohler plot: even MR vs B/rho(0) (docs/physics-reference.md, "Kohler's rule")."""
    from cryosweep_core.plotting.mrmodel import KOHLER_KIND, resolved_spec
    spec = resolved_spec(spec, KOHLER_KIND, decline=overlay is None)
    results, kind, spec, style, fig, ax = _setup(results, "resistivity_kohler", spec, style)
    grid = _eff_field_grid(spec, style)
    if grid and overlay is None:
        # R17: the R11 field grid, on |B| in tesla before the division by rho(0) (the
        # figure-wide pass skips the B/rho(0) axis, which is not a field axis)
        import dataclasses
        from cryosweep_core.plotting.catalog import series_resistivity_kohler
        kind = dataclasses.replace(kind, series=lambda r, field_unit="Oe":
                                   series_resistivity_kohler(r, field_unit, field_grid=grid))
        _acted.mark("spec.field_grid")
        fig._cryosweep_gridded = grid
    _plot_data(ax, results, kind, spec, _mr_journal_style(style), overlay)
    if overlay is None:                       # T1: the caption below the figure
        base = _mr_rho0_baseline_label(results)
        _caption_clauses(fig, [(_CAP_MODE, ["even part"], True)]
                         + ([(_CAP_RHO0, _rho0_clause(base), False)] if base else []))
    _finish(ax, kind, spec, style, "B/ρ(0) (T/(μΩ·cm))", "MR even (%)")
    return fig


def render_resistivity_mr_pct_t(results, spec=None, style=None, overlay=None):
    from cryosweep_core.plotting.mrmodel import MR_T_KIND, resolved_spec
    spec = resolved_spec(spec, MR_T_KIND, decline=overlay is None)
    if spec is not None and spec.mr_fields_T and overlay is None:
        return _render_mr_at_fields(results, spec, style)
    results, kind, spec, style, fig, ax = _setup(results, "resistivity_mr_pct_t", spec, style)
    if spec.mr_parts == "even+raw":
        _acted.mark("spec.raw_style")
    _plot_data(ax, results, kind, spec, style, overlay)
    ax.axhline(0, color="black", lw=0.8, gid="refline")   # MR = 0 reference
    # 0.8.0 (figure request 3b): MR at the common field B_c, named on the axis; a pre-0.8 result keeps
    # MR at each loop's H_max. Several results at different B_c are named as such.
    from cryosweep_core.plotting.catalog import mr_common_field_label
    fields = {mr_common_field_label(r) for r in results}
    if fields == {None}:
        ylab = "MR at H$_{max}$ (%)"
    elif len(fields) == 1:
        ylab = (f"odd part at {fields.pop()} / ρ(0) (%)" if spec.mr_parts == "odd"
                else f"MR at {fields.pop()} (%)")
    else:
        ylab = "MR at each file's common field (%)"
    if overlay is None:                    # curves combine with mr_parts (R9 round 6)
        _mr_parts_note(ax, results, kind, spec, style)
    _finish(ax, kind, spec, style, "Temperature (K)", ylab)
    return fig

def render_resistivity_rho_t2(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "resistivity_rho_t2", spec, style)
    _plot_data(ax, results, kind, spec, style, overlay)
    if overlay is None:
        want = _fit_lines_wanted(spec, _RHO_T2_FITS)
        # F5: several channels each with a fit used to give identical legend entries
        # ('rho=rho0+betaT^2 fit' twice); name the channel, as the data entries do ('Ch1 ...'),
        # whenever more than one bridge is on the figure. One bridge: label unchanged.
        nbr = sum(len((r.data or {}).get("bridges", [])) for r in results)
        t2_fits = []          # P4: (bridge, accepted rho0 + beta T^2 fit, its line colour)
        for r in results:
            for b in (r.data or {}).get("bridges", []):
                cid = b.get("channel")
                named = cid in (style.channel_labels or {})
                ch = (f"{channel_name(cid, style)} "
                      if cid is not None and (nbr > 1 or named) else "")
                if "linear" in want:
                    f = b.get("rho_t2_linear")
                    if f and "rho0_unresolved" not in (f.get("quality_flags") or []):
                        lo, hi = f["fit_range"]; p = f["params"]
                        T = np.linspace(lo, hi, 50)
                        yfit = p["rho0"] + p["beta"] * T * T
                        ln = _fit_plot(ax, T * T, yfit, style, label=f"{ch}ρ=ρ₀+βT² fit")
                        ln.set_zorder(_FIT_ABOVE_DATA_Z)     # F5: never hidden under markers
                        t2_fits.append((b, f, ln.get_color()))
                        _fit_window_bracket(ax, lo * lo, hi * hi, ln.get_color())
                        if lo > 0.0:      # continue to T² = 0: intercept = rho0
                            Te = np.linspace(0.0, lo, 40)
                            _extrap_plot(ax, Te * Te, p["rho0"] + p["beta"] * Te * Te,
                                         style, ln.get_color(), yfit)
                if "power_law" in want:
                    f = b.get("power_law")
                    if f and not (set(f.get("quality_flags") or [])
                                  & NO_FIT_LINE_FLAGS):
                        lo, hi = f["fit_range"]; p = f["params"]
                        T = np.linspace(lo, hi, 50)
                        yfit = p["rho0"] + p["A"] * np.power(T, p["n"])
                        ln = _fit_plot(ax, T * T, yfit, style,
                                       label=f"{ch}power-law fit", linestyle="--")
                        ln.set_zorder(_FIT_ABOVE_DATA_Z)
                        _fit_window_bracket(ax, lo * lo, hi * hi, ln.get_color())
                        if lo > 0.0:
                            Te = np.linspace(0.0, lo, 40)
                            _extrap_plot(ax, Te * Te, p["rho0"] + p["A"] * np.power(Te, p["n"]),
                                         style, ln.get_color(), yfit)
        if spec.fit_inset:            # P4, opt-in (default OFF: nothing below runs)
            _rho_t2_fit_inset(ax, t2_fits, spec, style, "linear" in want)
    _finish(ax, kind, spec, style, "T² (K²)", "ρ (Ohm·cm)")
    return fig


FIT_INSET_NO_FIT = "fit_inset: no ρ = ρ₀ + βT² fit on this file; inset not drawn"
FIT_INSET_LINE_OFF = ("fit_inset: the ρ = ρ₀ + βT² fit line is switched off (fit_lines); "
                      "inset not drawn")
_FIT_INSET_SPAN = 1.3          # the inset x range: [0, (1.3 T_fit,max)^2]
_FIT_INSET_HEADROOM = 0.25     # extra top margin (share of the y span) for the label row
_FIT_INSET_FOOTROOM = 0.15     # r2: extra bottom margin for the inside x tick labels
_FIT_INSET_X_NBINS = 3         # at most ~3 labelled T^2 ticks (they are 3-4 digits wide)


def _rho_t2_fit_inset(ax, fits, spec, style, line_on=True):
    """P4: opt-in inset on resistivity_rho_t2 -- rho vs T^2 over [0, (1.3 T_fit,max)^2]: the
    measured points in that range (each bridge's widest rho(T) ramp, as the low-T inset), the
    accepted rho = rho0 + beta T^2 fit over its window and its extrapolation to T^2 = 0, whose
    intercept is rho0. On the main T^2 axis the fit window is ~1 % of the axis; here the
    linearity and the intercept can be read.

    `fits` holds only the fits the main figure drew (accepted: rho0_unresolved and absent fits
    never reach it), so a declined fit is never drawn here either; none -> no inset and the
    FIT_INSET_NO_FIT warning. style.insets off -> nothing (no note, no warning). The option
    counts as acted on only once the inset axes exist (placement may still drop it with the
    on-figure note). The y axis takes its own engineering prefix (named beside the channel)."""
    import warnings
    fig = ax.get_figure()
    if not getattr(style, "insets", True):
        return None
    if not line_on:
        fig._cryosweep_fit_inset = "line_off"
        warnings.warn(FIT_INSET_LINE_OFF, stacklevel=3)
        return None
    if not fits:
        fig._cryosweep_fit_inset = "no_fit"
        warnings.warn(FIT_INSET_NO_FIT, stacklevel=3)
        return None
    t_hi = max(float(f["fit_range"][1]) for _, f, _ in fits)
    x_hi = (_FIT_INSET_SPAN * t_hi) ** 2
    rows = []
    for b, f, fcol in fits:
        curves = [c for c in b.get("rho_t_curves") or [] if c.get("temperature")]
        Tw = Rw = np.array([])
        if curves:
            c = max(curves, key=lambda c: len(c.get("temperature") or []))
            T = np.asarray(c.get("temperature") or [], float)
            R = np.asarray(c.get("rho") or [], float)
            if T.size == R.size:
                m = np.isfinite(T) & np.isfinite(R) & (T >= 0) & (T * T <= x_hi)
                Tw, Rw = T[m], R[m]
        rows.append((b, f, fcol, Tw * Tw, Rw))
    ys = np.concatenate([r[4] for r in rows] + [np.array([f["params"]["rho0"]
                                                          for _, f, _ in fits], float)])
    ys = ys[np.isfinite(ys)]
    factor, unit = 1.0, "Ω·cm"
    if ys.size:
        med = float(np.median(np.abs(ys)))
        for cut, fct, u in _RHO_UNIT_LADDER:
            if med < cut:
                factor, unit = fct, u
                break
    iax = _lowt_inset_axes(ax, spec, style, what="fit inset",   # measured corner, or the note
                           role_hint=None, note_lines=2)
    if iax is None:                   # left out with the on-figure note: render_kind decides
        note = [t for t in ax.texts if t.get_gid() == "inset_note"]   # (_fit_inset_or_off)
        fig._cryosweep_fit_inset = "small"
        fig._cryosweep_fit_inset_reason = (note[-1].get_text().split("(", 1)[-1].rstrip(")")
                                           if note else "no room")
        return None
    fig._cryosweep_fit_inset = "drawn"
    _acted.mark("spec.fit_inset")
    iax._cryosweep_rho_factor = factor
    iax._cryosweep_nbins = {"x": _FIT_INSET_X_NBINS}    # r2: x labels never run together
    iax._cryosweep_y_off_x_row = True                     # r2: nor a y label beside them
    single = len(rows) == 1
    edge = style.edge_width if style.edge_width is not None else 0.8
    for b, f, fcol, X, Y in rows:
        col = "0.2" if single else (_rho_bridge_color(ax, b) or "0.2")
        if X.size:
            iax.plot(X, Y * factor, marker="o", markerfacecolor="none", ls="none",
                     ms=max(eff_marker_size(style) - 1.0, 2.0), color=col, markeredgewidth=edge)
        lo, hi = (float(v) for v in f["fit_range"])
        p = f["params"]
        Tg = np.linspace(lo, hi, 50)
        yfit = (p["rho0"] + p["beta"] * Tg * Tg) * factor
        _mark_fit(iax.plot(Tg * Tg, yfit, "-", color=fcol, lw=style.line_width, gid="fit",
                           zorder=_FIT_ABOVE_DATA_Z)[0])
        if lo > 0.0:                      # continue to T^2 = 0: the intercept is rho0
            Te = np.linspace(0.0, lo, 40)
            _extrap_plot(iax, Te * Te, (p["rho0"] + p["beta"] * Te * Te) * factor,
                         style, fcol, yfit)
    iax.set_xlim(0.0, x_hi)
    y0, y1 = iax.get_ylim()           # headroom: the channel/unit label row stays off the data;
    span = y1 - y0                    # r2 footroom: so does the inside x tick-label row
    iax.set_ylim(y0 - _FIT_INSET_FOOTROOM * span, y1 + _FIT_INSET_HEADROOM * span)
    pts = [np.column_stack([X, Y * factor]) for _, _, _, X, Y in rows if X.size]
    pts = np.concatenate(pts) if pts else np.empty((0, 2))
    names = ", ".join(channel_name(b.get("channel"), style) for b, _, _, _, _ in rows)
    _style_rho_inset(iax, style, pts, f"{names} ({unit})", xunit="K²")
    return iax

SIGMA_BAR_GID = "sigma-bar"
SIGMA_BAR_LABEL = "±1σ"
SIGMA_BAR_HIDDEN_LABEL = "±1σ (smaller than markers)"   # P3
#: P3: the hidden-bar wording, longest first; an outside key that fits nowhere steps down
#: (the last rung is the plain entry, which every key fitted with before P3)
SIGMA_BAR_LADDER = (SIGMA_BAR_HIDDEN_LABEL, "±1σ (< markers)", SIGMA_BAR_LABEL)


def _hall_point_interval(p, quantity):
    """The +-1 sigma interval the result itself publishes for one Hall point, or None.

    R_H: +- resolved_sigma (instrument sigma where the file has it, else the fit residual
    sigma -- the same sigma the decline rule judges by). n: the EXACT transform
    [carrier_n_ci_low, carrier_n_ci_high] (n is a reciprocal: asymmetric), never the
    linearized carrier_n_sigma. mobility: +- the mobility sigma of the SAME family as R_H's
    (rho_xx sigma is not folded in -- the analyzer documents that). No sigma -> None: an
    unquantified uncertainty is not drawn as a small one."""
    from types import SimpleNamespace
    from cryosweep_core.analyzers.hall import resolved_sigma
    v = p.get(quantity)
    if v is None or not np.isfinite(v):
        return None
    if quantity == "R_H":
        sg = resolved_sigma(SimpleNamespace(**{k: p.get(k) for k in
                                               ("R_H", "r_h_sigma", "r_h_sigma_instrument")}))
        return None if sg is None or not np.isfinite(sg) else (v - abs(sg), v + abs(sg))
    if quantity == "carrier_n":
        lo, hi = p.get("carrier_n_ci_low"), p.get("carrier_n_ci_high")
        if lo is None or hi is None or not (np.isfinite(lo) and np.isfinite(hi)):
            return None
        return (min(lo, hi), max(lo, hi))
    if quantity == "mobility":
        sg = (p.get("mobility_sigma_instrument") if p.get("r_h_sigma_instrument") is not None
              else p.get("mobility_sigma"))
        return None if sg is None or not np.isfinite(sg) else (v - abs(sg), v + abs(sg))
    return None


def _hall_sigma_bars(ax, results, quantity):
    """F5: +-1 sigma bars on the published Hall points (R_H, n, mobility vs T), from the
    sigma each point carries -- only where the core gives one. Vertical bars, no caps, in the
    data colour and under the markers; one legend entry '+-1 sigma'. Declined points (their
    value withheld) have no published value and get no bar."""
    T, LO, HI, V = [], [], [], []
    real = True         # P3: every published point carries a measured sigma (see below)
    for r in results:
        for p in (r.data or {}).get("points") or []:
            iv = _hall_point_interval(p, quantity)
            t = p.get("temperature")
            v = p.get(quantity)
            if v is not None and np.isfinite(v) and not _hall_sigma_measured(p, iv):
                real = False
            if iv is None or t is None or not np.isfinite(t):
                continue
            T.append(float(t)); LO.append(iv[0]); HI.append(iv[1]); V.append(float(p[quantity]))
    if not T:
        return None
    data = [ln for ln in ax.lines if ln.get_gid() is None]
    color = data[0].get_color() if data else "0.3"
    lc = ax.vlines(T, LO, HI, colors=color, linewidths=0.8, zorder=1.9,
                   gid=SIGMA_BAR_GID, label=SIGMA_BAR_LABEL)
    lc._cryosweep_sigma_centres = list(zip(T, V))     # P3: the published point of each bar
    lc._cryosweep_sigma_real = real
    return lc


def _hall_sigma_measured(p, iv):
    """P3, say what was measured (orchestrator 2026-12-03): True when the published point's
    interval is a finite, non-zero sigma that no degenerate flag (sigma_degenerate,
    sigma_zero_dof, *_sigma_degenerate) marks. A zero / missing / degenerate sigma is not a
    small measured uncertainty, so '±1σ (smaller than markers)' must not cover it."""
    if iv is None or not (np.isfinite(iv[0]) and np.isfinite(iv[1])) or not iv[1] > iv[0]:
        return False
    if p.get("sigma_degenerate") or p.get("sigma_zero_dof"):
        return False
    flags = list(p.get("derived_flags") or []) + list(p.get("flags") or [])
    return not any(str(f) == "sigma_zero_dof" or str(f).endswith("sigma_degenerate")
                   for f in flags)


def _sigma_bar_hidden(ax, lc):
    """P3: True when every bar of `lc` is hidden by the marker drawn at its point, on the
    axes' current geometry: the bar's longer arm (published value to bar end, display points)
    is shorter than that marker's radius (markersize / 2, the size the renderer drew). A bar
    with no marker at its point (binned, thinned away, line-only) shows, so it is not hidden."""
    centres = getattr(lc, "_cryosweep_sigma_centres", None)
    segs = lc.get_segments()
    if not centres or len(centres) != len(segs):
        return False
    k = 72.0 / ax.get_figure(root=True).dpi
    marks = []
    for ln in _plotted_data_lines(ax):
        if ln.get_marker() in (None, "None", "none", "", " ") or not ln.get_markersize():
            continue
        xy = np.asarray(ln.get_xydata(), float)
        me = ln.get_markevery()
        if isinstance(me, (int, np.integer)) and not isinstance(me, bool) and me > 1:
            xy = xy[::int(me)]
        xy = xy[np.isfinite(xy).all(axis=1)] if xy.size else xy
        if len(xy):
            marks.append((ax.transData.transform(xy), 0.5 * float(ln.get_markersize())))
    if not marks:
        return False
    for seg, (t, v) in zip(segs, centres):
        pc = ax.transData.transform((t, v))
        ends = ax.transData.transform(np.asarray(seg, float))
        if not (np.isfinite(pc).all() and np.isfinite(ends).all()):
            return False
        arm = float(np.max(np.abs(ends[:, 1] - pc[1]))) * k
        r = max((rad for xy, rad in marks if np.any(np.hypot(*(xy - pc).T) < 0.5)),
                default=0.0)
        if not arm < r:
            return False
    return True


def _sigma_bar_label(fig, realize=True):
    """P3 (owner 2026-12-03, option a): the '±1σ' entry reads '±1σ (smaller than markers)'
    when EVERY bar on the figure is hidden by its marker AND every plotted point carries a
    measured sigma (finite, > 0, not flagged degenerate: `_hall_sigma_measured`), else
    plain '±1σ'. Sets the bars'
    label (the legend is built from it) and renames an entry already drawn (and the source
    labels an outside legend is refitted from). Returns True when a label changed."""
    bars = [(ax, c) for ax in fig.axes for c in ax.collections if c.get_gid() == SIGMA_BAR_GID]
    if not bars:
        return False
    if realize:
        _realize_layout(fig)
    hidden = all(getattr(c, "_cryosweep_sigma_real", False) and _sigma_bar_hidden(ax, c)
                 for ax, c in bars)
    changed = False
    for ax, c in bars:
        want = (SIGMA_BAR_LADDER[getattr(c, "_cryosweep_sigma_rung", 0)] if hidden
                else SIGMA_BAR_LABEL)
        old = c.get_label()
        if old == want:
            continue
        c.set_label(want)
        changed = True
        legs = [ax.get_legend()] + list(fig.legends)
        for leg in legs:
            if leg is None:
                continue
            for t in leg.get_texts():
                if t.get_text() == old:
                    t.set_text(want)
            for attr in ("_cryosweep_src", "_cryosweep_src0"):
                src = getattr(leg, attr, None)
                if src is not None and c in src[0]:
                    labels = [want if h is c else lab for h, lab in zip(src[0], src[1])]
                    setattr(leg, attr, (src[0], labels) + tuple(src[2:]))
    return changed


def _sigma_label_step_down(handles, labels):
    """P3: the hidden-bar entry one rung shorter (SIGMA_BAR_LADDER), as (labels, True), when
    the key holds one above the plain rung; else (labels, False). The rung stays on the bars,
    so the final re-judgement keeps the shorter wording."""
    for i, h in enumerate(handles):
        if getattr(h, "get_gid", lambda: None)() != SIGMA_BAR_GID:
            continue
        rung = getattr(h, "_cryosweep_sigma_rung", 0)
        if labels[i] in SIGMA_BAR_LADDER[:-1] and rung + 1 < len(SIGMA_BAR_LADDER):
            h._cryosweep_sigma_rung = rung + 1
            h.set_label(SIGMA_BAR_LADDER[rung + 1])
            return list(labels[:i]) + [SIGMA_BAR_LADDER[rung + 1]] + list(labels[i + 1:]), True
    return labels, False


# ---- Hall renderers ----
def render_hall(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "hall_rh_t", spec, style)
    _plot_data(ax, results, kind, spec, style, overlay)
    if overlay is None:
        _hall_sigma_bars(ax, results, "R_H")
    _finish(ax, kind, spec, style, "Temperature (K)", "R_H (m³/C)")
    _plain_offsetless_yaxis(ax)         # KNOWN-ISSUES #3: no scale+offset concatenation
    return fig

def render_hall_mobility_t(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "hall_mobility_t", spec, style)
    _plot_data(ax, results, kind, spec, style, overlay)
    if overlay is None:
        _hall_sigma_bars(ax, results, "mobility")
    _finish(ax, kind, spec, style, "Temperature (K)", "μ (m²/V·s)")
    _plain_offsetless_yaxis(ax)         # U2c: no scale+offset header
    return fig

def render_hall_n_t(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "hall_n_t", spec, style)
    _plot_data(ax, results, kind, spec, style, overlay)
    if overlay is None:
        _hall_sigma_bars(ax, results, "carrier_n")
    _finish(ax, kind, spec, style, "Temperature (K)", "n (1/m³)")
    _plain_offsetless_yaxis(ax)         # U2c: no scale+offset header
    return fig

def _drop_lone_legend(ax, spec):
    """A single-series panel whose y label already names the series: a one-entry frameless
    legend adds nothing, and its lone open-circle handle reads as one more data point
    (looked at: hall_r2_t, hall_ahe_hc_t). Dropped unless the user switched the legend on
    explicitly -- then it gets a frame, so the handle reads as a key, not as data."""
    leg = ax.get_legend()
    if leg is None or len(leg.get_texts()) != 1:
        return
    if spec.legend_on:
        leg.set_frame_on(True)
        return
    leg.remove()


def render_hall_r2_t(results, spec=None, style=None, overlay=None):
    """Plots the misfit 1 - R² rather than R² itself. Stage-B fits sit at R² ~ 1 - 1e-8, which
    as R² needs nine-digit tick labels (0.999999955) or a scale+offset header; 1 - R² reads
    as a short mantissa under one scale, and a log axis when it spans a decade or more. The
    series (CSV, GUI table, presets) stays R² -- only this panel shows the complement."""
    results, kind, spec, style, fig, ax = _setup(results, "hall_r2_t", spec, style)
    _plot_data(ax, results, kind, spec, style, overlay)
    ys = []
    for ln in ax.lines:
        if ln.get_gid() in NON_DATA_GIDS:
            continue
        y = 1.0 - np.asarray(ln.get_ydata(), float)
        ln.set_ydata(y)
        ys.append(y[np.isfinite(y)])
        if str(ln.get_label()).endswith("R²"):         # "R²", or "<channel label> R²"
            ln.set_label(str(ln.get_label())[:-2] + "1 − R²")
    ax.relim(); ax.autoscale_view()
    ys = np.concatenate(ys) if ys else np.array([])
    if spec.yscale is None and ys.size and (ys > 0).all() and ys.max() >= 10.0 * ys.min():
        spec = spec.model_copy(update={"yscale": "log"})  # a zero misfit stays visible: linear
    _finish(ax, kind, spec, style, "Temperature (K)", "1 − R² (Stage-B fit)")
    _plain_offsetless_yaxis(ax)         # U2c: no scale+offset header (no-op on log)
    if overlay is None:
        _drop_lone_legend(ax, spec)
    return fig

def render_hall_rxy_vs_b(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "hall_rxy_vs_B", spec, style)
    plotted = _plot_data(ax, results, kind, spec, style, overlay)
    if overlay is None:
        _draw_rxy_mirror_fit_lines(ax, results, spec, style, plotted)
    _finish(ax, kind, spec, style, "Field B (T)", "R_xy (Ω)")
    return fig

def render_hall_asym_vs_b(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "hall_asym_vs_B", spec, style)
    plotted = _plot_data(ax, results, kind, spec, style, overlay)
    if overlay is None:
        _draw_asym_fit_lines(ax, results, spec, style, plotted)
    _finish(ax, kind, spec, style, "|B| (T)", "R_asym (Ω)")
    return fig

_HALL_BRANCH_ROLE_COLORS = {"R_xy(+B)": "C0", "R_xy(−B)": "C3", "R_asym": "0.2"}

def render_hall_raw_vs_asym(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "hall_raw_vs_asym", spec, style)
    ax.axhline(0, color="black", lw=0.8, gid="refline")   # H=0 reference, under the markers
    if overlay is None and kind.group_colored:
        plotted, handles = _plot_data_grouped(ax, results, kind, spec, style,
                                               role_colors=_HALL_BRANCH_ROLE_COLORS)
    else:
        plotted = _plot_data(ax, results, kind, spec, style, overlay); handles = None
    if overlay is None:
        _draw_branch_fit_lines(ax, results, spec, style, plotted)
        _draw_asym_fit_lines(ax, results, spec, style, plotted)
    _finish(ax, kind, spec, style, "|B| (T)", "R_xy / R_asym (Ω)", legend_handles=handles)
    return fig

# ---- branch-resolved anomalous Hall (HallCfg.ahe_branch) ----

def _draw_ahe_fit_lines(ax, results, spec, style, plotted):
    """On each down curve: the published high-field fit R0*B + R_AHE*sign(B), drawn only
    over the window it was fitted on (|B| >= fit_window_min_T, each sign), and the zero
    crossing (coercive field) as a dotted vertical line. Both colour-matched to that T's
    markers. A declined R0 or R_AHE draws no line."""
    markers = [ln for ln in ax.lines if ln.get_gid() not in NON_DATA_GIDS]
    for i, (r, s) in enumerate(plotted):
        if not s.key.startswith("down:"):
            continue
        p = {f"{q['temperature']}K": q for q in (r.data or {}).get("points", [])}.get(s.group)
        a = (p or {}).get("ahe") or {}
        color = markers[i].get_color()
        bc = (a.get("down") or {}).get("coercive_field_T")
        if bc is not None:
            ax.axvline(bc, color=color, lw=0.8, ls=":", gid="refline")
        r0, ra, w = a.get("R0_slope_ohm_per_T"), a.get("R_ahe_ohm"), a.get("fit_window_min_T")
        if None in (r0, ra, w) or len(s.x) < 2 or not _acted.flag(spec, "fit_line"):
            continue
        for lo, hi, sgn in ((w, max(s.x), 1.0), (min(s.x), -w, -1.0)):
            if hi > lo:
                xs = np.linspace(lo, hi, 20)
                _fit_plot(ax, xs, r0 * xs + sgn * ra, style, series_color=color)

def render_hall_ahe_loop(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "hall_ahe_loop", spec, style)
    ax.axhline(0, color="black", lw=0.8, gid="refline")
    plotted = _plot_data(ax, results, kind, spec, style, overlay)
    if overlay is None:
        _draw_ahe_fit_lines(ax, results, spec, style, plotted)
    _finish(ax, kind, spec, style, "Field B (T)", "ρ_down (Ω)")
    return fig

def render_hall_ahe_t(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "hall_ahe_t", spec, style)
    _plot_data(ax, results, kind, spec, style, overlay)
    name, _b, _f, unit = ahe_scale(results[0])
    _finish(ax, kind, spec, style, "Temperature (K)", f"{name} ({unit})")
    _plain_offsetless_yaxis(ax)
    _glyph_air_margin(ax, spec)
    return fig


def _glyph_air_margin(ax, spec):
    """A full glyph radius of air between the outermost marker and the frame. The shared
    `_widen_margin_for_glyphs` (run last in `render_kind`) only keeps the glyph inside the
    frame (radius + 1 px); with 2-5 points and near-zero error bars -- the fit estimator on
    hall_ahe_t -- the top row then reads as sitting on the spine. A margin, not a limit:
    the axis stays unlatched, so the shared hook can still widen it further."""
    if spec.ymin is not None or spec.ymax is not None or not ax.get_autoscaley_on():
        return
    if ax.get_yscale() != "linear":
        return
    q = 2.0 * _glyph_headroom_frac(ax)          # radius of glyph + radius of air
    if q <= 0.0:
        return
    need = min(q / (1.0 - 2.0 * q) if q < 0.4 else 0.25, 0.25)
    if need > ax.get_ymargin():
        ax.set_ymargin(need)
        ax.autoscale_view(scalex=False)

def render_hall_ahe_hc_t(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "hall_ahe_hc_t", spec, style)
    _plot_data(ax, results, kind, spec, style, overlay)
    _finish(ax, kind, spec, style, "Temperature (K)", "|H_c| (T)")
    if overlay is None:
        _drop_lone_legend(ax, spec)
    if spec.ymin is None and spec.ymax is None:
        # a magnitude: autoscale zoomed two values 1 mT apart to fill the axis, which read
        # as a strong temperature dependence. Anchor at 0 unless the user set limits.
        ax.set_ylim(bottom=0.0, top=ax.get_ylim()[1] * 1.08)
    _plain_offsetless_yaxis(ax)         # U2c: no scale+offset header
    return fig

# ---- PQ-2 Task 3: composite kinds ----

def render_hall_two_panel(results, spec=None, style=None, overlay=None):
    """Side-by-side R_xy(B) raw sweeps (left, colour-by-T) + longitudinal (right); port of
    Step3_Hall_fit_field_dep_Mobility_sept.py:89-143. When a per-T longitudinal field sweep is
    present (HallTempPoint.R_xx_raw), the right panel plots the literal zero-field-subtracted
    R_xx(B) color-by-T, mirroring the left R_xy(B) panel (matches Step3's adjusted longitudinal
    R vs B). Falls back to the scalar rho_xx(T) plot when no per-T longitudinal sweep exists
    (e.g. a separate longitudinal file supplies only scalar rho_xx(T))."""
    if overlay is not None:
        results, kind, spec, style, fig, ax = _setup(results, "hall_two_panel", spec, style)
        _plot_data(ax, results, kind, spec, style, overlay)
        _finish(ax, kind, spec, style, "Field (T) / Temperature (K)", "R_xy (Ω) / ρ_xx (Ω·m)")
        return fig

    results, kind, spec, style, fig, axes = _setup_panels(results, "hall_two_panel", spec, style, 2)
    ax_left, ax_right = axes
    plotted = [(r, s) for r in results for s in select_series(kind.series(r, field_unit=style.field_unit), spec)]
    if not plotted:
        raise NothingToPlot(f"no series selected for kind {kind.key}")

    left_items = [(r, s) for r, s in plotted if s.key.startswith("rxy:")]

    groups = []
    for _, s in left_items:
        if s.group not in groups:
            groups.append(s.group)
    gcolor = _group_color_map(groups, style)
    for _, s in left_items:
        ax_left.plot(s.x, s.y, marker=style.marker, ls="none", ms=eff_marker_size(style),
                     color=gcolor[s.group], label=s.label)
    ax_left.set_title("Hall")
    _finish(ax_left, kind, spec, style, "Field B (T)", "R_xy (Ω)")

    rxxb_items = [(r, s) for r, s in plotted if s.key.startswith("rxxb:")]
    rho_items = [(r, s) for r, s in plotted if s.key == "rhoxx"]

    if rxxb_items:
        rgroups = []
        for _, s in rxxb_items:
            if s.group not in rgroups:
                rgroups.append(s.group)
        rcolor = _group_color_map(rgroups, style)
        for _, s in rxxb_items:
            x = np.asarray(s.x, float); y = np.asarray(s.y, float)
            order = np.argsort(x)
            y0 = y - float(np.interp(0.0, x[order], y[order]))  # zero-subtract at B=0
            ax_right.plot(x, y0, marker=style.marker, ls="none", ms=eff_marker_size(style),
                          color=rcolor[s.group], label=s.label)
        ax_right.set_title("Longitudinal")
        _finish(ax_right, kind, spec, style, "Field B (T)", "R_xx − R_xx(0) (Ω)")
    else:
        for _, s in rho_items:
            ax_right.plot(s.x, s.y, marker=style.marker, ls="-", lw=style.line_width,
                          ms=eff_marker_size(style), color=style.color or "C0", label=s.label)
        ax_right.set_title("Longitudinal")
        _finish(ax_right, kind, spec, style, "Temperature (K)", "ρ_xx (Ω·m)")
    return fig


def render_hall_tdep_summary(results, spec=None, style=None, overlay=None):
    """R_H (left) / mobility (first twin) / J (offset second twin, when present) vs a shared T
    axis -- port of Step3_Hall_fit_field_dep_Mobility_sept.py:554-614's triple-axis summary
    figure. The J axis appears only when >=1 point carries current_density_J (populated since
    KNOWN-ISSUES 21: J = I/(w*t), gated on width AND thickness both supplied); absent J
    degrades cleanly to a two-axis figure (no dead third spine). Each axis carries exactly one series, so per-axis robust view (`_apply_robust_view`)
    is well-defined and applied to the host + every twin/offset axis (real data: a single
    pathological R_H point at one T can crush the whole left-axis view otherwise)."""
    if overlay is not None:
        results, kind, spec, style, fig, ax = _setup(results, "hall_tdep_summary", spec, style)
        _plot_data(ax, results, kind, spec, style, overlay)
        _finish(ax, kind, spec, style, "Temperature (K)", "R_H / μ / J")
        _plain_offsetless_yaxis(ax)     # KNOWN-ISSUES #3: every R_H axis, not just RH_T
        return fig

    results, kind, spec, style, fig, ax = _setup(results, "hall_tdep_summary", spec, style)
    plotted = {s.key: s for r in results for s in select_series(kind.series(r, field_unit=style.field_unit), spec)}
    if not plotted:
        raise NothingToPlot(f"no series selected for kind {kind.key}")

    fam = {"fontfamily": style.font_family} if style.font_family else {}
    label_sz = style.label_size if style.label_size is not None else style.font_pt
    handles, labels = [], []

    if "rh" in plotted:
        s = plotted["rh"]
        ln, = ax.plot(s.x, s.y, marker="o", ls="none", ms=eff_marker_size(style), color="C0")
        handles.append(ln); labels.append(s.label)
        ax.set_ylabel("R_H (m³/C)", color="C0", fontsize=label_sz, **fam)
        ax.tick_params(axis="y", colors="C0")
        ax.spines["left"].set_color("C0")

    tax = oax = None
    if "mu" in plotted:
        s = plotted["mu"]
        tax = _twin_axis(ax, style, "C3")
        ln, = tax.plot(s.x, s.y, marker="s", ls="none", ms=eff_marker_size(style), color="C3")
        handles.append(ln); labels.append(s.label)
        tax.set_ylabel("μ (m²/V·s)", color="C3", fontsize=label_sz, **fam)

    if "j" in plotted:
        s = plotted["j"]
        oax = _offset_axis(ax, style, "C2")
        ln, = oax.plot(s.x, s.y, marker="^", ls="none", ms=eff_marker_size(style), color="C2")
        handles.append(ln); labels.append(s.label)
        oax.set_ylabel("J (A/m²)", color="C2", fontsize=label_sz, **fam)

    ax.set_xscale(spec.xscale if spec.xscale is not None else kind.default_xscale)
    if spec.xmin is not None or spec.xmax is not None:
        ax.set_xlim(left=spec.xmin, right=spec.xmax)
    ax.set_xlabel("Temperature (K)", fontsize=label_sz, **fam)
    _draw_reference_lines(ax, spec)
    _tick_font(ax, style)
    if spec.title:
        title_sz = style.title_size if style.title_size is not None else style.font_pt
        ax.set_title(spec.title, fontsize=title_sz, **fam)
    _apply_robust_view(ax, spec, style)
    if tax is not None:
        _apply_robust_view(tax, spec, style)
    if oax is not None:
        _apply_robust_view(oax, spec, style)
    _apply_frame(ax, style, spec)
    # First real exercise of the third axis (KNOWN-ISSUES 21) showed _offset_axis's fixed
    # pos=1.18 colliding with the mu axis' realized tick+label extents at >=14 pt: measure
    # the first twin's tight bbox and push the J spine past it — placement by measurement,
    # the same rule as the legend/inset/label choosers. No-op at small fonts (max with the
    # shipped 1.18 keeps those figures byte-identical when the labels already fit).
    if tax is not None and oax is not None:
        # Convergence loop, not a one-shot: constrained_layout re-flows after every spine
        # move, shifting the pixel geometry the measurement was taken in. Three passes
        # settle on every case measured (9/14 pt); the loop exits early once the J spine
        # clears the mu label's realized right edge.
        for _ in range(15):
            fig.canvas.draw()
            rend = fig.canvas.get_renderer()
            mu_x1 = tax.yaxis.label.get_window_extent(rend).x1
            sp_x = oax.spines["right"].get_window_extent(rend).x0
            if sp_x >= mu_x1 + 4:
                break
            axbb = ax.get_window_extent(rend)
            # 2x overshoot on the measured shortfall: every spine move consumes right
            # margin, constrained_layout shrinks the axes and the mu label chases the
            # spine, so a same-geometry step undershoots in the re-flowed one (measured:
            # 3 exact steps left 23 px short; 8 at 1.5x still 4.5 px short at 14 pt).
            cur = float(oax.spines["right"].get_position()[1])
            shortfall_frac = (mu_x1 + 8 - sp_x) / max(axbb.width, 1e-9)
            oax.spines["right"].set_position(("axes", cur + 2.0 * shortfall_frac))
    # KNOWN-ISSUES #24: constrained layout cannot see an offset spine (position > 1.0 in
    # axes fraction), so it reserves no right margin for the J axis' ticks + rotated label
    # and the label runs past the figure edge at the bare GlobalStyle default size. Same
    # remedy class as the spine loop above: MEASURE the J axis' realized right-side extent
    # and reserve exactly that band via the layout rect. Convergent loop, because shrinking
    # the rect re-flows the axes and moves the spine (axes-fraction position) with them.
    if oax is not None:
        eng = fig.get_layout_engine()
        for _ in range(8):
            fig.canvas.draw()
            rend = fig.canvas.get_renderer()
            bb = oax.yaxis.get_tightbbox(rend)
            fig_w = fig.get_window_extent(rend).x1
            if bb is None or bb.x1 <= fig_w - 2:
                break
            rect = getattr(eng, "get", lambda: {})().get("rect", (0, 0, 1, 1))
            shrink = (bb.x1 - (fig_w - 4)) / max(fig_w, 1e-9)
            eng.set(rect=(rect[0], rect[1], max(0.3, rect[2] - shrink), rect[3]))
    _plain_offsetless_yaxis(ax)         # KNOWN-ISSUES #3: every R_H axis, not just RH_T
    _merged_legend(ax, handles, labels, style, spec)
    return fig


def _render_hall_rh_n_twin(results, kind_key, marker, spec=None, style=None, overlay=None):
    """R_H (left) + carrier n (twinx, log-y) vs T; port of 37_Hall.py:101-130. Shared by both
    the field-dep `hall_rh_n_twin` (marker 's') and temp-dep `hall_tdep_rh_n_twin` (marker 'o')
    kinds -- same series structure, different point provenance. Each axis carries exactly one
    series, so per-axis robust view is applied to both the R_H host axis and the carrier-n
    twin axis (the latter is log-scale, where `_apply_robust_view` is already a no-op) --
    real data showed a single pathological R_H point (e.g. -2.9e-4 against a ~1e-9 envelope)
    otherwise crushes the whole left-axis view."""
    if overlay is not None:
        results, kind, spec, style, fig, ax = _setup(results, kind_key, spec, style)
        _plot_data(ax, results, kind, spec, style, overlay)
        _finish(ax, kind, spec, style, "Temperature (K)", "R_H (m³/C)")
        _plain_offsetless_yaxis(ax)     # KNOWN-ISSUES #3: every R_H axis, not just RH_T
        return fig

    results, kind, spec, style, fig, ax = _setup(results, kind_key, spec, style)
    plotted = {s.key: s for r in results for s in select_series(kind.series(r, field_unit=style.field_unit), spec)}
    if not plotted:
        raise NothingToPlot(f"no series selected for kind {kind.key}")

    fam = {"fontfamily": style.font_family} if style.font_family else {}
    label_sz = style.label_size if style.label_size is not None else style.font_pt
    handles, labels = [], []

    if "rh" in plotted:
        s = plotted["rh"]
        ln, = ax.plot(s.x, s.y, marker=marker, ls="none", ms=eff_marker_size(style), color="C0")
        handles.append(ln); labels.append(s.label)
        ax.set_ylabel("R_H (m³/C)", color="C0", fontsize=label_sz, **fam)
        ax.tick_params(axis="y", colors="C0")
        ax.spines["left"].set_color("C0")

    tax = None
    if "n" in plotted:
        s = plotted["n"]
        tax = _twin_axis(ax, style, "C3")
        tax.set_yscale("log")
        ln, = tax.plot(s.x, s.y, marker=marker, ls="--", lw=style.line_width,
                       ms=eff_marker_size(style), color="C3")
        handles.append(ln); labels.append(s.label)
        tax.set_ylabel("n (1/m³)", color="C3", fontsize=label_sz, **fam)

    ax.set_xscale(spec.xscale if spec.xscale is not None else kind.default_xscale)
    if spec.xmin is not None or spec.xmax is not None:
        ax.set_xlim(left=spec.xmin, right=spec.xmax)
    ax.set_xlabel("Temperature (K)", fontsize=label_sz, **fam)
    _draw_reference_lines(ax, spec)
    _tick_font(ax, style)
    if spec.title:
        title_sz = style.title_size if style.title_size is not None else style.font_pt
        ax.set_title(spec.title, fontsize=title_sz, **fam)
    _apply_robust_view(ax, spec, style)
    if tax is not None:
        _apply_robust_view(tax, spec, style)     # log-scale -> no-op via _apply_robust_view's scale guard
    _apply_frame(ax, style, spec)
    _plain_offsetless_yaxis(ax)         # KNOWN-ISSUES #3: every R_H axis, not just RH_T
    _merged_legend(ax, handles, labels, style, spec)
    return fig

def render_hall_rh_n_twin(results, spec=None, style=None, overlay=None):
    return _render_hall_rh_n_twin(results, "hall_rh_n_twin", "s", spec, style, overlay)

def render_hall_tdep_rh_n_twin(results, spec=None, style=None, overlay=None):
    return _render_hall_rh_n_twin(results, "hall_tdep_rh_n_twin", "o", spec, style, overlay)

# ---- Hall TempDep renderers ----
def _estimator_method_note(ax, plotted, spec, style):
    """KNOWN-ISSUES #2: when BOTH estimator families share one panel (antisym + the
    role="two_point" 0-field+1 fallback), say so ON the figure — the legend names them,
    but nothing warned the reader that the offset where one family hands over to the other
    is a change of method, not physics. The title slot is used because constrained layout
    reserves it: unlike an in-axes annotation it can never land on data. Skipped when the
    user set an explicit title (their deliberate choice wins) and when only one family is
    plotted (nothing to warn about)."""
    if spec.title:
        return
    # Gate on a FALLBACK series, not merely on the hollow role. A declined-points series
    # (`*_withheld`) borrows role="two_point" because that is the only hollow-marker
    # convention a catalog series can reach -- but it is not an estimator family, it is
    # points with no published value. Measured on the real Hall file: 71 of the 72 open
    # markers this note would have described were fitted by `antisym`, so the sentence was
    # false for them and its second clause re-published them as measurements by another
    # method. Only the trusted-vs-fallback handover is a method boundary.
    fallback = [s for _, s in plotted
                if s.role == "two_point" and not s.key.endswith("_withheld")]
    trusted = [s for _, s in plotted if s.role != "two_point"]
    if not fallback or not trusted:
        return
    fam = {"fontfamily": style.font_family} if style.font_family else {}
    # Two lines, then a measured width-fit (the _fit_tto_notes idiom): one line at font_pt-1
    # is wider than the default 90 mm canvas and clips at BOTH edges — a warning no one can
    # read. Floor at 6 pt with the layout re-measured after every shrink.
    ax.set_title(_METHOD_NOTE_LINES[0], fontsize=style.font_pt - 1, **fam)
    _fit_method_note(ax, style.font_pt - 1, lambda f: f.draw_without_rendering())
    _install_size_refit(ax.get_figure(),
                        lambda relayout: _fit_method_note(ax, style.font_pt - 1, relayout))


#: the method-boundary note, two lines first; three when two cannot fit at the floor size
_METHOD_NOTE_LINES = ("open = 0-field+1 fallback estimator;\n"
                      "steps between estimators are method, not physics",
                      "open = 0-field+1 fallback estimator;\n"
                      "steps between estimators\nare method, not physics")
_METHOD_NOTE_MIN_PT = 6.0


def _fit_method_note(ax, nominal, relayout):
    """Fit the method-boundary title inside the canvas by its EDGES, not raw width: the title
    is centred on the AXES, which wide y tick labels (hall_tdep_n_T's log ticks) push right of
    the figure centre -- a raw-width check passes while the right edge still clips. Starts
    from `nominal` every time (a card refit must be undone at a wider size), shrinks to a
    6 pt floor, then tries the three-line form. `relayout(fig)` re-runs the layout."""
    fig = ax.get_figure()
    for text in _METHOD_NOTE_LINES:
        ax.title.set_text(text)
        ax.title.set_fontsize(nominal)
        for _ in range(7):
            relayout(fig)
            rend = fig.canvas.get_renderer()
            bb = ax.title.get_window_extent(rend)
            fig_w = fig.get_window_extent(rend).width
            pad = 0.02 * fig_w
            size = ax.title.get_fontsize()
            if bb.x0 >= pad * 0.25 and bb.x1 <= fig_w - pad * 0.25:
                return
            if size <= _METHOD_NOTE_MIN_PT:
                break
            centre = 0.5 * (bb.x0 + bb.x1)
            half = max(0.5 * bb.width, 1e-9)
            allowed = min(fig_w - pad - centre, centre - pad)   # tightest half-width that fits
            ax.title.set_fontsize(max(_METHOD_NOTE_MIN_PT, size * max(allowed, 1e-9) / half))


def _install_size_refit(fig, refit):
    """Final polish D7/D10: the GUI's Qt canvas RESIZES the figure into its card after
    render, so anything placed by measuring at the render size (the Hall method note, a
    legend kept off an inset) can be wrong in the card. `refit(relayout)` runs again inside
    the layout engine's `execute` whenever the figure is drawn at a new size (the
    `_install_resize_fit` idiom: the first paint at a new size is already fitted); a draw at
    the fitted size does nothing, so an unresized export is untouched."""
    eng = fig.get_layout_engine()
    if eng is None:
        return
    orig = eng.execute
    state = {"key": _size_key(fig), "busy": False}

    def execute(f):
        orig(f)
        if state["busy"] or _size_key(f) == state["key"]:
            return
        state["busy"] = True
        try:
            state["key"] = _size_key(f)
            refit(orig)
            orig(f)
        except Exception:
            pass                            # a canvas that cannot measure: leave it as drawn
        finally:
            state["busy"] = False

    eng.execute = execute


def _plain_offsetless_yaxis(ax):
    """KNOWN-ISSUES #3: at Hall magnitudes (span ~1e-11 around ~-2.5e-7) matplotlib's
    default ScalarFormatter engages BOTH a scale and an offset and concatenates them into
    an unreadable header ('1e-11-2.5e-7'). With the offset off, the ticks carry absolute
    values under a single mathtext scale ('x10^-7', ticks -2.50001 ...), so the headline
    R_H can be read straight off the axis. MUST run after `_finish` — its set_yscale
    reinstalls the scale's default formatter (the _tto_single trap). A log axis (n(T)) keeps
    its log formatter: a ScalarFormatter there would print 1e26..1e27 decades as raw floats."""
    if ax.get_yscale() != "linear":
        return
    yfmt = ScalarFormatter(useMathText=True)
    yfmt.set_useOffset(False)
    ax.yaxis.set_major_formatter(yfmt)


def render_hall_tdep_rh_t(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "hall_tdep_RH_T", spec, style)
    # Markers only unless the user chose connect (owner, 2026-11-15, O6i step 6): a line
    # through scattered R_H(T) reads as a trend. The roles leave this axes alone (its
    # hollow fallback markers carry meaning), so the default is set here.
    if connect_is_auto(style, spec):
        spec = spec.model_copy(update={"connect_lines": False})
    plotted = _plot_data(ax, results, kind, spec, style, overlay)
    if overlay is None:
        _hall_sigma_bars(ax, results, "R_H")
    _finish(ax, kind, spec, style, "Temperature (K)", "R_H (m³/C)")
    _plain_offsetless_yaxis(ax)
    if overlay is None:
        _estimator_method_note(ax, plotted, spec, style)
    return fig

def render_hall_tdep_n_t(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "hall_tdep_n_T", spec, style)
    plotted = _plot_data(ax, results, kind, spec, style, overlay)
    if overlay is None:
        _hall_sigma_bars(ax, results, "carrier_n")
    _finish(ax, kind, spec, style, "Temperature (K)", "n (1/m³)")
    _plain_offsetless_yaxis(ax)         # U2c: no scale+offset header
    if overlay is None:
        _estimator_method_note(ax, plotted, spec, style)
    return fig

def render_hall_tdep_mobility_t(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "hall_tdep_mobility_T", spec, style)
    _plot_data(ax, results, kind, spec, style, overlay)
    if overlay is None:
        _hall_sigma_bars(ax, results, "mobility")
    _finish(ax, kind, spec, style, "Temperature (K)", "μ (m²/V·s)")
    _plain_offsetless_yaxis(ax)         # U2c: no scale+offset header
    return fig

def render_hall_tdep_asym_vs_b(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "hall_tdep_asym_vs_B", spec, style)
    _plot_data(ax, results, kind, spec, style, overlay)
    _finish(ax, kind, spec, style, "Magnetic Field (T)", "R_asym (Ω)")
    return fig

def render_hall_tdep_interp_rt(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "hall_tdep_interp_RT", spec, style)
    _plot_data(ax, results, kind, spec, style, overlay)
    _finish(ax, kind, spec, style, "Temperature (K)", "R_xy (Ω)")
    return fig

_STAGE_PANELS = (("raw:", "Raw"), ("zsub:", "Zero-sub"), ("asym:", "Antisym."))

def render_hall_tdep_stages(results, spec=None, style=None, overlay=None):
    """PQ-2 Task 2: staged raw -> zero-subtracted -> antisymmetrized diagnostic panels
    (port of Step_2_Hall_fit_temp_dep.py's per-stage plots), one panel per stage that has
    selected data, side by side, sharing one colour-by-temperature map and one legend.
    Overlay mode (file comparison) keeps the original single-axes rendering -- panels are a
    single-file diagnostic view, not a comparison view."""
    if overlay is not None:
        results, kind, spec, style, fig, ax = _setup(results, "hall_tdep_stages", spec, style)
        _plot_data(ax, results, kind, spec, style, overlay)
        _finish(ax, kind, spec, style, "Magnetic Field (T)", "R (Ω)")
        return fig

    spec = spec or PlotSpec(); style = style or GlobalStyle()
    kind = _KIND["hall_tdep_stages"]
    results = _as_list(results)

    plotted = []
    for r in results:
        for s in select_series(kind.series(r, field_unit=style.field_unit), spec):
            plotted.append((r, s))
    if not plotted:
        raise NothingToPlot(f"no series selected for kind {kind.key}")

    by_prefix = {prefix: [(r, s) for r, s in plotted if s.key.startswith(prefix)]
                 for prefix, _title in _STAGE_PANELS}

    # Zero-subtracted panel is skipped when it would be visually identical to Raw for every
    # plotted temperature (current analyzer output: zero-field subtraction is an identity,
    # R_zero_sub == R_raw) -- avoids two redundant panels. Any T where Raw isn't also plotted
    # (or the values differ) counts as "differs", so the panel is shown.
    raw_by_group = {s.group: s for _, s in by_prefix["raw:"]}
    zsub_differs = any(
        s.group not in raw_by_group or list(raw_by_group[s.group].y) != list(s.y)
        for _, s in by_prefix["zsub:"]
    )

    panels = []
    for prefix, title in _STAGE_PANELS:
        items = by_prefix[prefix]
        if not items:
            continue
        if prefix == "zsub:" and not zsub_differs:
            continue
        panels.append((title, items))
    if not panels:
        raise NothingToPlot(f"no series selected for kind {kind.key}")

    # one colour per temperature, shared across every panel (first-appearance order)
    groups = []
    for _, items in panels:
        for _, s in items:
            if s.group not in groups:
                groups.append(s.group)
    gcolor = _group_color_map(groups, style)

    _, _, spec, style, fig, axes = _setup_panels(results, "hall_tdep_stages", spec, style, len(panels))

    fam = {"fontfamily": style.font_family} if style.font_family else {}
    label_sz = style.label_size if style.label_size is not None else style.font_pt
    title_sz = style.title_size if style.title_size is not None else style.font_pt

    for ax, (title, items) in zip(axes, panels):
        for _, s in items:
            kw = dict(marker=style.marker, ls="none", ms=eff_marker_size(style),
                      color=gcolor[s.group], label="_nolegend_")
            if style.edge_color is not None:
                kw["markeredgecolor"] = style.edge_color
            if style.edge_width is not None:
                kw["markeredgewidth"] = style.edge_width
            ax.plot(s.x, s.y, **kw)
        ax.set_title(title, fontsize=title_sz, **fam)
        ax.set_xscale(spec.xscale if spec.xscale is not None else kind.default_xscale)
        ax.set_yscale(spec.yscale if spec.yscale is not None else kind.default_yscale)
        if spec.xmin is not None or spec.xmax is not None:
            ax.set_xlim(left=spec.xmin, right=spec.xmax)
        if spec.ymin is not None or spec.ymax is not None:
            ax.set_ylim(bottom=spec.ymin, top=spec.ymax)
        ax.set_xlabel("|B| (T)", fontsize=label_sz, **fam)
        _draw_reference_lines(ax, spec)
        _tick_font(ax, style)
        _apply_robust_view(ax, spec, style)
        _apply_frame(ax, style, spec)

    axes[0].set_ylabel("R (Ω)", fontsize=label_sz, **fam)  # leftmost panel only

    handles = [Line2D([], [], ls="none", marker="o", color=gcolor[g], label=g) for g in groups]
    legend_sz = style.legend_size if style.legend_size is not None else style.font_pt - 1
    legend_prop = {"size": legend_sz}
    if style.font_family:
        legend_prop["family"] = style.font_family
    _draw_legend(axes[-1], legend_prop, style, spec, handles)   # one legend for the whole figure

    return fig

def render_hall_tdep_j_t(results, spec=None, style=None, overlay=None):
    results, kind, spec, style, fig, ax = _setup(results, "hall_tdep_J_T", spec, style)
    _plot_data(ax, results, kind, spec, style, overlay)
    _finish(ax, kind, spec, style, "Temperature (K)", "J (A/m²)")
    _plain_offsetless_yaxis(ax)         # U2c: no scale+offset header
    return fig

def _acms_axis_view(ax, spec, style):
    """Bimodal-safe y-view for AC-susceptibility panels, applied AFTER _finish (overrides the
    shared robust view for these axes only). A SC χ′(T) curve is two-level — diamagnetic low-T
    level + normal-state plateau — and `_apply_robust_view`'s per-line median±k·MAD envelope
    treats whichever level holds fewer points as a heavy tail, clipping it off the axis (visual
    gate: SC synth plateau cut at the panel edge). Instead take the union of per-line 1–99%
    quantile envelopes: both physical levels of a bimodal curve sit inside it (each holds ≫1%
    of the points), while a lone measurement glitch (≪1% of points) still cannot blow up the
    view. Same bypass guards as `_apply_robust_view`: explicit spec limits, log-y, or
    robust_view off -> no-op (matplotlib autoscale then shows everything)."""
    use = spec.robust_view if spec.robust_view is not None else style.robust_view
    if not use or ax.get_yscale() != "linear" or spec.ymin is not None or spec.ymax is not None:
        return
    los, his = [], []
    for ln in ax.lines:
        if ln.get_gid() in NON_DATA_GIDS:
            continue
        a = np.asarray(ln.get_ydata(), float)
        a = a[np.isfinite(a)]
        if not a.size:
            continue
        lo_i, hi_i = (np.quantile(a, [0.01, 0.99]) if a.size >= 8
                      else (float(a.min()), float(a.max())))
        los.append(float(lo_i)); his.append(float(hi_i))
    if not los:
        return
    lo, hi = min(los), max(his)
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        return
    pad = _ROBUST_PAD * (hi - lo)
    ax.set_ylim(bottom=lo - pad, top=hi + pad)


def _acms_units(result):
    d = result.data or {}
    molar = any((c.get("chi_prime_molar")) for c in (d.get("curves") or []))
    return ("χ′ (emu·mol⁻¹·Oe⁻¹)", "χ″ (emu·mol⁻¹·Oe⁻¹)") if molar else \
           ("χ′ (emu/Oe)", "χ″ (emu/Oe)")


def render_acms_chi_t(results, spec=None, style=None, overlay=None):
    """Headline: vertically-stacked shared-T panels — χ′(T) top, χ″(T) bottom. Net-new layout
    (fig.subplots(2,1,sharex=True)); existing panelled renderers are side-by-side. Curves of one
    (freq,amp,field) group share a colour; ramp direction encodes the marker (up ○ / down △).
    A Tc/T_f marker (from the aggregated sc_transition) is drawn on the χ′ panel — dotted +
    weaker when low-confidence, per PQ-4."""
    spec = spec or PlotSpec(); style = style or GlobalStyle()
    results = _as_list(results); kind = _KIND["acms_chi_t"]
    fig = _new_fig(style)
    ax_top, ax_bot = fig.subplots(2, 1, sharex=True)
    plotted = [(r, s) for r in results
               for s in select_series(kind.series(r, field_unit=style.field_unit), spec)]
    if not plotted:
        raise NothingToPlot(f"no series selected for kind {kind.key}")
    top = [(r, s) for r, s in plotted if s.key.startswith("chip:")]
    bot = [(r, s) for r, s in plotted if s.key.startswith("chipp:")]
    groups = []
    for _, s in plotted:
        if s.group not in groups:
            groups.append(s.group)
    gcolor = _group_color_map(groups, style)

    def _draw(ax, items):
        for _, s in items:
            kw = dict(marker=s.marker or style.marker, ls="none", ms=eff_marker_size(style),
                      color=gcolor[s.group], label="_nolegend_")
            if style.edge_color is not None:
                kw["markeredgecolor"] = style.edge_color
            if style.edge_width is not None:
                kw["markeredgewidth"] = style.edge_width
            ax.plot(s.x, s.y, **kw)

    _draw(ax_top, top); _draw(ax_bot, bot)
    # Folded legend: one proxy per (freq,amp,field) group (colour), so up/down ramps of one
    # group never mint two identical entries; a direction key (○ up / △ down) is appended only
    # when both directions are actually present, since marker encodes ramp direction.
    handles = [Line2D([], [], ls="none", marker="o", color=gcolor[g], label=g) for g in groups]
    markers_seen = {s.marker for _, s in plotted if s.marker}
    dir_names = {"o": "↑ warming", "^": "↓ cooling", "s": "mixed"}
    if len(markers_seen) > 1:
        handles += [Line2D([], [], ls="none", marker=m, color="0.35", label=dir_names.get(m, m))
                    for m in ("o", "^", "s") if m in markers_seen]
    yl_top, yl_bot = _acms_units(results[0])
    # scientific offset (chi ~1e-12) must coexist with any thousands-sep (PQ-1 build note).
    for ax in (ax_top, ax_bot):
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useOffset=True,
                            useMathText=True)
    # Final polish D3: each full label ("chi' (emu*mol^-1*Oe^-1)") is taller than its half-
    # height panel, so the two ran side by side as one crowded column. Both panels carry the
    # SAME unit: name the quantity per panel and state the unit once, on a shared label.
    unit_top, unit_bot = (yl.partition(" ")[2] for yl in (yl_top, yl_bot))
    shared = unit_top and unit_top == unit_bot
    _finish(ax_top, kind, spec, style, "", yl_top.split(" ")[0] if shared else yl_top,
            draw_legend=False)
    _finish(ax_bot, kind, spec, style, "Temperature (K)",
            yl_bot.split(" ")[0] if shared else yl_bot, draw_legend=False)
    if shared:
        lab_sz = style.label_size if style.label_size is not None else style.font_pt
        fam = {"fontfamily": style.font_family} if style.font_family else {}
        fig.supylabel(f"χ′, χ″ {unit_top}", fontsize=lab_sz, **fam)
    # the lower panel's x10^n offset sits above it: room so it does not touch the upper frame
    eng = fig.get_layout_engine()
    if eng is not None and hasattr(eng, "set"):
        eng.set(h_pad=4 / 72)
    # Bimodal-safe y-view (overrides the shared robust view _finish applied): a SC χ′ curve's
    # two levels must BOTH stay inside the panel — see _acms_axis_view.
    _acms_axis_view(ax_top, spec, style)
    _acms_axis_view(ax_bot, spec, style)
    # #6: the χ′ high-T plateau touched the top frame and the χ″ peak tip was clipped.
    if spec.ymax is None:
        for ax in (ax_top, ax_bot):
            if ax.get_yscale() == "linear":
                _ensure_top_headroom(ax)
    # Tc / T_f marker from the aggregated result (dotted + weaker when low-confidence, per PQ-4).
    sc = (results[0].data or {}).get("sc_transition")
    # gap fix (stage C): spec.tc_marker switches this marker off too, as on chi''(T) and rho(T)
    if sc and sc.get("tc_mid_k") is not None and _acted.flag(spec, "tc_marker"):
        low = sc.get("low_confidence")
        ls = ":" if low else "--"
        ax_top.axvline(sc["tc_mid_k"], color="0.35", linestyle=ls, lw=style.line_width,
                       gid="refline")
        if low:                                      # doubt visible on the figure, not only in
            ax_top.text(sc["tc_mid_k"], 0.02, " (low confidence)",   # the data/CSV (PQ-4 conv.)
                        transform=ax_top.get_xaxis_transform(), rotation=90, va="bottom",
                        ha="left", fontsize=style.font_pt - 2, color="0.35")
    # Legend: an AC file's data fan often fills the χ′ panel edge-to-edge, in which case the
    # occupancy chooser relocates outside-right exactly as the old unconditional rule did —
    # but it now MEASURES that (KNOWN-ISSUES 5) instead of assuming it, so a file with a clear
    # inside spot keeps its canvas width. Explicit legend_loc wins as before.
    legend_sz = style.legend_size if style.legend_size is not None else style.font_pt - 1
    legend_prop = {"size": legend_sz}
    if style.font_family:
        legend_prop["family"] = style.font_family
    _draw_legend(ax_top, legend_prop, style, spec, handles)
    return fig


def _acms_single(results, kind_key, ylabel, spec, style, overlay):
    """Single-panel AC-susceptibility renderer (χ′, χ″, or M-DC vs T). Kinds stay
    group_colored=True and route through _plot_data_grouped (precedent: other group_colored
    renderers) so the legend folds to one proxy per (freq,amp,field) group + a per-direction
    marker key — the plain _plot_data path would emit duplicate group labels for up/down ramps.
    Scientific offset (χ ~1e-12) is set before _finish; it coexists with the PQ-1 thousands-sep
    formatter, which only force-sets a comma FuncFormatter when max|value| >= 1000 (never true
    for these small-magnitude axes), so useOffset survives."""
    results, kind, spec, style, fig, ax = _setup(results, kind_key, spec, style)
    if overlay is None and kind.group_colored:
        plotted, handles = _plot_data_grouped(ax, results, kind, spec, style)
        # Lone-direction key suppression (same rule as the acms_chi_t headline): the direction
        # role key only disambiguates when BOTH ramp directions are present; on a single-
        # direction file a lone 'up' legend entry is noise, so drop role proxies then.
        roles = {s.role for _, s in plotted if s.role is not None}
        if len(roles) <= 1:
            handles = [h for h in handles if h.get_label() not in roles]
    else:
        handles = None
        _plot_data(ax, results, kind, spec, style, overlay)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useOffset=True)
    _finish(ax, kind, spec, style, "Temperature (K)", ylabel, legend_handles=handles)
    _acms_axis_view(ax, spec, style)
    return fig


def render_acms_chi_prime_t(results, spec=None, style=None, overlay=None):
    yl = _acms_units(_as_list(results)[0])[0]
    return _acms_single(results, "acms_chi_prime_t", yl, spec, style, overlay)


def render_acms_chi_dprime_t(results, spec=None, style=None, overlay=None):
    results = _as_list(results)
    yl = _acms_units(results[0])[1]
    fig = _acms_single(results, "acms_chi_dprime_t", yl, spec, style, overlay)
    spec = spec or PlotSpec(); style = style or GlobalStyle()
    # Per-curve T_f markers: one vertical line per curve with a detected χ″ peak, in ITS
    # group's colour (matches the point colour beside it); dotted + reduced alpha when that
    # peak is low-confidence (Tc-marker convention). spec.tc_marker switches them all off.
    # Non-overlay only — overlay recolours by file, so group colours would not match.
    if overlay is not None or not _acted.flag(spec, "tc_marker"):
        return fig
    ax = fig.axes[0]
    kind = _KIND["acms_chi_dprime_t"]
    plotted = [s for r in results
               for s in select_series(kind.series(r, field_unit=style.field_unit), spec)]
    groups = []
    for s in plotted:
        if s.group not in groups:
            groups.append(s.group)
    gcolor = _group_color_map(groups, style)      # same map _plot_data_grouped built
    for c in (results[0].data or {}).get("curves") or []:
        p = c.get("peak")
        if not p or p.get("t_f_k") is None:
            continue
        col = gcolor.get(_acms_label(c))
        if col is None:                            # curve deselected via spec.curves
            continue
        low = p.get("low_confidence")
        ax.axvline(p["t_f_k"], color=col, linestyle=(":" if low else "--"),
                   alpha=(0.55 if low else 1.0), lw=style.line_width, gid="refline")
        if low:                                      # doubt visible on the figure (PQ-4 conv.)
            ax.text(p["t_f_k"], 0.02, " (low confidence)",
                    transform=ax.get_xaxis_transform(), rotation=90, va="bottom", ha="left",
                    fontsize=style.font_pt - 2, color=col, alpha=0.6)
    return fig


def render_acms_mdc_t(results, spec=None, style=None, overlay=None):
    return _acms_single(results, "acms_mdc_t", "M-DC (emu)", spec, style, overlay)


# ---- TTO (thermal transport) renderers ----
_TTO_DIR_NAMES = {"o": "↑ warming", "^": "↓ cooling", "s": "mixed"}


def _tto_handles(plotted, spec, style, gcolor=None):
    """(group->colour map, folded legend handles). One proxy per colour group, plus a
    direction key (marker encodes ramp direction) only when more than one direction is
    actually present — a lone 'cooling' marker key would be noise.

    The group proxy carries the marker THAT GROUP IS ACTUALLY DRAWN WITH (same expression as
    `_tto_draw`), not a hard-coded 'o': the real gate file is a cooling ramp drawn with '^',
    so a fixed 'o' key matched nothing on the canvas.
    `gcolor` overrides the group->colour map (overlay mode colours by FILE)."""
    groups, gmarker = [], {}
    for _, s in plotted:
        if s.group not in groups:
            groups.append(s.group)
            gmarker[s.group] = s.marker if (s.marker and spec.channel_markers) else style.marker
    gcolor = gcolor or _group_color_map(groups, style)
    handles = [Line2D([], [], ls="none", marker=gmarker[g], color=gcolor[g], label=g)
               for g in groups]
    markers_seen = {s.marker for _, s in plotted if s.marker}
    if len(markers_seen) > 1:
        handles += [Line2D([], [], ls="none", marker=m, color="0.35",
                           label=_TTO_DIR_NAMES.get(m, m))
                    for m in ("o", "^", "s") if m in markers_seen]
    handles += _tto_field_handles(plotted, style)
    return gcolor, handles


def _tto_field_handles(plotted, style):
    """Grey linestyle proxies naming the FIELD, added only when the linestyle actually encodes
    it — i.e. `tto_field_ls_map` fired (multi-field `tto_wf_t`), which shows up here as a 1:1
    linestyle<->field mapping over the plotted series. Single-field wf maps three linestyles
    onto ONE field, and the other three kinds carry no linestyle at all, so both stay
    unchanged. Field is read back from the pinned series key `<prefix>:<field %g>:<dir>`."""
    ls_field = {}
    for _, s in plotted:
        if not s.linestyle:
            continue
        try:
            f = float(s.key.split(":")[1])
        except (IndexError, ValueError):
            return []
        ls_field.setdefault(s.linestyle, set()).add(f)
    if len(ls_field) < 2 or any(len(v) != 1 for v in ls_field.values()):
        return []
    pairs = [(ls, next(iter(v))) for ls, v in ls_field.items()]
    if len({f for _, f in pairs} ) != len(pairs):
        return []
    return [Line2D([], [], ls=ls, color="0.35",
                   label=tto_field_ls_label(f, style.field_unit))
            for ls, f in sorted(pairs, key=lambda p: p[1])]


# Bands are an explicit allow-list because `_tto_draw` is SHARED (I2): without it `tto_wf_t`
# would get a band on its kappa component -- built by the same `_tto_curve_series` with a
# `kappa_std` array available -- and none on kappa_e/kappa_ph, silently meaning "only one of
# these three curves has an error estimate". The derived quantities have no propagated sigma;
# that work is deferred.
_TTO_BAND_KINDS = {"tto_kappa_t", "tto_seebeck_t", "tto_zt_t", "tto_summary_t"}
# Kinds carrying the opt-in fitted-window shade (PlotSpec.fit_window_shade, default OFF)
_SHADE_KINDS = {"cp_over_t", "hc_c_over_t_linear", "resistivity_rho_t"}
_TTO_BAND_ALPHA = 0.20
_TTO_BAND_ZORDER = 1.5      # under the lines' default zorder 2 -> paint order is immaterial


_TTO_BAND_MARKER_SCALE = 0.55   # marker shrink applied ONLY while a band is drawn (I3)


def _tto_marker_size(kind, spec, style):
    """Marker size for a TTO series, shrunk while the error band is on (final review I3).

    The band was measurably invisible: rendering each kind twice at IDENTICAL y-limits and
    diffing pixel-by-pixel, turning the band on changed 14 px on `tto_seebeck_t` (0.014 % of
    the figure), 297 on `tto_zt_t`, 747 on `tto_kappa_t` and 1255 on `tto_summary_t`. The
    cause is footprint, not opacity: 976 FILLED markers at the default size cover essentially
    the whole ribbon wherever it is narrow, and they are the same colour as the band.

    The lever is the marker, NOT alpha/zorder: `_TTO_BAND_ALPHA == 0.20` and
    `_TTO_BAND_ZORDER == 1.5` are a pinned artist contract, and raising either would paint the
    ribbon OVER the data it is supposed to qualify.

    Applies only when a band is actually drawn (`spec.error_band` AND a band-carrying kind), so
    every default render -- and every non-band kind at any setting -- is byte-identical. On
    `tto_seebeck_t` the band is honestly sub-pixel (sigma_S is ~0.1 % of S) and nothing here
    can or should change that."""
    ms = eff_marker_size(style)
    if spec.error_band and kind.key in _TTO_BAND_KINDS:
        return max(ms * _TTO_BAND_MARKER_SCALE, 1.5)
    return ms


def _tto_draw_bands(ax, plotted, kind, spec, style, gcolor, yscale=1.0):
    """±1σ shaded bands for TTO series, opt-in via `spec.error_band` (E2, default OFF).

    `fill_between`, not `errorbar` (E6): 976 dense points would make per-point caps an
    unreadable hairball. Returns the finite (lo, hi) y-extent of every band drawn on `ax`, or
    None -- the y-view helpers read `ax.lines` only, so without this the band is cropped
    exactly where the uncertainty is largest (I5).

    Factored out of `_tto_draw` so `render_tto_summary_t` can DEFER the rho panel's band until
    after `_rho_axis_autoscale` has applied its engineering-prefix factor (C2)."""
    if not spec.error_band or kind.key not in _TTO_BAND_KINDS:
        return None
    connect = eff_connect(style, spec) \
        and kind.key in _CONNECT_KINDS
    lo = hi = None
    for _, s in plotted:
        if getattr(s, "yerr", None) is None:
            continue
        x = np.asarray(s.x, float)
        y = np.asarray(s.y, float) * yscale
        # The `* yscale` is load-bearing and COVERED: the only caller with yscale != 1 is the
        # summary rho panel (yscale = 100.0 * the engineering-prefix factor, C2), where an
        # unscaled sigma is off by up to 1e8. Pinned by the ratio assertions in
        # test_rho_panel_band_brackets_the_rho_line_on_the_RENDERED_axis and by
        # test_draw_bands_scales_sigma_by_yscale (which drives this helper directly).
        e = np.asarray(s.yerr, float) * yscale
        # Zero a bad sigma BEFORE _connect_sort (M2): that helper INSERTS NaN separators
        # between finite x segments, and a NaN->0 substitution applied afterwards would turn
        # those separators into real zero-width band points, bridging exactly the gaps the
        # line deliberately breaks. Zeroing (not dropping) shrinks the band locally instead
        # of blanking the whole polygon.
        e = np.where(np.isfinite(e), e, 0.0)
        if connect and x.size:
            x_raw = x
            x, y = _connect_sort(x_raw, y)
            # `_connect_sort` returns sorted ARRAYS, not a permutation, so the aligned band
            # comes from a second call on the SAME pre-sort x. Do not re-implement it, and do
            # not modify it -- every existing kind depends on its byte-identical behaviour.
            _, e = _connect_sort(x_raw, e)
        ax.fill_between(x, y - e, y + e, color=gcolor[s.group], alpha=_TTO_BAND_ALPHA,
                        linewidth=0, zorder=_TTO_BAND_ZORDER, gid="errband")
        edge = np.concatenate([y - e, y + e])
        edge = edge[np.isfinite(edge)]
        if edge.size:
            lo = float(edge.min()) if lo is None else min(lo, float(edge.min()))
            hi = float(edge.max()) if hi is None else max(hi, float(edge.max()))
    if lo is None:
        return None
    prev = getattr(ax, "_tto_band_extent", None)
    ax._tto_band_extent = ((lo, hi) if prev is None
                           else (min(prev[0], lo), max(prev[1], hi)))
    return lo, hi


def _tto_expand_ylim_for_bands(ax, spec, style):
    """Grow this axis's ylim to contain any recorded band extent (I5). EXPANSION ONLY, never
    contraction; skipped entirely when explicit spec limits are set (the same bypass
    `_apply_robust_view` uses). No band -> no recorded extent -> no call effect, so an
    `error_band=False` render is byte-identical. Idempotent, so it is safe to call again after
    a second view setter (`render_tto_zt_t` does, because `_tto_full_view` reads lines only).

    `style` is unused and kept deliberately: the signature mirrors `_apply_robust_view` /
    `_tto_full_view` and is a documented interface in this plan. Do not "clean it up".

    THIS BODY IS LIVE, NOT DEFENSIVE. It is inert only at the DEFAULT `robust_k=8` on the
    current fixtures, where autoscale (which does see the fill_between collection) already
    covers the ribbon. It BITES as soon as `_apply_robust_view` does: that helper runs INSIDE
    `_finish`, after the band is drawn, and it reads `ax.lines` ONLY — so it re-clips the view
    to a line-derived envelope that knows nothing about the band. `robust_k` is a user-settable
    `GlobalStyle` knob exposed in the GUI, so this is a reachable configuration, not a
    hypothetical. Measured on tto_real_subset.dat / tto_summary_t / rho panel at
    `GlobalStyle(robust_k=1.5)`: with this body live the ylim is (220.514, 374.039) — exactly
    the band extent; with it stubbed the ylim is (246.602, 365.656) while the band still spans
    (220.514, 374.039), i.e. CLIPPED AT BOTH ENDS, including the low-T point where rho carries
    its largest uncertainty. Pinned by test_rho_band_survives_a_biting_robust_view (real render
    path, robust_k=1.5) and, on a constructed extent, by
    test_expand_ylim_grows_the_view_for_a_band_wider_than_the_data (plus the three bypasses)."""
    extent = getattr(ax, "_tto_band_extent", None)
    # The non-linear-y bypass is NOT optional (I2): `y - e` is by construction below `y`, and
    # kappa_ph/S/ZT cross or approach zero, so on a user-selected log y (`PlotSpec.yscale`,
    # exposed in the GUI's AxisStrip) `set_ylim(bottom<=0)` is silently IGNORED with a
    # UserWarning and the view is left half-expanded. Same bypasses `_apply_robust_view`
    # (render.py:369-372) and `_tto_full_view` (render.py:2740-2742) already carry.
    if (extent is None or ax.get_yscale() != "linear"
            or spec.ymin is not None or spec.ymax is not None):
        return
    lo, hi = extent
    bottom, top = ax.get_ylim()
    ax.set_ylim(bottom=min(bottom, lo), top=max(top, hi))


def _tto_draw(ax, plotted, kind, spec, style, gcolor, yscale=1.0, draw_bands=True):
    """Draw TTO series with group colours, direction markers and (default-on) connecting
    lines. Bespoke on purpose: `_plot_data` colours by series index, so its colours would not
    match the folded per-group legend, and `_plot_data_grouped` never connects — a 976-point
    smooth curve is unreadable as scatter. `yscale` lets the stacked headline convert the rho
    panel from Ohm*m to Ohm*cm before `_rho_axis_autoscale` picks an engineering prefix.

    `draw_bands=False` DEFERS the band to the caller — used by `render_tto_summary_t` for the
    rho panel only, whose band must be drawn after `_rho_axis_autoscale`'s factor (C2).
    Returns the band's (lo, hi) y-extent, or None."""
    extent = _tto_draw_bands(ax, plotted, kind, spec, style, gcolor, yscale) if draw_bands \
        else None
    connect = eff_connect(style, spec) \
        and kind.key in _CONNECT_KINDS
    for _, s in plotted:
        x = np.asarray(s.x, float)
        y = np.asarray(s.y, float) * yscale
        if connect and x.size:
            x, y = _connect_sort(x, y)
        marker = s.marker if (s.marker and spec.channel_markers) else style.marker
        kw = dict(marker=marker, ls="none", ms=_tto_marker_size(kind, spec, style),
                  color=gcolor[s.group], label="_nolegend_")
        if connect:
            kw["ls"] = (s.linestyle or "-")
            kw["lw"] = style.line_width
        if style.edge_color is not None:
            kw["markeredgecolor"] = style.edge_color
        if style.edge_width is not None:
            kw["markeredgewidth"] = style.edge_width
        ax.plot(x, y, **kw)
    return extent


def _tto_legend(ax, handles, spec, style):
    """Folded legend, always drawn (the gate file is a single curve, so a '>1 series'
    condition would leave the figure with no field/direction annotation at all).

    Placement is the occupancy chooser's (KNOWN-ISSUES 5): the old unconditional
    outside-right relocation spent ~20-25% of canvas width on a two-entry legend even when
    the upper-right quadrant was empty. A file whose data fan really fills the panel still
    relocates — the chooser measures it instead of assuming it. Explicit legend_loc wins."""
    legend_sz = style.legend_size if style.legend_size is not None else style.font_pt - 1
    legend_prop = {"size": legend_sz}
    if style.font_family:
        legend_prop["family"] = style.font_family
    _draw_legend(ax, legend_prop, style, spec, handles)


def _tto_lowt_inset(ax, results, spec, style):
    """Low-T kappa inset: [0, 30] K, 42%/40% lower-right, data only (no fit line), per the
    UO2 reference figure. This is a RE-IMPLEMENTATION of the `_rho_lowt_inset` recipe, not a
    call into it — that helper reads resistivity-shaped data (d['bridges'][i]['rho_t_curves']).
    Suppressed when spec.lowt_inset is False, the data starts above 30 K, or fewer than 5
    points fall inside the window (same guards as _rho_lowt_inset)."""
    if not _acted.flag(spec, "lowt_inset"):
        return None
    curves = (results[0].data or {}).get("curves") or []
    if not curves:
        return None
    curve = max(curves, key=lambda c: len(c.get("t") or []))
    T = np.asarray(curve.get("t") or [], float)
    K = np.asarray(curve.get("kappa") or [], float)
    m = np.isfinite(T) & np.isfinite(K)
    T, K = T[m], K[m]
    if T.size == 0 or float(T.min()) > 30.0:
        return None
    w = (T >= 0) & (T <= 30.0)
    if int(np.count_nonzero(w)) < 5:
        return None
    iax = _lowt_inset_axes(ax, spec, style)    # measured corner, or dropped-with-note (None)
    if iax is None:
        return None
    # The inset's markers shrink with the band for the same reason the host's do (I3): at
    # 976 points they are dense enough to bury the ribbon entirely (looked at: an unshrunk
    # inset is a solid black worm). error_band off -> unchanged, so gallery renders are
    # byte-identical.
    ims = max(eff_marker_size(style) - 1.0, 2.0)
    if spec.error_band:
        ims = max(ims * _TTO_BAND_MARKER_SCALE, 1.0)
    iax.plot(T[w], K[w], marker="s", markerfacecolor="none", ls="none",
             ms=ims, color="0.2",
             markeredgewidth=(style.edge_width if style.edge_width is not None else 0.8))
    # I1 (final review): the inset MUST carry the band too. It magnifies exactly the region
    # where kappa's relative sigma is largest (measured on the gate file: max 8.60 % at
    # 4.033 K, median 1.20 % over this window, against ~0.1 % at room T), so an unbanded inset
    # beside a banded main axis shows the low-T data as the EXACT data -- the same "only one of
    # these curves has an error estimate" defect the _TTO_BAND_KINDS allow-list exists to
    # prevent, applied to two panels of one figure.
    #
    # Drawn HERE rather than by `_tto_draw_bands(iax, plotted, ...)`: the inset plots ONE
    # curve (the longest), not the `plotted` series list, so feeding it every series would
    # band curves whose markers are not in the inset at all. Same alpha/zorder/gid contract.
    #
    # No `_tto_expand_ylim_for_bands` here either, and that is NOT an oversight: the inset has
    # no view override (`_apply_robust_view`/`_tto_full_view` run on the host axes only), so
    # its limits come from matplotlib's own autoscale, which DOES see the fill_between
    # collection. Calling the expander would `set_ylim` from a get_ylim() that has not been
    # autoscaled yet -- freezing the inset at the default (0, 1).
    std = curve.get("kappa_std") or []
    if spec.error_band and len(std) == len(curve.get("t") or []):
        S = np.asarray([np.nan if v is None else v for v in std], float)[m][w]
        S = np.where(np.isfinite(S), S, 0.0)
        iax.fill_between(T[w], K[w] - S, K[w] + S, color="0.2", alpha=_TTO_BAND_ALPHA,
                         linewidth=0, zorder=_TTO_BAND_ZORDER, gid="errband")
    # Inset text: `inset_font_pt` (figure request 5; was max(5, 0.55*label) -> 5 pt at 9 pt).
    insz = inset_font_pt(style)
    _inset_ticks(iax, style, insz)
    # No x-label: the inset sits at lower-right and an x-label drops into the host's tick band
    # (same craft note as _rho_lowt_inset). The host axis already reads "Temperature (K)".
    iax.set_ylabel("κ (W K⁻¹ m⁻¹)", fontsize=insz, labelpad=1, **_fam(style))
    for sp in iax.spines.values():
        sp.set_linewidth(0.5)
    return iax


def _tto_full_view(ax, spec, style):
    """Full-extent y-view, applied AFTER `_finish` so it overrides `_apply_robust_view` for
    this axis only. Used by `tto_zt_t` alone.

    WHY: ZT is heavy-tailed BY PHYSICS (ZT = S²T/(ρκ) and S crosses zero, so the real gate
    file spans 2.2166e-10 .. 3.9232e-4 over 976 points) and the PEAK is the headline number.
    `_apply_robust_view`'s per-line median±8·MAD envelope tops out at 3.3457e-5; the tail test
    `dmax - hi > 0.05*(dmax-dmin)` clears, so it fires and sets top ≈ 3.5130e-5 — 11x below
    the peak (all measured on the real file). `_acms_axis_view` is NOT an alternative: its
    1-99% envelope tops out at q99 = 2.755e-4 + 5% pad ≈ 2.89e-4, still below the peak.

    Same bypass guards as `_apply_robust_view`, so this stays a targeted correction rather
    than a clamp: explicit spec limits, non-linear y, or robust_view switched off -> no-op
    (matplotlib autoscale already shows everything in that last case).

    ADDITIVE: called from `render_tto_zt_t` only. No existing kind reaches it."""
    use = spec.robust_view if spec.robust_view is not None else style.robust_view
    if not use or ax.get_yscale() != "linear" or spec.ymin is not None or spec.ymax is not None:
        return
    vals = [np.asarray(ln.get_ydata(), float) for ln in ax.lines
            if ln.get_gid() not in NON_DATA_GIDS]
    a = np.concatenate(vals) if vals else np.array([])
    a = a[np.isfinite(a)]
    if a.size == 0:
        return
    lo, hi = float(a.min()), float(a.max())
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        return
    pad = 0.05 * (hi - lo)
    ax.set_ylim(bottom=lo - pad, top=hi + pad)


_TTO_KIND_CAP = {"tto_kappa_t": "thermal_conductivity", "tto_seebeck_t": "seebeck",
                 "tto_zt_t": "figure_of_merit", "tto_wf_t": "wiedemann_franz",
                 # L/L0 = kappa*rho/(L0*T) needs rho, so a rho-less file reuses the
                 # wiedemann_franz decline reason ("requires finite ρ > 0") verbatim rather
                 # than the generic "no curves selected".
                 "tto_lorenz_t": "wiedemann_franz"}


def _tto_empty_note(ax, results, kind_key, style):
    """Centred note on an empty TTO figure, so it reads as 'this file has no such data'
    rather than a broken plot (blank 0-1 axes were what the reviewer saw for tto_seebeck_t on
    the gap file and tto_wf_t on the no-rho file). The text is the ANALYZER'S OWN capability
    `reason` — no new copy invented here; when the capability IS applicable the emptiness came
    from the curve selection instead, so say that. Only ever drawn when nothing was plotted."""
    reason = None
    caps = ((results[0].data or {}).get("capabilities") or []) if results else []
    want = _TTO_KIND_CAP.get(kind_key)
    for c in caps:
        if c.get("name") == want and not c.get("applicable"):
            reason = c.get("reason") or None
            break
    ax.text(0.5, 0.5, reason or "no curves selected", transform=ax.transAxes,
            ha="center", va="center", color="0.35", gid=_TTO_NOTE_GID, clip_on=True,
            fontsize=(style.label_size if style.label_size is not None else style.font_pt),
            **({"fontfamily": style.font_family} if style.font_family else {}))


_TTO_NOTE_GID = "tto_note"
_TTO_NOTE_MIN_PT = 6.0          # floor: below this the explanation stops being readable at all
_TTO_NOTE_FIT_FRAC = 0.92       # keep a margin inside the axes box
_TTO_NOTE_FIT_PASSES = 4


def _fit_tto_notes(fig, floor=_TTO_NOTE_MIN_PT, frac=_TTO_NOTE_FIT_FRAC,
                   passes=_TTO_NOTE_FIT_PASSES):
    """Cap each empty-panel note's font so the CENTRED text fits inside its own axes width.

    Same remedy (and same shape) as `_fit_ylabels_to_axes`, which caps a ylabel to its axes
    HEIGHT. Without it the note is drawn at the full label size with no width fitting, so at a
    GUI card width of ≤60 mm and font_pt=14 the sentence runs past both spines and prints
    straight through the rotated y-axis label — an illegible garble on the very figures the
    note exists to make legible (measured on `tto_norho_synth.dat`: inside the axes at 90/70
    mm, outside and overprinting the ylabel at 60/50 mm). `clip_on=True` on the Text is the
    backstop for the floor case. No-op when the note already fits, so the 9 pt gallery renders
    are untouched. MUST be called after `_finish` — the axes box is only final once the
    layout engine has run with the real labels in place."""
    notes = [t for ax in fig.axes for t in ax.texts if t.get_gid() == _TTO_NOTE_GID]
    if not notes:
        return
    for _ in range(passes):
        fig.draw_without_rendering()        # run the layout engine: extents must be final
        rend = fig.canvas.get_renderer()
        changed = False
        for t in notes:
            ax_w = t.axes.get_window_extent(rend).width * frac
            t_w = t.get_window_extent(rend).width
            size = t.get_fontsize()
            if ax_w > 0 and t_w > ax_w and size > floor:
                t.set_fontsize(max(floor, size * ax_w / t_w))
                changed = True
        if not changed:
            break


def _tto_blank_yaxis(ax):
    """Strip the y ticks of an empty (note-only) panel: matplotlib's default 0-1 ticks under a
    real unit label read as a populated axis whose points are hiding somewhere (visual gate).
    MUST be called AFTER `_finish` — its `ax.set_yscale(...)` reinstalls the scale's default
    locator and would undo this."""
    ax.set_yticks([])


def _tto_kappa_ph_fit_line(ax, results, plotted, style):
    """F5: the phonon power law kappa_ph = B*T^n the analyzer fitted (`data.kappa_ph_fit`),
    drawn over its own window (`window_k`) and nowhere else, on the kappa decomposition.
    Nothing is drawn when the fit declined (kappa_ph_fit is None) or when no kappa_ph
    series is on the figure. Its window is bracketed on the T axis (the fit spans a few K of
    a 300 K axis). n, its sigma and its window spread live in the table/annotation, not here:
    the legend names the model only."""
    if not any("ph" in str(getattr(s, "group", "") or getattr(s, "key", "")) for _, s in plotted):
        return None
    kf = ((results[0].data or {}).get("kappa_ph_fit") if results else None) or None
    if not kf:
        return None
    try:
        lo, hi = (float(v) for v in kf["window_k"])
        b, n = float(kf["b"]), float(kf["n"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo > 0 and np.isfinite(b) and np.isfinite(n)):
        return None
    T = np.linspace(lo, hi, 60)
    color = style.fit_color if style.fit_color is not None else "k"
    ln = _fit_plot(ax, T, b * np.power(T, n), style, series_color=color,
                   label=r"$\kappa_\mathrm{ph} = B\,T^{n}$ fit")
    ln.set_zorder(_FIT_ABOVE_DATA_Z)
    _fit_window_bracket(ax, lo, hi, ln.get_color())
    return ln


def _tto_single(results, kind_key, ylabel, spec, style, overlay):
    """Single-panel TTO renderer (kappa, S, ZT or the kappa decomposition vs T).

    EMPTY-SERIES TOLERANCE (spec §6): unlike `_plot_data`, an empty selection does NOT raise
    here — it produces an empty-axes figure. Required so `tto_seebeck_t` still renders on a
    file whose Seebeck column is absent (the gap fixture) instead of blowing up."""
    results, kind, spec, style, fig, ax = _setup(results, kind_key, spec, style)
    empty = False
    if overlay is not None:
        handles = None
        # The tolerance has to hold in OVERLAY mode too: `_plot_data`'s overlay branch raises
        # on an empty selection, so "Add to compare…" on a Seebeck-less file used to blow up
        # exactly where the single-file view renders an explanatory figure. The note reads the
        # FIRST result's capabilities (the same convention as the non-overlay path).
        try:
            _plot_data(ax, results, kind, spec, style, overlay)
        except ValueError:
            empty = True
            _tto_empty_note(ax, results, kind_key, style)
    else:
        plotted = [(r, s) for r in results
                   for s in select_series(kind.series(r, field_unit=style.field_unit), spec)]
        if plotted:
            gcolor, handles = _tto_handles(plotted, spec, style)
            _tto_draw(ax, plotted, kind, spec, style, gcolor)
            if kind_key == "tto_wf_t" and _acted.flag(spec, "fit_line"):
                fl = _tto_kappa_ph_fit_line(ax, results, plotted, style)
                if fl is not None:
                    handles = list(handles) + [fl]
        else:
            handles = None
            empty = True
            _tto_empty_note(ax, results, kind_key, style)
    # Overlay mode: `_plot_data` already labelled each line by file, so let `_finish` draw the
    # standard per-file legend — the `_acms_single` convention (render.py:2523 passes
    # legend_handles=None and leaves draw_legend at its default True, so `_draw_legend` falls
    # back to ax.get_legend_handles_labels()). Only the bespoke FOLDED per-group legend is
    # placed by hand, below. Hard-coding draw_legend=False here would render N unlabelled
    # curves in "Add to compare…" mode.
    _finish(ax, kind, spec, style, "Temperature (K)", ylabel,
            draw_legend=(overlay is not None and not empty))
    # ZT runs ~1e-4, which plain ticks render as "0.0000 … 0.0004" (the reader counts zeros);
    # a mathtext ScalarFormatter lifts the exponent into a "x10^-4" offset instead. TTO-only:
    # every other kind keeps matplotlib's default formatter. MUST come after `_finish` —
    # its `ax.set_yscale(...)` reinstalls the scale's default formatter and would wipe this
    # (which is exactly why the earlier `ticklabel_format` call had no visible effect).
    if ax.get_yscale() == "linear":     # a ScalarFormatter on a log axis (tto_lorenz_t
        yfmt = ScalarFormatter(useMathText=True)   # since #16) renders '0.010 x10^2' ticks;
        yfmt.set_powerlimits((-2, 2))   # also supersedes the PQ-1 comma formatter on this
        ax.yaxis.set_major_formatter(yfmt)  # axis: an offset beats ",.0f" rounding for µV/K
    if handles is not None:
        _tto_legend(ax, handles, spec, style)
    if empty:
        _tto_blank_yaxis(ax)            # note-only figure: no y scale to read
        _fit_tto_notes(fig)             # after _finish: the axes box must be final
    _tto_expand_ylim_for_bands(ax, spec, style)     # I5: the y-view helpers read ax.lines only
    return fig


def _legend_clear_of_inset(ax, iax):
    """Keep an INSIDE legend off a low-T inset. Shared by the TTO and heat-capacity
    inset-bearing kinds. `_draw_legend`'s inside route uses loc='best', whose overlap search
    sees only the host axes' own artists -- the inset is a separate Axes, so at font_pt=14
    'best' put the lone 'cooling' entry exactly under the inset and it vanished.

    Conditional: only acts when the two boxes actually overlap, so a render where they do not
    is untouched. Final polish D10: the old fix forced 'upper left' blindly -- on the TTO
    kappa(T) card that is exactly where the rising peak is, so the key sat on the data. Now
    every inside position is scored: never the inset, then the fewest data points covered,
    in matplotlib's own preference order. Re-chosen when the GUI resizes the figure."""
    if iax is None:
        return
    leg = ax.get_legend()
    if leg is None:
        return
    fig = ax.get_figure()

    def choose(relayout):
        if getattr(leg, "_cryosweep_k1", False):
            return            # rule B placed this key clear of the inset (corner or below)
        relayout(fig)
        rend = fig.canvas.get_renderer()
        if not iax.get_visible() or \
                not leg.get_window_extent(rend).overlaps(iax.get_window_extent(rend)):
            return
        pts = np.vstack([ax.transData.transform(np.asarray(ln.get_xydata(), float))
                         for ln in ax.get_lines() if ln.get_gid() not in NON_DATA_GIDS
                         and len(ln.get_xydata())] or [np.empty((0, 2))])
        pts = pts[np.isfinite(pts).all(axis=1)]
        best, best_key = None, None
        for k, loc in enumerate(_LEGEND_INSIDE_LOCS):
            leg.set_loc(loc)
            lb = leg.get_window_extent(rend)
            on_inset = lb.overlaps(iax.get_window_extent(rend))
            covered = int(((pts[:, 0] >= lb.x0) & (pts[:, 0] <= lb.x1) &
                           (pts[:, 1] >= lb.y0) & (pts[:, 1] <= lb.y1)).sum())
            key = (on_inset, covered, k)
            if best_key is None or key < best_key:
                best, best_key = loc, key
        leg.set_loc(best)

    choose(lambda f: f.canvas.draw())
    _install_size_refit(fig, choose)


def render_tto_kappa_t(results, spec=None, style=None, overlay=None):
    spec = spec or PlotSpec(); style = style or GlobalStyle()
    fig = _tto_single(results, "tto_kappa_t", "κ (W K⁻¹ m⁻¹)", spec, style, overlay)
    if overlay is None:
        iax = _tto_lowt_inset(fig.axes[0], _as_list(results), spec, style)
        _legend_clear_of_inset(fig.axes[0], iax)
    return fig


def render_tto_seebeck_t(results, spec=None, style=None, overlay=None):
    spec = spec or PlotSpec(); style = style or GlobalStyle()
    fig = _tto_single(results, "tto_seebeck_t", "S (µV/K)", spec, style, overlay)
    # Hard zero line: S crosses zero on the real file. Drawn AFTER _finish so the robust view
    # is already set; gid="refline" keeps it out of any later view computation.
    fig.axes[0].axhline(0, color="black", lw=0.8, gid="refline")
    return fig


def render_tto_zt_t(results, spec=None, style=None, overlay=None):
    spec = spec or PlotSpec(); style = style or GlobalStyle()
    fig = _tto_single(results, "tto_zt_t", "ZT", spec, style, overlay)
    # THE ONLY kind that overrides the robust view: it clips the ZT peak (measured top
    # 3.5130e-05 vs peak 3.9232e-04 on the real file). See _tto_full_view's docstring.
    _tto_full_view(fig.axes[0], spec, style)
    # _tto_full_view re-derives the view from ax.lines, so re-apply the band expansion after it
    _tto_expand_ylim_for_bands(fig.axes[0], spec, style)
    return fig


def render_tto_wf_t(results, spec=None, style=None, overlay=None):
    return _tto_single(results, "tto_wf_t", "κ (W K⁻¹ m⁻¹)", spec, style, overlay)


def render_tto_lorenz_t(results, spec=None, style=None, overlay=None):
    """L/L0 vs T with a hard reference line at the Sommerfeld value 1.0.

    L/L0 ~ 1 is elastic/electron-dominated transport, > 1 a phonon contribution, < 1 inelastic
    scattering -- so the line at 1.0 is the whole point of the figure, not decoration. Drawn
    AFTER _tto_single (i.e. after `_finish`) so the y-view is already set, with gid="refline"
    keeping it out of every later view computation, exactly as tto_seebeck_t's zero line is.

    NO ERROR BAND (deliberately absent from `_TTO_BAND_KINDS`): ZT is banded because its sigma
    is MEASURED (the file's `Merit Std.Dev.` column), whereas L/L0 -- like kappa_e and
    kappa_ph -- would need its sigma PROPAGATED through kappa*rho/(L0*T). There is no
    `lorenz_ratio_std` on the Series, so listing the kind here would either draw nothing or
    invite an ad-hoc band."""
    spec = spec or PlotSpec(); style = style or GlobalStyle()
    fig = _tto_single(results, "tto_lorenz_t", "L/L₀", spec, style, overlay)
    ax = fig.axes[0]
    # KNOWN-ISSUES #16: the kind is log-y by default now, and on the log axis the reference
    # at 1 must actually be IN the view — autoscale covers only the data, so a curve that
    # never reaches 1 (the shipped example spans ~8-200) would leave the line below the
    # bottom edge, which is the linear-axis defect all over again. Extend the near limit to
    # bracket 1.0 with a factor of clearance; user-set limits (spec.ymin/ymax) win, and an
    # explicit linear yscale keeps the old data-driven view untouched.
    if ax.get_yscale() == "log" and any(ln.get_gid() is None for ln in ax.lines):
        lo, hi = ax.get_ylim()
        if spec.ymin is None and lo > 0 and lo > 1.0 / 1.35:
            ax.set_ylim(bottom=1.0 / 1.35)
        if spec.ymax is None and hi < 1.35:
            ax.set_ylim(top=1.35)
    ax.axhline(1.0, color="black", lw=0.8, gid="refline")
    # LABEL the line, same idiom as hc_full_cp_t's Dulong–Petit line: an unlabelled thin black
    # rule reads as a gridline, and the gallery reference this entry cites is characterised by a
    # *labeled* horizontal reference line. Zero (tto_seebeck_t) is self-evident; L/L₀ = 1 is not.
    # Guarded on the line being IN VIEW -- the robust view is derived from the data, so on a
    # curve that never approaches 1 (the synth fixtures sit at 1.013-1.030) 1.0 falls outside
    # ax.get_ylim() and a label would be drawn on empty canvas outside the axes.
    # ...and on there BEING data: an empty/gated selection keeps the default 0-1 view, which
    # brackets 1.0, so the guard alone would label the explanatory note's blank canvas.
    lo, hi = ax.get_ylim()
    if any(ln.get_gid() is None for ln in ax.lines) and lo <= 1.0 <= hi:
        # font_pt-1 + font_family, i.e. the repo's ANNOTATION idiom (1157/1504/1740), not the
        # literal fontsize="small" of the two older reference-line labels: rcParams is never
        # touched here, so "small" is a fixed absolute size and visibly under-scales at 14 pt.
        fam = {"fontfamily": style.font_family} if style.font_family else {}
        ax.text(0.02, 1.0, "Wiedemann–Franz (L = L₀)", transform=ax.get_yaxis_transform(),
                va="bottom", ha="left", fontsize=style.font_pt - 1, gid="refline-label:h",
                **fam)
        # created AFTER _finish (the in-view guard needs the settled ylim), so the
        # canonical inset->labels->legend order cannot apply: place it now, with the
        # already-drawn legend as an obstacle.
        _place_refline_labels(ax, style)
    return fig


_TTO_PANEL_PREFIX = ("kappa:", "seebeck:", "rho:")
# Panel -> the Task-6 single kind whose capability explains an empty panel, so `_tto_empty_note`
# can reuse the ANALYZER's own `reason` text (no new copy). rho borrows wiedemann_franz, whose
# reason is literally "requires finite ρ > 0".
_TTO_PANEL_NOTE_KIND = {"kappa:": "tto_kappa_t", "seebeck:": "tto_seebeck_t",
                        "rho:": "tto_wf_t"}
_TTO_PANEL_TAGS = ("(a)", "(b)", "(c)")
_TTO_EDGE_TICK_FRAC = 0.08      # ~half a tick-label height at the default panel height
YLABEL_MIN_PT = 6.0             # floor for the stacked-headline ylabel autofit
YLABEL_FIT_FRAC = 0.97          # leave a hair of slack so a rounded glyph box can't touch
YLABEL_FIT_PASSES = 3           # shrinking a label re-runs the layout -> re-measure


def _fit_ylabels_to_axes(fig, floor=YLABEL_MIN_PT, frac=YLABEL_FIT_FRAC,
                         passes=YLABEL_FIT_PASSES):
    """Cap each panel's ylabel font size so the ROTATED label fits inside its own axes height.

    Constrained layout does NOT grow the canvas for a ylabel taller than its axes: it lets the
    label overflow, so on the stacked headline (three panels sharing a 70 mm figure) the top
    label ran off the figure edge — clipped to `W K⁻¹ m` at 14 pt, losing its closing `)` even
    at the 9 pt default — and the middle one overprinted its neighbours. Same remedy as
    `LEGEND_DENSE_PT`: cap the font, keep the geometry, font-size-invariant. No-op when the
    label already fits, so single-panel kinds are untouched."""
    for _ in range(passes):
        fig.draw_without_rendering()        # run the layout engine: extents must be final
        rend = fig.canvas.get_renderer()
        changed = False
        for ax in fig.axes:
            lab = ax.yaxis.label
            if not lab.get_text():
                continue
            lab_h = lab.get_window_extent(rend).height
            ax_h = ax.get_window_extent(rend).height * frac
            size = lab.get_fontsize()
            if ax_h > 0 and lab_h > ax_h and size > floor:
                lab.set_fontsize(max(floor, size * ax_h / lab_h))
                changed = True
        if not changed:
            break
    # One common size across the stack: three panel labels at three different sizes reads as a
    # mistake in a journal figure. Shrinking further can only help containment, so this is safe.
    labs = [ax.yaxis.label for ax in fig.axes if ax.yaxis.label.get_text()]
    if labs:
        smallest = min(lab.get_fontsize() for lab in labs)
        for lab in labs:
            lab.set_fontsize(smallest)


def _tto_trim_edge_ticks(ax, low, high, frac=_TTO_EDGE_TICK_FRAC):
    """Drop the y ticks that sit against a SHARED panel edge of the stacked headline.

    Their labels straddle the boundary — they collide with the neighbouring panel's, and
    because constrained layout packs TIGHT bboxes (not axes boxes) they also re-open exactly
    the gutter `hspace=0` just closed, so the panels stop abutting. Density is first raised
    (nbins=6, AutoLocator's own steps) so trimming both edges cannot leave a lone tick, then
    the survivors are pinned with a FixedLocator — stable across the exporter's
    `set_size_inches`, since the ticks are data-space. Linear scales only (a log panel's
    ticks are not linearly spaced and are the user's explicit choice)."""
    if ax.get_yscale() != "linear":
        return
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    lo, hi = ax.get_ylim()
    span = hi - lo
    if not np.isfinite(span) or span <= 0:
        return
    keep = [t for t in ax.get_yticks() if lo <= t <= hi
            and not (low and (t - lo) < frac * span)
            and not (high and (hi - t) < frac * span)]
    ax.yaxis.set_major_locator(FixedLocator(keep))


def _tto_summary_plotted(results, kind, spec, style, overlay):
    """(plotted, gcolor_override) for the stacked headline.

    Overlay ("Add to compare…") mode: the GUI checklist commits FILE-QUALIFIED keys
    (`{file_id}::{raw_key}`, see `overlay_series`), so selection must match on the EFFECTIVE
    key — matching raw keys empties the selection and the figure raises "no series selected".
    The Series keeps its RAW key (the panel router reads the `kappa:`/`seebeck:`/`rho:`
    prefix) and is re-grouped onto the FILE label, so each file gets its own colour and one
    legend entry instead of every file sharing one curve-label colour (file identity lost).
    Non-overlay mode is unchanged and returns no colour override."""
    if overlay is None:
        plotted = [(r, s) for r in results
                   for s in select_series(kind.series(r, field_unit=style.field_unit), spec)]
        return plotted, None
    want = None if spec.curves is None else set(spec.curves)
    colours = _file_colours(overlay, len(results), style)
    plotted, gcolor = [], {}
    for fi, (r, of) in enumerate(zip(results, overlay)):
        for s in kind.series(r, field_unit=style.field_unit):
            eff = f"{of.file_id}::{s.key}"
            if (want is None and s.default_on) or (want is not None and eff in want):
                plotted.append((r, dataclasses.replace(s, group=of.label)))
                gcolor[of.label] = colours[fi]
    return plotted, gcolor


def render_tto_summary_t(results, spec=None, style=None, overlay=None):
    """HEADLINE: vertically-stacked shared-T panels — kappa(T) top, S(T) middle, rho(T)
    bottom (render_acms_chi_t layout). Panels are routed by the Series KEY PREFIX. The rho
    panel converts Ohm*m -> Ohm*cm (x100) before _rho_axis_autoscale picks an engineering
    prefix; that call must happen after all data lines are drawn and before any refline or
    _finish, so the robust view sees scaled data and axvline reflines are never rescaled.
    Panels ABUT (hspace=0) and carry (a)/(b)/(c) tags, per stacked shared-x journal figures."""
    spec = spec or PlotSpec(); style = style or GlobalStyle()
    results = _as_list(results); kind = _KIND["tto_summary_t"]
    fig = _new_fig(style)
    ax_k, ax_s, ax_r = fig.subplots(3, 1, sharex=True)
    # Shared x -> the panels abut (no inter-panel gutter). hspace alone is not enough under
    # constrained layout: h_pad still reserves padding around every axes, so both are zeroed.
    fig.get_layout_engine().set(hspace=0.0, h_pad=0.0)
    plotted, gcolor_override = _tto_summary_plotted(results, kind, spec, style, overlay)
    if not plotted:
        raise NothingToPlot(f"no series selected for kind {kind.key}")
    gcolor, handles = _tto_handles(plotted, spec, style, gcolor=gcolor_override)
    panels = dict(zip(_TTO_PANEL_PREFIX, (ax_k, ax_s, ax_r)))
    blank = []
    rho_items = []
    for prefix, ax in panels.items():
        items = [(r, s) for r, s in plotted if s.key.startswith(prefix)]
        if not items:
            # Degenerate file (no Seebeck / no rho): say WHY, don't leave blank 0-1 axes.
            _tto_empty_note(ax, results, _TTO_PANEL_NOTE_KIND[prefix], style)
            blank.append(ax)
            continue
        if prefix == "rho:":
            rho_items = items
        # Ohm*m -> Ohm*cm for the rho panel only; _rho_axis_autoscale then adds the prefix.
        # The rho panel's BAND is deferred to after that call (C2).
        _tto_draw(ax, items, kind, spec, style, gcolor,
                  yscale=(100.0 if prefix == "rho:" else 1.0),
                  draw_bands=(prefix != "rho:"))
    factor, rho_unit = _rho_axis_autoscale(ax_r)
    # C2: `_rho_axis_autoscale` multiplies `for ln in ax.lines` ONLY, and a fill_between
    # polygon is a PolyCollection -- it would never receive the factor, `ax.relim()` ignores
    # collections, and nothing would betray a band drawn 1e6x too small on the probe's HEADLINE
    # figure (the real file lands on the 1e6 / µΩ·cm rung). So the rho band is drawn HERE,
    # after the factor is known, at yscale = 100.0 * factor. Do NOT teach _rho_axis_autoscale
    # to walk collections: rescaling a PolyCollection's paths in place is a second way to get
    # the same number wrong, and its median is computed from gid-None LINES, so drawing the
    # band later cannot perturb the factor it picks.
    if rho_items:
        _tto_draw_bands(ax_r, rho_items, kind, spec, style, gcolor, yscale=100.0 * factor)
    # Zero reference line on the S panel, drawn only when the data actually crosses zero.
    sy = [v for _, s in plotted if s.key.startswith("seebeck:") for v in s.y]
    sy = np.asarray(sy, float)
    sy = sy[np.isfinite(sy)]
    if sy.size and float(sy.min()) < 0.0 < float(sy.max()):
        ax_s.axhline(0, color="black", lw=0.8, gid="refline")
    # No y-formatter override here: all three panels land O(1)-O(100) after the rho engineering
    # prefix, so matplotlib's default ticks are right. (The former ticklabel_format loop was
    # inert anyway — _finish's set_yscale reinstalls the scale's default formatter.)
    _finish(ax_k, kind, spec, style, "", "κ (W K⁻¹ m⁻¹)", draw_legend=False)
    _finish(ax_s, kind, spec, style, "", "S (µV/K)", draw_legend=False)
    _finish(ax_r, kind, spec, style, "Temperature (K)", f"ρ ({rho_unit})", draw_legend=False)
    for ax in (ax_k, ax_s, ax_r):
        _tto_expand_ylim_for_bands(ax, spec, style)
    # #6: the κ peak sat a marker-radius under the frame. Top panel only — the lower panels'
    # top edges are SHARED boundaries whose ticks are trimmed below, not free frame edges.
    if spec.ymax is None and ax_k not in blank and ax_k.get_yscale() == "linear":
        _ensure_top_headroom(ax_k)
    for ax in blank:                    # after _finish: set_yscale reinstalls the locator
        _tto_blank_yaxis(ax)
    # Abutting panels, part 2: drop the y ticks that sit against a SHARED edge (top panel:
    # bottom edge only; middle: both; bottom panel: top edge only).
    for ax, edges in ((ax_k, (True, False)), (ax_s, (True, True)), (ax_r, (False, True))):
        if ax not in blank:
            _tto_trim_edge_ticks(ax, *edges)
    label_sz = style.label_size if style.label_size is not None else style.font_pt
    fam = {"fontfamily": style.font_family} if style.font_family else {}
    for tag, ax in zip(_TTO_PANEL_TAGS, (ax_k, ax_s, ax_r)):
        ax.text(0.012, 0.94, tag, transform=ax.transAxes, va="top", ha="left",
                fontsize=label_sz, **fam)
    _fit_ylabels_to_axes(fig)           # 3 panels in one figure height -> labels must be capped
    _fit_tto_notes(fig)                 # empty-panel notes must not run over their ylabels
    _tto_legend(ax_k, handles, spec, style)
    return fig


# ---- dispatch ----
_RENDERERS = {
    "inverse_chi": render_inverse_chi,
    "vsm_moment_t": render_vsm_moment_t,
    "vsm_chi_t": render_vsm_chi_t,
    "vsm_chi_t_product": render_vsm_chi_t_product,
    "vsm_mh": render_vsm_mh,
    "cp_over_t": render_cp_over_t,
    "cp_vs_t": render_cp_vs_t,
    "hc_entropy_vs_t": render_hc_entropy_vs_t,
    "hc_full_cp_t": render_hc_full_cp_t,
    "hc_c_over_t_linear": render_hc_c_over_t_linear,
    "hc_gamma_vs_field": render_hc_gamma_vs_field,
    "hc_thetaD_vs_field": render_hc_thetaD_vs_field,
    "hc_A_vs_field": render_hc_A_vs_field,
    "hc_T0_vs_field": render_hc_T0_vs_field,
    "hc_lowt_multifield": render_hc_lowt_multifield,
    "hc_delta_vs_field": render_hc_delta_vs_field,
    "hc_f_vs_field": render_hc_f_vs_field,
    "hc_alphaN_vs_field": render_hc_alphaN_vs_field,
    "hc_schottky_multifield": render_hc_schottky_multifield,
    "hc_tc_vs_field": render_hc_tc_vs_field,
    "hc_transition_multifield": render_hc_transition_multifield,
    "hc_transition_signal": render_hc_transition_signal,
    "resistivity_rho_t": render_resistivity,
    "resistivity_mr": render_resistivity_mr,
    "resistivity_mr_pct": render_resistivity_mr_pct,
    "resistivity_mr_pct_t": render_resistivity_mr_pct_t,
    "resistivity_kohler": render_resistivity_kohler,
    "resistivity_arrhenius": render_resistivity_arrhenius,
    "resistivity_rho_t2": render_resistivity_rho_t2,
    "hall_rh_t": render_hall,
    "hall_mobility_t": render_hall_mobility_t,
    "hall_n_t": render_hall_n_t,
    "hall_r2_t": render_hall_r2_t,
    "hall_rxy_vs_B": render_hall_rxy_vs_b,
    "hall_asym_vs_B": render_hall_asym_vs_b,
    "hall_raw_vs_asym": render_hall_raw_vs_asym,
    "hall_two_panel": render_hall_two_panel,
    "hall_rh_n_twin": render_hall_rh_n_twin,
    "hall_ahe_loop": render_hall_ahe_loop,
    "hall_ahe_t": render_hall_ahe_t,
    "hall_ahe_hc_t": render_hall_ahe_hc_t,
    "hall_tdep_RH_T": render_hall_tdep_rh_t,
    "hall_tdep_n_T": render_hall_tdep_n_t,
    "hall_tdep_mobility_T": render_hall_tdep_mobility_t,
    "hall_tdep_asym_vs_B": render_hall_tdep_asym_vs_b,
    "hall_tdep_interp_RT": render_hall_tdep_interp_rt,
    "hall_tdep_stages": render_hall_tdep_stages,
    "hall_tdep_J_T": render_hall_tdep_j_t,
    "hall_tdep_summary": render_hall_tdep_summary,
    "hall_tdep_rh_n_twin": render_hall_tdep_rh_n_twin,
    "acms_chi_t": render_acms_chi_t,
    "acms_chi_prime_t": render_acms_chi_prime_t,
    "acms_chi_dprime_t": render_acms_chi_dprime_t,
    "acms_mdc_t": render_acms_mdc_t,
    "tto_summary_t": render_tto_summary_t,
    "tto_kappa_t": render_tto_kappa_t,
    "tto_seebeck_t": render_tto_seebeck_t,
    "tto_zt_t": render_tto_zt_t,
    "tto_wf_t": render_tto_wf_t,
    "tto_lorenz_t": render_tto_lorenz_t,
}
_DEFAULT_KIND = {"vsm": "inverse_chi", "heatcapacity": "cp_over_t",
                 "resistivity": "resistivity_rho_t", "hall": "hall_rh_t",
                 "hall_tdep": "hall_tdep_RH_T", "acms": "acms_chi_t",
                 "tto": "tto_summary_t"}

def default_kind_for(probe):
    return _DEFAULT_KIND.get(probe, "inverse_chi")

def render_kind(results, kind_key, spec=None, style=None, overlay=None):
    """Render one kind. Canvas mode (default): style.width_mm x height_mm. Panel mode (a size
    preset, or size_mode="panel"): every main panel is the preset's P and the canvas is derived
    (plotting/sizing.py); an explicit spec.width_mm/height_mm keeps canvas mode."""
    if kind_key not in _RENDERERS:
        raise KeyError(f"unknown plot kind: {kind_key}")
    from cryosweep_core.plotting import sizing
    from cryosweep_core.plotting.stylepreset import project_spec, resolve_style_preset
    style = resolve_style_preset(style)                   # D1: "default" -> unchanged
    spec = project_spec(kind_key, spec, style)            # D1: the MR/Kohler field grid
    from cryosweep_core.plotting.mrmodel import resolved_spec
    # consolidation D1: the MR knobs resolved ONCE here (before the split, whose sides then
    # re-resolve idempotently); an invalid cell raises MRDeclined (a ValueError: plot null +
    # the reason in warnings). Compare mode (overlay) ignores the display, so it never declines.
    spec = resolved_spec(spec, kind_key, decline=overlay is None)
    if (kind_key == "resistivity_rho_t2" and overlay is None and spec is not None
            and spec.fit_inset and not _FIT_INSET_PASS.get()):
        return _fit_inset_or_off(results, kind_key, spec, style)
    if spec is not None and spec.split_t_K is not None and overlay is None:
        from cryosweep_core.plotting.split import SPLIT_KINDS, render_split
        if kind_key in SPLIT_KINDS:                       # D2: two panels split at T
            return render_split(render_kind, results, kind_key, spec, style)
    st = style if style is not None else GlobalStyle()
    if sizing.is_panel_mode(st) and not (spec is not None and (spec.width_mm is not None
                                                               or spec.height_mm is not None)):
        return sizing.render_panel_mode(_render_kind_canvas, results, kind_key, spec, st, overlay)
    if sizing.is_panel_mode(st):
        st = sizing.resolve_style(st)               # the preset's font, at the spec's canvas
    return _render_kind_canvas(results, kind_key, spec, st if style is not None else None,
                               overlay)


_FIT_INSET_PASS = contextvars.ContextVar("cryosweep_fit_inset_pass", default=False)


def _saved_axes_height(fig):
    """The main axes' height (px) on the figure as saved (a PNG save realizes the final
    layout at the figure's dpi)."""
    import io as _io
    fig.savefig(_io.BytesIO(), format="png")
    return fig.axes[0].get_window_extent(fig.canvas.get_renderer()).height


def _fit_inset_or_off(results, kind_key, spec, style):
    """P4 (verify D2): rho(T^2) with fit_inset on. The inset drawn, or not drawn for a fit
    reason (declined / absent / line off: nothing else on the figure changes): that render.
    Left out for size: the on-figure note stays only while the plot keeps LEGEND_BELOW_KEEP_H
    of the height it has with fit_inset off, measured on the saved figures; otherwise the
    figure IS the fit_inset-off render (byte-identical) and a warning alone says the inset was
    omitted. Either way a "fit_inset: inset omitted (...)" warning reaches warnings[]."""
    import warnings
    tok = _FIT_INSET_PASS.set(True)
    try:
        with warnings.catch_warnings(record=True) as rec_on:
            warnings.simplefilter("always")
            fig_on = render_kind(results, kind_key, spec, style)
        state = getattr(fig_on, "_cryosweep_fit_inset", None)
        if state != "small":
            _rewarn(rec_on)
            return fig_on
        reason = getattr(fig_on, "_cryosweep_fit_inset_reason", "no room")
        off_spec = spec.model_copy(update={"fit_inset": False})
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            probe = render_kind(results, kind_key, off_spec, style)
            h_off = _saved_axes_height(probe)
            h_on = _saved_axes_height(fig_on)
        if h_on >= LEGEND_BELOW_KEEP_H * h_off:
            _rewarn(rec_on)
            warnings.warn(f"fit_inset: inset omitted ({reason})", stacklevel=3)
            return fig_on

        with warnings.catch_warnings(record=True) as rec_off:
            warnings.simplefilter("always")
            fig_off = render_kind(results, kind_key, off_spec, style)
        _rewarn(rec_off)
        warnings.warn(f"fit_inset: inset omitted ({reason}); the plot has no room for the "
                      "note either", stacklevel=3)
        return fig_off
    finally:
        _FIT_INSET_PASS.reset(tok)


def _rewarn(records):
    import warnings
    for w in records:
        warnings.warn(str(w.message), w.category, stacklevel=4)


def _render_kind_canvas(results, kind_key, spec=None, style=None, overlay=None):
    fn = _RENDERERS.get(kind_key)
    from cryosweep_core.plotting.catalog import style_role_for
    from cryosweep_core.plotting.roles import (UNIFORM_ROLE_KINDS, apply_marker_fill,
                                               apply_style_roles, declared_role,
                                               uniform_field_role)
    loop_clause = None
    if kind_key in _MR_LOOP_KINDS and spec is not None and (
            spec.mr_loops_T is not None or spec.mr_exclude_loops is not None):
        results, loop_clause = _mr_loop_filter(results, spec)      # R15
    from cryosweep_core.plotting.split import extra_loop_clause, _join
    if extra_loop_clause.get() is not None:                        # D2: a split side's note
        loop_clause = _join(loop_clause, extra_loop_clause.get())
    tok = declared_role.set(style_role_for(kind_key))     # declared > inference > hint (O6i G2)
    utok = uniform_field_role.set(kind_key in UNIFORM_ROLE_KINDS)    # R9 round 6
    try:
        fig = fn(results, spec, style, overlay)
        if loop_clause:
            _add_loop_clause(fig, loop_clause, style if style is not None else GlobalStyle())
        _apply_field_grid(fig, spec, style)               # R11 (idempotent; _finish ran it)
        _subscript_axis_labels(fig)                       # R9 round 7: R_asym -> R$_asym$
        apply_style_roles(fig, style if style is not None else GlobalStyle(), spec)
        apply_marker_fill(fig, style)                     # None = role/renderer fill (O6i G3)
        _apply_sweep_direction(fig)                       # after the roles: they set markers
        if (spec is not None and getattr(spec, "loop_lines_only", False)
                and kind_key in _MR_LINES_ONLY_KINDS):
            _acted.mark("spec.loop_lines_only")
            _apply_loop_lines_only(fig)                   # R16
        _apply_thin(fig, spec)                            # figure request 4a: before the fit pass,
        from cryosweep_core.plotting.fitcolor import apply_fit_color   # which reads markers
        apply_fit_color(fig, style if style is not None else GlobalStyle())   # figure request 1a
    finally:
        declared_role.reset(tok)
        uniform_field_role.reset(utok)
    _install_caption(fig, style if style is not None else GlobalStyle())   # T1 / L4
    if spec is not None and spec.title and (
            any(spec.title in a.get_title() for a in fig.axes)
            or (getattr(fig, "_suptitle", None) is not None
                and spec.title in fig._suptitle.get_text())):
        _acted.mark("spec.title")                         # D4: the title is on the figure
    # Last, because the requirement is measured in PIXELS and the canvas is still moving
    # until here: `_finish` grows the figure to fit an outside legend (`set_size_inches`),
    # which changes the axes box after every earlier hook. Measured at robust-view time on a
    # 60x45 mm canvas the axes read 337 px against a final 267 px -- enough to under-provide
    # and leave the glyph clipped.
    _apply_tick_fonts(fig, style if style is not None else GlobalStyle())   # figure request 5
    _readable_linear_axes(fig)            # F4: near-constant floor + no additive offset
    for ax in fig.axes:
        if ax.get_yscale() == "linear":
            _widen_margin_for_glyphs(ax, spec if spec is not None else PlotSpec())
    # the label passes above moved the decorations: fit outside legends to the final layout,
    # P3: the '±1σ' entry is judged again on the final geometry (before the outside refit,
    # which then fits the entry's final text)
    _sigma_bar_label(fig)
    if any(c.get_label() in SIGMA_BAR_LADDER[:-1] for a in fig.axes for c in a.collections
           if c.get_gid() == SIGMA_BAR_GID):
        _look(fig, "SB1")
    fig._cryosweep_legend_final = True
    _refit_outside_legends(fig)
    _key_pointer(fig, style if style is not None else GlobalStyle())     # S7
    # stage C: a fit block the final layout left on data/fit ink (a legend that narrowed the
    # plot after the block was placed) is placed again -- a clear corner, else below the axes,
    # never on the data. A block that is clear is not touched.
    for t, (v, bl) in list(getattr(fig, "_cryosweep_ann_fits", [])):
        if (t.axes is not None and t.get_visible() and not getattr(t, "_cryosweep_below", False)
                and _realize_layout(fig) is not None and _ann_on_ink(t)):
            _layout_annotation(t, v, below=bl)
            _look(fig, "fallback")
    _thin_colliding_ticks(fig)            # figure requests: after the layout, before the resize hook
    if getattr(fig, "_cryosweep_cbar", None) is not None and getattr(fig, "_cryosweep_t4_cbar", False):
        # T4: a colour bar that replaced a legend that did not fit settles its tick labels
        # on the first draw; settle it here, so the first draw is the final one
        fig.draw_without_rendering()
    # Last of all: the figure's final render geometry is what a resize refits FROM.
    _install_resize_fit(fig)
    for ax in fig.axes:                       # T4: a legend left out in the FINAL layout
        leg = ax.get_legend()
        if leg is not None and getattr(leg, "_cryosweep_omitted", None) and not leg.get_visible():
            import warnings
            _look(fig, "T4")
            warnings.warn(f"legend: {leg._cryosweep_omitted} series do not fit beside the "
                          "plot; no legend drawn (the series are listed in the CSV)",
                          stacklevel=2)
    if style is not None and style.colormap in ("viridis", "viridis_r"):
        _look(fig, "V1C")                     # a user's viridis: without its pale end
    cap = figure_caption(fig)
    if cap is not None and isinstance(cap, _FigCaption):     # W2: wrapped in the final layout
        try:
            if cap._choose(fig.canvas.get_renderer(), max_lines=cap._layout_lines or 2)[2] == 2:
                _look(fig, "W2")
        except Exception:                     # noqa: BLE001 (a look tag never fails a render)
            pass
    import os
    log = os.environ.get("CRYOSWEEP_LOOK_LOG")
    if log:                                   # tools/compare_tips.py: the declared changes
        import json as _json
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(_json.dumps({"kind": kind_key,
                                  "looks": sorted(getattr(fig, "_cryosweep_looks", ()))}) + "\n")
    return fig


#: R15: the kinds PlotSpec.mr_loops_T / mr_exclude_loops filter (field loops, MR(T), Kohler)
_MR_LOOP_KINDS = ("resistivity_mr", "resistivity_mr_pct", "resistivity_mr_pct_t",
                  "resistivity_kohler")
#: R16: the loop kinds PlotSpec.loop_lines_only draws as lines without markers
_MR_LINES_ONLY_KINDS = ("resistivity_mr", "resistivity_mr_pct", "resistivity_kohler")


def _mr_loop_filter(results, spec):
    """R15: the results with the loops PlotSpec.mr_loops_T / mr_exclude_loops leave out
    removed from each bridge's rho_h_curves (copies; the results are untouched), and the note
    clause naming them (variants, longest first), or None when nothing was asked. A loop's
    index is its 0-based position in its bridge's rho_h_curves (the JSON order). The loops
    left out are also named in a "MR display: loop filter" warning."""
    import warnings
    rng = spec.mr_loops_T
    excl = set(int(i) for i in (spec.mr_exclude_loops or ()))
    if rng is not None:
        _acted.mark("spec.mr_loops_T")
    if spec.mr_exclude_loops is not None:
        _acted.mark("spec.mr_exclude_loops")
    out, by_index, by_range = [], {}, {}
    for r in _as_list(results):
        d = r.get("data", {}) if isinstance(r, dict) else (getattr(r, "data", None) or {})
        nd = dict(d)
        nb = []
        for b in d.get("bridges", []) or []:
            b2 = dict(b)
            keep = []
            for i, c in enumerate(b.get("rho_h_curves", []) or []):
                t = c.get("held_temp_k")
                if i in excl:
                    by_index.setdefault(i, t)
                    continue
                if rng is not None and (t is None or not (rng[0] <= t <= rng[1])):
                    by_range.setdefault((i, t), None)
                    continue
                keep.append(c)
            b2["rho_h_curves"] = keep
            nb.append(b2)
        nd["bridges"] = nb
        out.append({**r, "data": nd} if isinstance(r, dict)
                   else r.model_copy(update={"data": nd}))

    def _t(t):
        return "?" if t is None else f"{t:g} K"
    full, short, msg = [], [], []
    missing = sorted(excl - set(by_index))
    if rng is not None:
        n = len(by_range)
        full.append(f"loops {rng[0]:g}–{rng[1]:g} K only" + (f" ({n} left out)" if n else ""))
        short.append(f"{rng[0]:g}–{rng[1]:g} K")
        left = sorted(by_range, key=lambda k: k[0])
        msg.append(f"held T {rng[0]:g}..{rng[1]:g} K: "
                   + ("left out " + ", ".join(f"#{i} ({_t(t)})" for i, t in left)
                      if left else "nothing left out"))
    if by_index:
        items = sorted(by_index.items())
        full.append("excluded " + ", ".join(f"#{i} ({_t(t)})" for i, t in items))
        short.append("excl. " + ", ".join(f"#{i}" for i, _ in items))
        msg.append("excluded " + ", ".join(f"#{i} ({_t(t)})" for i, t in items))
    if missing:
        full.append("no loop " + ", ".join(f"#{i}" for i in missing))
        msg.append("no loop at index " + ", ".join(f"#{i}" for i in missing))
    if not full:
        return out, None
    warnings.warn("MR display: loop filter: " + "; ".join(msg), stacklevel=3)
    return out, ("; ".join(full), "; ".join(short), "loops filtered")


def _add_loop_clause(fig, clause, style):
    """R15 / D2: the loop-filter (or split empty-side) clause of the figure caption (T1:
    below the figure, mandatory: its shortest form is never dropped)."""
    _caption_clauses(fig, [(_CAP_FILTER, list(clause), True)])

_TICK_GAP_PT = 2.0      # adjacent tick labels must be at least this far apart


_SUBSCRIPT_RE = None


def _subscript_label(text: str) -> str:
    r"""'R_asym (Ω)' -> 'R$_\mathrm{asym}$ (Ω)': a symbol followed by _word is drawn as a
    subscript (mathtext) instead of a literal underscore. Text already in mathtext ('H$_{max}$')
    and labels without an underscore are unchanged. Display only: JSON/CSV names keep '_'."""
    global _SUBSCRIPT_RE
    if "_" not in text:
        return text
    if _SUBSCRIPT_RE is None:
        import re
        _SUBSCRIPT_RE = re.compile(r"(?<![\$_])([A-Za-zρμχσκθ])_([A-Za-z0-9]+)")
    return _SUBSCRIPT_RE.sub(lambda m: m.group(1) + r"$_\mathrm{" + m.group(2) + "}$", text)


def _subscript_axis_labels(fig):
    """Every axis label of a rendered figure (host, twins, panels, insets) through
    `_subscript_label`; the label keeps its font, size and colour."""
    for a in fig.axes:
        for lab in (a.xaxis.label, a.yaxis.label):
            t = lab.get_text()
            new = _subscript_label(t)
            if new != t:
                lab.set_text(new)


def _thin_colliding_ticks(fig):
    """On every data axes (host, twin, panel; not insets or colourbars), wrap a linear
    MaxNLocator-family major locator in `_FitTicks`, which drops to fewer ticks whenever the
    labels would run together AT THE SIZE BEING DRAWN -- the render size, a GUI card, an
    export (figure requests: paper-1col MR(H) printed "-40000-20000"; a 240 px card did the same). A
    FixedLocator is a renderer's deliberate choice and log axes are left alone. Where the
    labels already clear, the ticks are the locator's own, so such figures are unchanged."""
    for ax in fig.axes:
        if ax.get_label() in ("inset", "<colorbar>") or not ax.get_visible():
            continue
        for axis in (ax.xaxis, ax.yaxis):
            loc = axis.get_major_locator()
            if (isinstance(loc, MaxNLocator) and not isinstance(loc, _FitTicks)
                    and axis.get_scale() == "linear"):
                axis.set_major_locator(_FitTicks(loc))


_MEASURE_RENDERERS: dict = {}


def _measure_renderer(dpi):
    """An Agg renderer at `dpi` for text widths -- also while a vector backend saves."""
    r = _MEASURE_RENDERERS.get(dpi)
    if r is None:
        from matplotlib.backends.backend_agg import RendererAgg
        r = _MEASURE_RENDERERS[dpi] = RendererAgg(1, 1, dpi)
    return r


class _FitTicks(MaxNLocator):
    """A MaxNLocator that thins itself: the base ticks if their labels clear each other by
    _TICK_GAP_PT along the axis, else the base with fewer bins, down to one tick. Measured
    from the formatted labels and the axis' current pixel length, so it is right at every
    draw size and every redraw gives the same ticks."""

    def __init__(self, base):
        # a MaxNLocator with the base's own parameters (isinstance and _nbins still read as
        # the renderer set them); `base` is kept to derive thinner trials from
        import copy
        self.__dict__.update(copy.copy(base.__dict__))
        self.base = copy.copy(base)

    def set_axis(self, axis):
        super().set_axis(axis)
        self.base.set_axis(axis)

    def __call__(self):
        vmin, vmax = self.axis.get_view_interval()
        return self.tick_values(vmin, vmax)

    def _clear(self, locs):
        axis = self.axis
        ax = axis.axes
        lo, hi = sorted(axis.get_view_interval())
        vis = [v for v in locs if lo <= v <= hi]
        if len(vis) < 2:
            return True
        fig = ax.get_figure(root=True) if hasattr(ax, "get_figure") else ax.figure
        try:
            labels = axis.get_major_formatter().format_ticks(vis)
        except Exception:
            return True
        tick = axis.majorTicks[0] if axis.majorTicks else None
        if tick is None:
            return True
        prop = tick.label1.get_fontproperties()
        rend = _measure_renderer(fig.dpi)
        is_x = axis.axis_name == "x"
        if is_x:
            pos = [ax.transData.transform((v, 0.0))[0] for v in vis]
        else:
            pos = [ax.transData.transform((0.0, v))[1] for v in vis]
        ext = []
        for t in labels:
            w, h, _d = rend.get_text_width_height_descent(t, prop, ismath=("$" in t))
            ext.append(w if is_x else h)
        gap = _TICK_GAP_PT * fig.dpi / 72.0
        order = sorted(range(len(pos)), key=lambda i: pos[i])
        for i, j in zip(order, order[1:]):
            if abs(pos[j] - pos[i]) < (ext[i] + ext[j]) / 2.0 + gap:
                return False
        return True

    def tick_values(self, vmin, vmax):
        locs = self.base.tick_values(vmin, vmax)
        try:
            if self._clear(locs):
                return locs
            import copy
            n = len(locs)
            tries = [{"nbins": k} for k in range(max(n - 2, 1), 0, -1)]
            tries.append({"nbins": 1, "min_n_ticks": 1})
            for kw in tries:
                trial = copy.copy(self.base)
                trial.set_params(**kw)
                cand = trial.tick_values(vmin, vmax)
                if self._clear(cand):
                    return cand
            return cand
        except Exception:
            return locs



def render_for(result, spec=None, style=None):
    if isinstance(result, list):
        raise TypeError("render_for takes a single Result; use render_kind for a list of results")
    probe = (result.data or {}).get("probe")
    return render_kind(result, default_kind_for(probe), spec, style)
