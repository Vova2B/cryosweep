"""Named style presets (D1, 2026-11-22): GlobalStyle.style_preset.

"default" is today's look and resolves to the style unchanged (byte-identical renders).
"project" is the owner's project look:
  - Okabe-Ito categorical colours (colour-blind safe, no yellow) with a legend when a panel has
    PROJECT_ORDERED_MIN - 1 = 7 or fewer temperature/field curves; viridis + one colour bar above
    that (render._draw_legend / _ordered_colour_map read project_ordered_min);
  - no minor ticks; open markers: 4 pt with edge 0.7 on field sweeps (loop + sparse roles, joined
    by a 0.8 line), 5 pt with edge 0.8 on temperature dependences (tdep role, 2 K bins);
  - thin lines (line_width 0.8); the field in tesla;
  - the symmetric field grid 1:0.1, 2:0.25, 14:0.5 (T) on the MR field loops and the Kohler plot
    (PROJECT_GRID_KINDS; project_spec puts it on the PlotSpec). Not on vsm_mh or the Hall
    loops: the owner's grid decision names MR and Kohler (M(H) with a grid is untested);
  - legend labels of a temperature family in whole kelvin, sorted by T, when every neighbour is
    1 K or more apart (otherwise one decimal) -- render._project_temperature_legend.
The font stays as set (font_family None = matplotlib's default); the project's serif is an
opt-in: "font_family": "Times New Roman" in the style file.

Resolution (render.render_kind): a GlobalStyle field still at its default takes the preset's
value; a field the user changed keeps the user's value. Display only.
"""
from __future__ import annotations

#: Okabe & Ito (2008) colour-blind-safe categorical palette without its yellow (#F0E442),
#: which does not read on white.
OKABE_ITO = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7"]

#: Ordered (temperature/field) families with at least this many members get viridis + a colour
#: bar under the project preset; fewer keep the categorical palette and a legend.
PROJECT_ORDERED_MIN = len(OKABE_ITO) + 1

#: The project's field grid, [[bmax_T, step_T], ...] (plotting/fieldgrid.py).
PROJECT_FIELD_GRID = [(1.0, 0.1), (2.0, 0.25), (14.0, 0.5)]
#: The kinds that get PROJECT_FIELD_GRID by default under the project preset.
PROJECT_GRID_KINDS = ("resistivity_mr", "resistivity_mr_pct", "resistivity_kohler")

STYLE_PRESET_NAMES = ("default", "project")


def _project_values():
    from cryosweep_core.plotting.spec import RoleStyle
    sweep = dict(marker_fill="open", markers=True, marker_size=4.0, line=True,
                 line_width=0.8, edge_width=0.7)
    return {
        "palette": list(OKABE_ITO),
        "minor_ticks": False,
        "line_width": 0.8,
        "field_unit": "T",
        "tdep": RoleStyle(marker_fill="open", marker_size=5.0, line=False, bin_k=2.0,
                          edge_width=0.8),
        "loop": RoleStyle(**sweep),
        "sparse": RoleStyle(**sweep),
    }


def _default_of(name):
    from cryosweep_core.plotting.spec import GlobalStyle
    f = GlobalStyle.model_fields[name]
    return f.default_factory() if f.default_factory is not None else f.default


def is_project(style) -> bool:
    return getattr(style, "style_preset", "default") == "project"


def project_ordered_min(style):
    """The ordered-family threshold under the project preset, else None (the renderer's)."""
    return PROJECT_ORDERED_MIN if is_project(style) else None


def resolve_style_preset(style):
    """The style with its preset's values filled in where a field is still at its default.
    "default" (or None) returns `style` itself, unchanged."""
    if style is None or not is_project(style):
        return style
    upd = {k: v for k, v in _project_values().items() if getattr(style, k) == _default_of(k)}
    return style.model_copy(update=upd) if upd else style


def project_spec(kind_key, spec, style):
    """The PlotSpec with the project field grid on a PROJECT_GRID_KINDS kind, when neither the
    spec nor the style set a grid. Anything else returns `spec` itself."""
    if (not is_project(style) or kind_key not in PROJECT_GRID_KINDS
            or getattr(style, "field_grid", None) is not None
            or (spec is not None and spec.field_grid is not None)):
        return spec
    from cryosweep_core.plotting.spec import PlotSpec
    return (spec or PlotSpec()).model_copy(
        update={"field_grid": [tuple(g) for g in PROJECT_FIELD_GRID]})
