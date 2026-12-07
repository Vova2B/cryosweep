"""D2 (2026-11-22): PlotSpec.split_t_K -- one figure, two side-by-side panels.

Panel (a) draws the field loops with held T <= T_split, panel (b) those with held T > T_split,
on the MR loop kinds and the Kohler plot (SPLIT_KINDS). The R15 loop filter (mr_loops_T /
mr_exclude_loops) runs first, on every loop, then the split. Each side is rendered as an ordinary
figure through render_kind (so it has its own legend, y scale, notes, and is sized by the same
canvas / panel-mode rules), and the two are composed into one canvas: their widths add, the
heights take the taller, top-aligned. Canvas mode: each side is width_mm x height_mm (the default
90 x 70 mm gives 180 x 70 mm, the 2-panel width). Panel mode (size presets): each side is sized to
the preset's panel box P, so the pair is about two one-column figures wide (~170 mm at
paper-1col): a two-column figure, never two overlapping panels.

An empty side is declined: the other side is drawn alone as an ordinary one-panel figure with a
note above the frame and a warning, never an empty axes. Nothing on either side: NothingToPlot.

The composition draws each side figure, its layout frozen, into the composite's renderer with
its canvas origin moved -- vector output stays vector (PDF/SVG). The composite carries
`_cryosweep_split` (the panels, their held temperatures and boxes), `_cryosweep_split_children`
(the side figures) and `_cryosweep_canvas_mm` (its export size). Display only.
"""
from __future__ import annotations

import contextvars
import math
import warnings

import matplotlib
import numpy as np
import matplotlib.artist
import matplotlib.cbook
import matplotlib.transforms
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

SPLIT_KINDS = ("resistivity_mr", "resistivity_mr_pct", "resistivity_kohler")
_MM = 25.4

#: A note clause (variants, longest first) that _render_kind_canvas adds above the first axes
#: of the side it renders (the user's loop-filter clause, or the empty-side note).
extra_loop_clause: contextvars.ContextVar = contextvars.ContextVar("split_clause", default=None)


def _data(r):
    return r.get("data", {}) if isinstance(r, dict) else (getattr(r, "data", None) or {})


def _partition(results, t_split):
    """(low results, high results, low temps, high temps, n without a held T)."""
    lo_out, hi_out, lo_t, hi_t, none = [], [], [], [], 0
    for r in results:
        d = _data(r)
        lo_b, hi_b = [], []
        for b in d.get("bridges", []) or []:
            lo_c, hi_c = [], []
            for c in b.get("rho_h_curves", []) or []:
                t = c.get("held_temp_k")
                if t is None or not math.isfinite(float(t)):
                    none += 1
                elif float(t) <= t_split:
                    lo_c.append(c); lo_t.append(float(t))
                else:
                    hi_c.append(c); hi_t.append(float(t))
            lo_b.append({**b, "rho_h_curves": lo_c})
            hi_b.append({**b, "rho_h_curves": hi_c})
        for out, nb in ((lo_out, lo_b), (hi_out, hi_b)):
            nd = {**d, "bridges": nb}
            out.append({**r, "data": nd} if isinstance(r, dict)
                       else r.model_copy(update={"data": nd}))
    return lo_out, hi_out, lo_t, hi_t, none


def _join(clause, extra):
    """Two note clauses (variant tuples) as one, longest first."""
    if clause is None:
        return extra
    if extra is None:
        return clause
    return (f"{clause[0]} · {extra[0]}", f"{clause[-1]} · {extra[-1]}", extra[-1])


def _side_size_mm(fig, spec, style):
    c = getattr(fig, "_cryosweep_canvas_mm", None)
    if c is not None:
        return float(c[0]), float(c[1])
    w = spec.width_mm if spec.width_mm is not None else style.width_mm
    h = spec.height_mm if spec.height_mm is not None else style.height_mm
    return float(w), float(h)


class _ChildFigures(matplotlib.artist.Artist):
    """Draws frozen side figures into the composite's renderer, each with its canvas origin
    at its own (x0, y0) inches."""

    def __init__(self, children):
        super().__init__()
        self._children = children          # [(fig, x0_in, y0_in, w_in, h_in)]

    def get_window_extent(self, renderer=None):
        return self.get_figure(root=True).bbox

    def draw(self, renderer):
        root = self.get_figure(root=True)
        for child, x0, y0, w, h in self._children:
            dpi0 = child.dpi
            cbs = child._canvas_callbacks          # no draw_event hooks while composed
            child._canvas_callbacks = matplotlib.cbook.CallbackRegistry()
            try:
                if child.dpi != root.dpi:
                    child.dpi = root.dpi
                child.bbox_inches.set_points(np.array([[x0, y0], [x0 + w, y0 + h]]))
                child.draw(renderer)
            finally:
                child.bbox_inches.set_points(np.array([[0.0, 0.0], [w, h]]))
                if child.dpi != dpi0:
                    child.dpi = dpi0
                child._canvas_callbacks = cbs
        self.stale = False


def _compose(sides, style):
    """One Figure drawing the side figures left to right, top-aligned."""
    W = sum(s["w_mm"] for s in sides)
    H = max(s["h_mm"] for s in sides)
    comp = Figure(figsize=(W / _MM, H / _MM), dpi=style.dpi)
    FigureCanvasAgg(comp)
    kids, x = [], 0.0
    for s in sides:
        f = s["fig"]
        w_in, h_in = s["w_mm"] / _MM, s["h_mm"] / _MM
        f.set_size_inches(w_in, h_in)
        f.canvas.draw()                          # settle the layout at the export size ...
        f.set_layout_engine("none")              # ... and freeze it (no resize refits)
        s["x0_mm"] = x
        kids.append((f, x / _MM, (H - s["h_mm"]) / _MM, w_in, h_in))
        x += s["w_mm"]
    comp.add_artist(_ChildFigures(kids))
    comp._cryosweep_canvas_mm = (W, H)
    return comp


def render_split(render_kind, results, kind_key, spec, style):
    """The D2 split figure (module docstring). `render_kind` renders one side."""
    from cryosweep_core.plotting.render import NothingToPlot, _as_list, _mr_loop_filter
    from cryosweep_core.plotting.spec import GlobalStyle
    style = style if style is not None else GlobalStyle()
    T = float(spec.split_t_K)
    from cryosweep_core.plotting.acted import mark
    mark("spec.split_t_K")
    results = _as_list(results)
    clause = None
    if spec.mr_loops_T is not None or spec.mr_exclude_loops is not None:
        results, clause = _mr_loop_filter(results, spec)        # filter first (R15)
    lo, hi, lo_t, hi_t, none = _partition(results, T)
    side_spec = spec.model_copy(update={"split_t_K": None, "mr_loops_T": None,
                                        "mr_exclude_loops": None})
    if none:
        warnings.warn(f"split at {T:g} K: {none} loop(s) without a held temperature left "
                      "out", stacklevel=3)
    if not lo_t and not hi_t:
        raise NothingToPlot(f"no loops to split at {T:g} K for kind {kind_key}")
    if not lo_t or not hi_t:
        empty = "≤" if not lo_t else ">"
        note = (f"split at {T:g} K: no loops at T {empty} {T:g} K (one panel)",
                f"no loops {empty} {T:g} K", "split: one side empty")
        # Q5 (signed off): draw the other side alone AND warn (CLI warnings[], GUI card)
        warnings.warn(f"split at {T:g} K: no loops at T {empty} {T:g} K — drew one panel",
                      stacklevel=3)
        tok = extra_loop_clause.set(_join(clause, note))
        try:
            return render_kind(lo if lo_t else hi, kind_key, side_spec, style)
        finally:
            extra_loop_clause.reset(tok)
    sides = []
    for i, (res, temps, rel) in enumerate(((lo, lo_t, "≤"), (hi, hi_t, ">"))):
        lab = "(a)" if i == 0 else "(b)"
        title = f"{lab} T {rel} {T:g} K" + (f" · {spec.title}" if spec.title else "")
        sspec = side_spec.model_copy(update={"title": title})
        tok = extra_loop_clause.set(clause if i == 0 else None)
        try:
            fig = render_kind(res, kind_key, sspec, style)
        finally:
            extra_loop_clause.reset(tok)
        w, h = _side_size_mm(fig, sspec, style)
        sides.append({"fig": fig, "w_mm": w, "h_mm": h, "label": lab,
                      "held_T_K": sorted(temps), "range": f"T {rel} {T:g} K"})
    comp = _compose(sides, style)
    comp._cryosweep_split_children = [s["fig"] for s in sides]
    comp._cryosweep_split = {"t_split_K": T, "panels": [
        {k: s[k] for k in ("label", "range", "held_T_K", "x0_mm", "w_mm", "h_mm")}
        for s in sides]}
    notes, flags = [], []
    for s in sides:
        notes += list(getattr(s["fig"], "_cryosweep_size_notes", []) or [])
        flags += list(getattr(s["fig"], "_cryosweep_mr_flags", []) or [])
    comp._cryosweep_size_notes = notes
    if flags:
        comp._cryosweep_mr_flags = list(dict.fromkeys(flags))
    return comp
