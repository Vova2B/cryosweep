"""Figure sizing (figure request 5): size presets and the panel-first sizing mode.

Two modes (GlobalStyle.size_mode):
  - "canvas" (default): the canvas is width_mm x height_mm and the axes get what the decorations
    leave over -- today's behaviour, byte-identical.
  - "panel": every main data panel is P = panel_w_mm x panel_h_mm; the canvas is derived as
    grid x P + the measured decorations (labels, ticks, outside legends, twin axes), so it may
    GROW for a legend or a twin axis (owner decision 2026-11-20, panel mode only). A width cap
    (max_width_mm, the column width) holds: a row of panels that would not fit is stacked, and a
    single panel that still does not fit is narrowed, with a note.

A non-"custom" size_preset implies panel mode and fixes the font and P (paper/report: 9 pt,
66 x 50 mm). Code-only tables here; nothing in this module is persisted.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

_MM_PER_IN = 25.4


@dataclass(frozen=True)
class SizePreset:
    font_pt: float
    panel_w_mm: float
    panel_h_mm: float
    max_width_mm: float
    note: str = ""


#: Publisher numbers fetched 2026-11-20 (PLAN-FIGURE-SIZES.md section 2): APS/IOP/AIP one
#: column 8.5 cm, Elsevier 90 mm; AIP two columns 17 cm. The report cap assumes A4 with 25 mm
#: margins and the slide numbers are placeholders -- both UNCONFIRMED.
PRESETS: dict[str, SizePreset | None] = {
    "paper-1col": SizePreset(9.0, 66.0, 50.0, 85.0, "one journal column (APS/IOP/AIP 8.5 cm)"),
    "paper-2col": SizePreset(9.0, 66.0, 50.0, 170.0, "two columns (AIP 17 cm); single panels "
                             "keep the one-column size"),
    "report": SizePreset(9.0, 66.0, 50.0, 160.0, "A4 text width, 25 mm margins (UNCONFIRMED)"),
    "slide": SizePreset(16.0, 120.0, 80.0, 320.0, "half a 16:9 slide (UNCONFIRMED)"),
    "custom": None,
}
PRESET_NAMES = tuple(PRESETS)

#: Panel mode without a preset ("custom" + size_mode="panel"): P and no width cap.
DEFAULT_PANEL_MM = (66.0, 50.0)
#: AIP maximum figure height; a canvas taller than this gets a note, never a squeeze.
MAX_HEIGHT_MM = 211.0
#: A row of panels narrower than this share of P is stacked instead (plan section 3).
ROW_MIN_PANEL_FRAC = 0.85
#: Panel-mode convergence: every main panel within this fraction of P (the gate is 3 %).
PANEL_TOL = 0.01
_MAX_PASSES = 6

#: Per-kind expectations (PLAN-FIGURE-SIZES.md section 5): the panel grid and the canvas the
#: paper-1col / report / slide presets are expected to produce, in mm. Documentation and the
#: first trial canvas only -- the real canvas is measured.
KIND_SIZES: dict[str, dict] = {
    "resistivity_rho_t":   {"grid": (1, 1), "paper-1col": (85, 65), "report": (85, 65), "slide": (150, 105)},
    "resistivity_mr_pct":  {"grid": (1, 1), "paper-1col": (85, 65), "report": (85, 65), "slide": (150, 105)},
    "resistivity_mr_pct_t": {"grid": (1, 1), "paper-1col": (85, 65), "report": (85, 65), "slide": (150, 105)},
    "hall_asym_vs_B":      {"grid": (1, 1), "paper-1col": (85, 80), "report": (115, 65), "slide": (190, 105)},
    "hall_rh_t":           {"grid": (1, 1), "paper-1col": (85, 65), "report": (85, 65), "slide": (150, 105)},
    "hall_raw_vs_asym":    {"grid": (1, 1), "paper-1col": (85, 65), "report": (85, 65), "slide": (150, 105)},
    "vsm_chi_t":           {"grid": (1, 1), "paper-1col": (85, 70), "report": (102, 65), "slide": (170, 105)},
    "inverse_chi":         {"grid": (1, 1), "paper-1col": (85, 65), "report": (85, 65), "slide": (150, 105)},
    "vsm_mh":              {"grid": (1, 2), "paper-1col": (85, 125), "report": (165, 70), "slide": (300, 110),
                            "stack": ("paper-1col",)},
    "vsm_moment_t":        {"grid": (1, 1), "paper-1col": (85, 65), "report": (85, 65), "slide": (150, 105)},
    "cp_over_t":           {"grid": (1, 1), "paper-1col": (85, 65), "report": (85, 65), "slide": (150, 105)},
    "hc_full_cp_t":        {"grid": (1, 1), "paper-1col": (85, 75), "report": (85, 65), "slide": (150, 105)},
}


def is_panel_mode(style) -> bool:
    """A preset implies panel mode; "custom" follows size_mode."""
    preset = getattr(style, "size_preset", "custom") or "custom"
    return preset != "custom" or getattr(style, "size_mode", "canvas") == "panel"


def resolve_style(style):
    """Expand the preset into explicit numbers: a copy of `style` with font_pt, panel_w_mm,
    panel_h_mm, max_width_mm and size_mode filled in. Explicit panel_*/max_width_mm values win
    over the preset's; the preset's font wins over font_pt (it is what the preset means).
    "custom" in canvas mode returns the style unchanged."""
    preset = PRESETS.get(getattr(style, "size_preset", "custom") or "custom")
    if preset is None:
        if not is_panel_mode(style):
            return style
        upd = {"panel_w_mm": style.panel_w_mm or DEFAULT_PANEL_MM[0],
               "panel_h_mm": style.panel_h_mm or DEFAULT_PANEL_MM[1]}
        return style.model_copy(update=upd)
    return style.model_copy(update={
        "size_mode": "panel",
        "font_pt": preset.font_pt,
        "panel_w_mm": style.panel_w_mm or preset.panel_w_mm,
        "panel_h_mm": style.panel_h_mm or preset.panel_h_mm,
        "max_width_mm": style.max_width_mm or preset.max_width_mm,
    })


def multi_panel_layout(kind_key, style) -> str:
    """"row" or "stack" for a multi-panel kind. An explicit style.multi_panel wins; "auto" stacks
    where the preset's column is too narrow for a row (vsm_mh in paper-1col), else a row --
    which is today's layout, so canvas mode is unchanged."""
    mp = getattr(style, "multi_panel", "auto") or "auto"
    if mp != "auto":
        return mp
    if not is_panel_mode(style):
        return "row"
    preset = getattr(style, "size_preset", "custom") or "custom"
    return "stack" if preset in KIND_SIZES.get(kind_key, {}).get("stack", ()) else "row"


def panel_grid(kind_key, style, n) -> tuple[int, int]:
    """(rows, cols) for an n-panel figure."""
    if n <= 1:
        return 1, 1
    return (n, 1) if multi_panel_layout(kind_key, style) == "stack" else (1, n)


# ------------------------------------------------------------------ panel-mode rendering

def _main_panels(fig):
    """The figure's main data panels: gridded axes, not insets/colourbars, one per position
    (a twin shares its host's box)."""
    out, seen = [], []
    for a in fig.axes:
        if (a.get_label() in ("<colorbar>", "inset") or not a.get_visible()
                or a.get_subplotspec() is None):
            continue
        b = tuple(round(v, 4) for v in a.get_position().bounds)
        if b in seen:
            continue
        seen.append(b); out.append(a)
    return out


def panel_boxes_mm(fig):
    """[(w_mm, h_mm)] of every main panel, measured on the drawn figure."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    k = _MM_PER_IN / fig.dpi
    return [(bb.width * k, bb.height * k)
            for bb in (a.get_window_extent(rend) for a in _main_panels(fig))]


def _grid_of(fig):
    axes = _main_panels(fig)
    xs = {round(a.get_position().x0, 3) for a in axes}
    ys = {round(a.get_position().y0, 3) for a in axes}
    return max(len(ys), 1), max(len(xs), 1)


def _trial_canvas(kind_key, style, rows, cols):
    exp = KIND_SIZES.get(kind_key, {}).get(style.size_preset)
    if exp is not None and rows * cols == 1:
        return float(exp[0]), float(exp[1])
    k = style.font_pt / 9.0
    return cols * style.panel_w_mm + 19.0 * k, rows * style.panel_h_mm + 15.0 * k


def _close(fig):
    if fig is not None:
        import matplotlib.pyplot as plt
        plt.close(fig)


def _fit(render_canvas, results, kind_key, spec, st, pw, ph, cap):
    """Converge the canvas for one layout. Returns (fig, w, h, target_w, status): the figure
    and the canvas it was rendered at, the panel width aimed at (P.w, or less when the cap
    forced it), and "ok" | "narrow_row" (a row of panels would drop below ROW_MIN_PANEL_FRAC
    of P) | "unstable" (the panel jumps between two sizes: a legend that moves inside on the
    larger panel and outside on the smaller one has no fixed point)."""
    probe = render_canvas(results, kind_key, spec, st, None)
    rows, cols = _grid_of(probe)
    _close(probe)
    w, h = _trial_canvas(kind_key, st, rows, cols)
    target_w, fig, errs = pw, None, []
    for _pass in range(_MAX_PASSES):
        _close(fig)
        fig = render_canvas(results, kind_key, spec,
                            st.model_copy(update={"width_mm": w, "height_mm": h}), None)
        rw, rh = w, h
        rows, cols = _grid_of(fig)
        boxes = panel_boxes_mm(fig)
        if not boxes:
            break
        if all(abs(b[0] - target_w) <= PANEL_TOL * target_w and
               abs(b[1] - ph) <= PANEL_TOL * ph for b in boxes):
            return fig, rw, rh, target_w, "ok"
        mw = sum(b[0] for b in boxes) / len(boxes)
        mh = sum(b[1] for b in boxes) / len(boxes)
        errs.append(target_w - mw)
        if (len(errs) >= 3 and errs[-1] * errs[-2] < 0 and errs[-2] * errs[-3] < 0
                and abs(errs[-1]) > 0.5 * abs(errs[-3])):
            return fig, rw, rh, target_w, "unstable"
        w += cols * (target_w - mw)
        h += rows * (ph - mh)
        if cap is not None and w > cap + 0.05:
            target_w = max(target_w - (w - cap) / cols, 10.0)
            w = cap
            if cols > 1 and target_w < ROW_MIN_PANEL_FRAC * pw:
                return fig, rw, rh, target_w, "narrow_row"
    return fig, rw, rh, target_w, "ok"


def render_panel_mode(render_canvas, results, kind_key, spec, style, overlay=None):
    """Render `kind_key` so that every main panel measures P: render at a trial canvas,
    measure the panels, correct the canvas by the difference, re-render (decorations are
    absolute, so this converges in 1-3 passes). `render_canvas` is the canvas-mode renderer.
    The figure carries `_cryosweep_canvas_mm` (its export size) and `_cryosweep_size_notes`.
    Overlay (file comparison) figures are sized the same way."""
    rs = resolve_style(style)
    pw, ph = float(rs.panel_w_mm), float(rs.panel_h_mm)
    cap = rs.max_width_mm
    notes: list[str] = []

    def _rc(results_, kind_, spec_, st_, _ov):
        return render_canvas(results_, kind_, spec_, st_, overlay)

    fig, w, h, target_w, status = _fit(_rc, results, kind_key, spec, rs, pw, ph, cap)
    if status == "narrow_row" and (getattr(rs, "multi_panel", "auto") or "auto") == "auto":
        _close(fig)
        rs = rs.model_copy(update={"multi_panel": "stack"})
        notes.append(f"panels stacked: a row does not fit the {cap:g} mm width")
        fig, w, h, target_w, status = _fit(_rc, results, kind_key, spec, rs, pw, ph, cap)
    loc = (getattr(spec, "legend_loc", None) if spec is not None else None) or rs.legend_loc
    if status == "unstable" and loc == "best":
        # the "best" legend sits inside on a big panel and outside on P: keep it outside
        # (the canvas grows for it), which has a fixed point
        _close(fig)
        from cryosweep_core.plotting.spec import PlotSpec
        spec = (spec or PlotSpec()).model_copy(update={"legend_loc": "outside"})
        fig, w, h, target_w, status = _fit(_rc, results, kind_key, spec, rs, pw, ph, cap)
    if status == "unstable":
        notes.append("the panel size did not settle (legend placement); measure the figure")
    if target_w < pw - 0.05:
        boxes = panel_boxes_mm(fig)
        bw = min(b[0] for b in boxes) if boxes else target_w
        notes.append(f"panel narrowed to {bw:.0f} mm (P = {pw:g} mm) to keep the "
                     f"{cap:g} mm width")
    if h > MAX_HEIGHT_MM:
        notes.append(f"canvas height {h:.0f} mm exceeds {MAX_HEIGHT_MM:g} mm (AIP maximum)")
    fig._cryosweep_canvas_mm = (float(w), float(h))
    fig._cryosweep_size_notes = notes
    for n_ in notes:
        warnings.warn(f"figure size: {kind_key}: {n_}", stacklevel=2)
    return fig
