"""Figure export: the single enforcement point of the exact-mm sizing contract.

Every save path (GUI single-plot, GUI batch dialog, CLI plot) routes through
save_figure(); export_plots() is the batch loop over a PlotLayout.
"""
from __future__ import annotations

import pathlib

import matplotlib
import matplotlib.pyplot as plt

from .render import render_kind
from .spec import GlobalStyle, PlotLayout, PlotSpec

_FORMATS = ("png", "pdf", "svg")

# Volatile metadata pinned per backend so exporting twice is byte-identical.
_METADATA = {"png": None,
             "pdf": {"CreationDate": None},
             "svg": {"Date": None}}
#: where the full caption wording goes, per format (T1)
_CAPTION_KEY = {"png": "Description", "pdf": "Subject", "svg": "Description"}


def save_figure(fig, path, style: GlobalStyle, spec: PlotSpec | None = None,
                fmt: str | None = None, tight: bool = False) -> pathlib.Path:
    """Save `fig` honouring the exact-mm contract: the file measures
    (spec.width_mm or style.width_mm) x (spec.height_mm or style.height_mm)
    at style.dpi (PNG) -- or, for a panel-mode figure (size preset), the canvas render_kind
    derived -- unless tight=True re-crops (off by default)."""
    path = pathlib.Path(path)
    fmt = (fmt or path.suffix.lstrip(".")).lower()
    if fmt not in _FORMATS:
        raise ValueError(f"unsupported format {fmt!r}: allowed {'/'.join(_FORMATS)}")
    suf = path.suffix.lstrip(".").lower()
    if suf != fmt:
        # Replace only a real format extension; any other dot is part of the name
        # (`--out run_0.5T` wrote run_0.png before 2026-11-14, review D9).
        path = (path.with_suffix(f".{fmt}") if suf in _FORMATS
                else path.with_name(f"{path.name}.{fmt}"))
    # an explicitly named output directory is created, same as export_plots does
    path.parent.mkdir(parents=True, exist_ok=True)

    w_mm = spec.width_mm if spec is not None and spec.width_mm is not None else style.width_mm
    h_mm = spec.height_mm if spec is not None and spec.height_mm is not None else style.height_mm
    # Canvas mode: exactly the requested size; an outside legend is fitted INTO the canvas
    # (render.py `_fit_outside_legend`), the canvas never grows for it (owner decision
    # 2026-11-16). Panel mode (a size preset): the canvas render_kind derived from the panel
    # box, which may have grown for a legend or twin axis (owner decision 2026-11-20). An
    # explicit spec.width_mm/height_mm wins in both modes.
    canvas = getattr(fig, "_cryosweep_canvas_mm", None)
    if canvas is not None and not (spec is not None and (spec.width_mm is not None
                                                         or spec.height_mm is not None)):
        w_mm, h_mm = canvas
    w_in = w_mm / 25.4
    h_in = h_mm / 25.4
    if fmt == "png" and not tight:
        # Snap to whole pixels: mpl truncates w_in*dpi, which would undershoot the
        # mm target by up to one pixel. The +1e-6 px keeps the product strictly
        # above the integer so Agg's int() truncation can't drop it back down.
        # Vector formats keep the true mm size.
        w_in = (round(w_in * style.dpi) + 1e-6) / style.dpi
        h_in = (round(h_in * style.dpi) + 1e-6) / style.dpi

    kwargs = {"facecolor": "white", "edgecolor": "none"}
    meta = dict(_METADATA[fmt] or {})
    # T1 (stage C): the caption's full wording (every clause at its longest) travels with the
    # file; the figure shows the composition that fits its width
    full = getattr(fig, "_cryosweep_caption_full", None)
    if full:
        meta[_CAPTION_KEY[fmt]] = full
    if meta:
        kwargs["metadata"] = meta
    if tight:
        kwargs["bbox_inches"] = "tight"

    old_size = fig.get_size_inches().copy()
    # Journal text: keep PDF/SVG text as editable text, not paths.
    # svg.hashsalt pins the otherwise-randomized SVG element ids (determinism).
    with matplotlib.rc_context({"pdf.fonttype": 42, "svg.fonttype": "none",
                                "svg.hashsalt": "cryosweep"}):
        fig.set_size_inches(w_in, h_in)
        try:
            fig.savefig(path, dpi=style.dpi, **kwargs)
        finally:
            fig.set_size_inches(*old_size)
    return path


def export_plots(result, layout: PlotLayout, style: GlobalStyle, out_dir, prefix: str,
                 kinds=None, formats=("png",), tight: bool = False,
                 skipped: list | None = None, acted: dict | None = None) -> list[pathlib.Path]:
    """Render each layout entry (optionally filtered to `kinds`) and save it in
    each format as {prefix}_{kind}.{ext}. Unrenderable kinds are skipped, not
    fatal; pass a list as `skipped` to receive (kind, reason) for each one, so a
    caller can say what was not drawn. Returns written paths in layout order x
    formats order. A kind whose render raises anything else is skipped too, with the
    reason "render failed: <Type>: <message>". Pass a dict as `acted` to receive, per drawn kind, the OPTIONS names the
    render acted on (plotting/acted.py; the D4 no-effect warnings)."""
    from cryosweep_core.plotting.acted import track
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[pathlib.Path] = []
    for entry in layout.plots:
        if kinds is not None and entry.kind not in kinds:
            continue
        try:
            with track() as seen:
                fig = render_kind(result, entry.kind, entry.spec, style)
            if acted is not None:
                acted[entry.kind] = set(seen)
        except (ValueError, KeyError) as e:
            if skipped is not None:
                skipped.append((entry.kind, str(e).strip("'\"") or type(e).__name__))
            continue        # gated / unknown-for-probe kind: skip, keep going
        except Exception as e:      # a defect in one renderer must not cost the other figures
            if skipped is not None:
                skipped.append((entry.kind, f"render failed: {type(e).__name__}: {e}"))
            continue
        try:
            for f in formats:
                written.append(save_figure(fig, out_dir / f"{prefix}_{entry.kind}",
                                           style, spec=entry.spec, fmt=f, tight=tight))
        finally:
            plt.close(fig)
    return written
