"""Style roles: the owner's default look, applied to a rendered figure (2026-11-14).

A role is chosen per axes from what its x axis measures and how dense each series is:

- `tdep`   x is temperature: open circles, averaged in `bin_k` bins (display only);
- `loop`   x is field and the series is dense: a thin line, no markers;
- `sparse` x is field and the series has fewer than `sparse_max_points` points: open
           circles joined by a thin line.

Only lines that carry a marker are data here; fit curves, reference lines and annotations
are left exactly as drawn. Axes whose kind already uses an open/filled marker to MEAN
something (hollow = not identifiable, unpaired, ...) are skipped so that meaning survives.
Error-bar series are restyled but never binned (their bars would no longer line up).
Inset axes are not in `fig.axes` and keep their own look.

Binning is skipped on a series that spans fewer than MIN_BINS bins: a 2 K bin is invisible on
a 2-300 K ramp but would erase a chi'' peak measured over 0.4-8 K.
"""
from __future__ import annotations

from contextvars import ContextVar

import numpy as np
from matplotlib.container import ErrorbarContainer

_T_WORDS = ("temperature", "t (k)")
_H_WORDS = ("field", "h (oe)", "h (t)", "b (t)", "μ0h", "µ0h", "h (koe)",
            "b/ρ(0)")          # R14 Kohler axis: drawn like an MR loop (inferred, not declared)
MIN_BINS = 40


def _has_marker(ln) -> bool:
    return ln.get_marker() not in (None, "None", "", " ")


#: The role the plot kind being rendered declares (catalog.STYLE_ROLES, O6i G2): "tdep",
#: "field", None (never restyle) or "auto" (infer). render_kind sets it around a render, so
#: every apply_style_roles call of that render -- the renderer's own and the final one --
#: sees it. Precedence (owner B4a): declared > x-label inference > renderer hint.
declared_role: ContextVar = ContextVar("cryosweep_declared_style_role", default="auto")

#: R9 round 6: kinds whose field-axis series form ONE family (the MR loops) take one role per
#: axes -- `sparse` only when every series is sparse, else `loop` for all -- instead of a role
#: per series (8 T dense loops as lines beside 5 T sparse loops as markers read as two kinds).
UNIFORM_ROLE_KINDS = frozenset({"resistivity_mr_pct", "resistivity_mr"})
uniform_field_role: ContextVar = ContextVar("cryosweep_uniform_field_role", default=False)


def _axis_label(ax) -> str:
    # the rho(T) inset's in-frame unit tag ("K", gid inset-unit-x) is not an axis name: an
    # inset keeps the look it had before that tag became its x label (no declared restyle)
    lab = "" if ax.xaxis.label.get_gid() == "inset-unit-x" else (ax.get_xlabel() or "").lower()
    if not lab:                                   # a twinx axis: its x is the host's
        for other in ax.get_shared_x_axes().get_siblings(ax):
            if other is not ax and other.get_xlabel():
                lab = other.get_xlabel().lower(); break
    return lab


def _axis_role(ax) -> str | None:
    lab = _axis_label(ax)
    if any(w in lab for w in _T_WORDS) and "t²" not in lab and "t^2" not in lab \
            and "1/t" not in lab:
        return "tdep"
    if any(w in lab for w in _H_WORDS):
        return "field"
    return None


def _errorbar_lines(ax) -> set:
    out = set()
    for c in ax.containers:
        if isinstance(c, ErrorbarContainer) and c.lines and c.lines[0] is not None:
            out.add(c.lines[0])
    return out


def _bin(x, y, width):
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 2 or (x.max() - x.min()) < MIN_BINS * width:
        return x, y
    idx = np.floor((x - x.min()) / width).astype(int)
    uniq = np.unique(idx)
    if uniq.size == x.size:
        return x, y
    bx = np.array([x[idx == k].mean() for k in uniq])
    by = np.array([y[idx == k].mean() for k in uniq])
    return bx, by


def parse_bin_segments(text: str) -> list[list[float]]:
    """'2:20:0.5,20:300:2' -> [[2, 20, 0.5], [20, 300, 2]] (CLI --bin-segments)."""
    out = []
    for item in str(text).split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 3:
            raise ValueError(f"--bin-segments: expected T_LO:T_HI:WIDTH, got {item!r}")
        out.append([float(p) for p in parts])
    validate_bin_segments(out)
    return out


def validate_bin_segments(segs) -> None:
    if not segs:
        raise ValueError("bin_segments: at least one [t_lo, t_hi, width_K] is needed")
    for s in segs:
        if len(s) != 3:
            raise ValueError(f"bin_segments: expected [t_lo, t_hi, width_K], got {s!r}")
        lo, hi, w = (float(v) for v in s)
        if not (np.isfinite(lo) and np.isfinite(hi) and np.isfinite(w)) or hi <= lo or w <= 0:
            raise ValueError(f"bin_segments: need t_lo < t_hi and width > 0, got {s!r}")


def _adaptive(role) -> bool:
    return bool(getattr(role, "bin_segments", None)) or         getattr(role, "bin_fine_center_K", None) is not None


def _bin_edges(role, xmin, xmax):
    """R12: bin edges [(lo, hi), ...] over [xmin, xmax] from bin_segments (or bin_k), with the
    fine segment cut in. Readings in no bin are drawn as measured."""
    segs = ([tuple(float(v) for v in s) for s in role.bin_segments] if role.bin_segments
            else ([(xmin, xmax + 1e-9, float(role.bin_k))] if role.bin_k else []))
    c = getattr(role, "bin_fine_center_K", None)
    fine = []
    if c is not None:
        w, h = float(role.bin_fine_width_K), float(role.bin_fine_halfwidth_K)
        n = max(int(np.floor(h / w - 0.5 + 1e-9)), 0)
        flo, fhi = c - (n + 0.5) * w, c + (n + 0.5) * w
        fine = [(flo + i * w, flo + (i + 1) * w) for i in range(2 * n + 1)]
        cut = []
        for lo, hi, ww in segs:                       # the fine segment wins where it lies
            if hi <= flo or lo >= fhi:
                cut.append((lo, hi, ww))
                continue
            if lo < flo:
                cut.append((lo, flo, ww))
            if hi > fhi:
                cut.append((fhi, hi, ww))
        segs = cut
    edges = list(fine)
    for lo, hi, w in segs:
        lo, hi = max(lo, xmin), min(hi, xmax + 1e-9)
        if hi <= lo:
            continue
        a = lo
        while a < hi - 1e-12:
            edges.append((a, min(a + w, hi)))
            a += w
    return sorted(edges)


def _adaptive_edges(role, x):
    """The adaptive bins that hold readings of x (R12)."""
    return [e for e in _bin_edges(role, float(x.min()), float(x.max()))
            if e[1] > x.min() and e[0] <= x.max()]


def _adaptive_too_coarse(role, x, y):
    """S1 (verify round 1): the number of adaptive bins when it is under MIN_BINS (the
    segments would not act on this series), else None."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x = x[m]
    if x.size < 2:
        return None
    n = len(_adaptive_edges(role, x))
    return n if n < MIN_BINS else None


def _segments_text(role) -> str:
    """The adaptive-bin choice as the CLI spells it (for the warning)."""
    if getattr(role, "bin_segments", None):
        return "--bin-segments " + ",".join(
            ":".join(f"{float(v):g}" for v in seg) for seg in role.bin_segments)
    return "--bin-fine " + ":".join(f"{float(v):g}" for v in (
        role.bin_fine_center_K, role.bin_fine_halfwidth_K, role.bin_fine_width_K))


def _bin_adaptive(x, y, role):
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 2:
        return x, y
    edges = _adaptive_edges(role, x)
    if len(edges) < MIN_BINS:                         # the short-series rule, per bin count
        return x, y
    lo = np.array([e[0] for e in edges]); hi = np.array([e[1] for e in edges])
    k = np.searchsorted(lo, x, side="right") - 1
    inbin = (k >= 0) & (x < hi[np.clip(k, 0, None)])
    k = np.where(inbin, k, -1)
    bx, by = [], []
    for kk in np.unique(k[inbin]):
        bx.append(x[k == kk].mean()); by.append(y[k == kk].mean())
    bx.extend(x[~inbin].tolist()); by.extend(y[~inbin].tolist())
    bx, by = np.array(bx), np.array(by)
    if bx.size == x.size:
        return x, y
    return bx, by


def _apply(ln, role, err_lines, keep_lines: bool, size: float | None, base_size: float):
    """keep_lines: the line style already means something (sweep direction as solid vs
    dashed) or the user chose connect_lines explicitly -- leave it as drawn, and then a
    role with no markers keeps its markers too (a line-only role would leave nothing).
    size: an explicitly set GlobalStyle.marker_size wins over the role's. A marker the
    renderer sized on purpose (not base_size -- e.g. shrunk to 0.55x so an error band shows
    through) keeps that ratio to the role size."""
    if role.markers or keep_lines:
        if role.marker_fill == "open":
            ln.set_markerfacecolor("none")
        target = size if size is not None else role.marker_size
        ratio = ln.get_markersize() / base_size if base_size else 1.0
        ln.set_markersize(target * ratio)
        if getattr(role, "edge_width", None) is not None:    # D1 (None = as drawn)
            ln.set_markeredgewidth(role.edge_width)
    else:
        ln.set_marker("None")
    if not keep_lines:
        if role.line or not role.markers:
            ln.set_linestyle("-"); ln.set_linewidth(role.line_width)
        else:
            ln.set_linestyle("None")
    x = np.asarray(ln.get_xdata(), float); y = np.asarray(ln.get_ydata(), float)
    # never bin across a deliberate NaN break (the line must not bridge a gap), and never on
    # a log y axis: a 2 K bin at 2-4 K averages Cp ~ T^3 over a factor of 8
    log_y = ln.axes is not None and ln.axes.get_yscale() == "log"
    if ((role.bin_k or _adaptive(role)) and ln not in err_lines and not log_y
            and np.isfinite(x).all() and np.isfinite(y).all()):
        fig = ln.get_figure(root=True) if hasattr(ln, "get_figure") else ln.figure
        adaptive = _adaptive(role)
        coarse = _adaptive_too_coarse(role, x, y) if adaptive else None
        if coarse is not None:
            # S1 (verify round 1): segments too coarse to act on this series keep the
            # default bins (not raw readings) and say so in one accurate warning
            adaptive = False
            bx, by = _bin(x, y, role.bin_k) if role.bin_k else (x, y)
            if fig is not None and not getattr(fig, "_cryosweep_coarse_warned", False):
                fig._cryosweep_coarse_warned = True
                import warnings
                kept = (f"kept the default {float(role.bin_k):g} K bins"
                        if role.bin_k and bx.size != x.size else
                        "drew the points unbinned")
                warnings.warn(f"{_segments_text(role)} too coarse ({coarse} bins < {MIN_BINS}):"
                              f" {kept}; to coarsen use --bin-segments LO:HI:W with "
                              f"(HI-LO)/W >= {MIN_BINS}", stacklevel=2)
                from cryosweep_core.plotting.acted import mark
                mark("style.tdep.bin_segments" if getattr(role, "bin_segments", None)
                     else "style.tdep.bin_fine")       # reported by its own warning
        else:
            bx, by = (_bin_adaptive(x, y, role) if adaptive
                      else _bin(x, y, role.bin_k))
        if bx.size != x.size:
            order = np.argsort(bx, kind="stable")
            ln.set_data(bx[order], by[order])
            # D4 / L4: the figure says it is binned (caption clause); the options it used
            if fig is not None:
                fig._cryosweep_binned = _bin_words(role, adaptive)
            from cryosweep_core.plotting.acted import mark
            if adaptive and getattr(role, "bin_segments", None):
                mark("style.tdep.bin_segments")
            if adaptive and getattr(role, "bin_fine_center_K", None) is not None:
                mark("style.tdep.bin_fine")


def _bin_words(role, adaptive=None) -> tuple:
    """L4: the caption clause for a binned figure (variants, longest first)."""
    if _adaptive(role) if adaptive is None else adaptive:
        return ("points averaged in adaptive temperature bins", "adaptive T bins", "binned")
    w = f"{float(role.bin_k):g} K"
    return (f"points averaged in {w} bins", f"{w} bins", "binned")


def _sync_legend(leg, restyled: dict, by_color: dict) -> None:
    from matplotlib.colors import to_hex
    if leg is None:
        return
    for h, t in zip(leg.legend_handles, leg.get_texts()):
        src = restyled.get(t.get_text())
        if (src is None and hasattr(h, "get_color") and hasattr(h, "get_marker")
                and _has_marker(h)):
            try:
                src = by_color.get(to_hex(h.get_color()))
            except (ValueError, TypeError):
                src = None
        if src is None or not hasattr(h, "set_markerfacecolor"):
            continue
        h.set_marker(src.get_marker())
        h.set_markerfacecolor(src.get_markerfacecolor())
        h.set_markersize(src.get_markersize())
        h.set_markeredgewidth(src.get_markeredgewidth())
        h.set_linestyle(src.get_linestyle())
        h.set_linewidth(src.get_linewidth())


_FILL_MEANING = "_cryosweep_fill_meaning"


def mark_fill_meaning(line) -> None:
    """Tag a data line whose marker fill MEANS something (O6i G3): a global marker_fill
    then leaves its whole axes alone, even when every point on it is hollow."""
    if line is not None:
        setattr(line, _FILL_MEANING, True)


def apply_marker_fill(fig, style) -> None:
    """GlobalStyle.marker_fill (O6i G3): None = leave the fill to the role/renderer;
    "open"/"filled" sets every marker-bearing data line of fig.axes. Skipped on an axes with
    a tagged meaning-carrying line or with mixed fills (that mix is the meaning). Runs after
    apply_style_roles, so a set fill overrides the role's. Insets are not in fig.axes."""
    from matplotlib.colors import to_hex
    fill = getattr(style, "marker_fill", None)
    if fill is None:
        return
    restyled: dict = {}
    by_color: dict = {}
    for ax in fig.axes:
        lines = [ln for ln in ax.get_lines() if _has_marker(ln)]
        if not lines or any(getattr(ln, _FILL_MEANING, False) for ln in lines):
            continue
        fills = {str(ln.get_markerfacecolor()) for ln in lines}
        if "none" in fills and len(fills) > 1:
            continue
        for ln in lines:
            ln.set_markerfacecolor("none" if fill == "open" else ln.get_color())
            lab = ln.get_label()
            if lab and not lab.startswith("_"):
                restyled[lab] = ln
            try:
                by_color.setdefault(to_hex(ln.get_color()), ln)
            except (ValueError, TypeError):
                pass
    for ax in fig.axes:
        _sync_legend(ax.get_legend(), restyled, by_color)
    for leg in fig.legends:
        _sync_legend(leg, restyled, by_color)


def apply_style_roles(fig, style, spec=None, hint: str | None = None) -> None:
    """Idempotent: each line is restyled (and binned) once, however often this runs --
    the renderer calls it before its layout choosers and render_kind once more at the end.
    `hint` is the role for axes that have no x label yet."""
    if style is None or not getattr(style, "style_roles", False):
        return
    declared = declared_role.get()
    if declared is None:                          # the kind declares: never restyle
        return
    from matplotlib.colors import to_hex
    from cryosweep_core.plotting.spec import eff_marker_size
    # None = auto (O6i G1): only a value the user actually chose overrides the role. This no
    # longer reads pydantic model_fields_set, which a save + reload filled with every field.
    explicit_connect = ((spec is not None and getattr(spec, "connect_lines", None) is not None)
                        or getattr(style, "connect_lines", None) is not None)
    size = getattr(style, "marker_size", None)
    base_size = eff_marker_size(style)
    restyled: dict = {}
    by_color: dict = {}
    for ax in fig.axes:
        if declared in ("tdep", "field") and _axis_label(ax):
            kind = declared
        else:
            kind = _axis_role(ax) or hint
        if kind is None:
            continue
        # Lines restyled by an EARLIER pass of this render still key the legend sync below: a
        # renderer that calls this before drawing its folded legend (TTO, AC) otherwise got
        # proxies that kept the default FILLED marker while every data point was open
        # (final polish D10) -- the legend must show the style that is drawn.
        for ln in ax.get_lines():
            if _has_marker(ln) and getattr(ln, "_cryosweep_role_done", False):
                lab = ln.get_label()
                if lab and not lab.startswith("_"):
                    restyled.setdefault(lab, ln)
                try:
                    by_color.setdefault(to_hex(ln.get_color()), ln)
                except (ValueError, TypeError):
                    pass
        lines = [ln for ln in ax.get_lines() if _has_marker(ln)
                 and not getattr(ln, "_cryosweep_role_done", False)]
        if not lines:
            continue
        # A kind that already encodes meaning in marker fill keeps it.
        fills = {str(ln.get_markerfacecolor()) for ln in lines}
        if "none" in fills and len(fills) > 1:
            # R9 round 6: an MR family figure with hollow DASHED raw-fallback loops restyles
            # its filled loops as usual and leaves the fallback loops as drawn
            hollow = [ln for ln in lines if str(ln.get_markerfacecolor()) == "none"]
            if not (uniform_field_role.get()
                    and all(ln.get_linestyle() == "--" for ln in hollow)):
                continue
            for ln in hollow:                    # left as drawn, in later passes too
                ln._cryosweep_role_done = True
            lines = [ln for ln in lines if ln not in hollow]
        styles = {ln.get_linestyle() for ln in lines} - {"None", "none", "", " "}
        keep_lines = explicit_connect or len(styles) > 1
        err = _errorbar_lines(ax)

        def _n(ln):
            return int(np.count_nonzero(np.isfinite(np.asarray(ln.get_xdata(), float))))
        family = None
        if kind != "tdep" and uniform_field_role.get():
            family = (style.sparse if all(_n(ln) < style.sparse_max_points for ln in lines)
                      else style.loop)
        for ln in lines:
            if kind == "tdep":
                role = style.tdep
            elif family is not None:
                role = family
            else:
                role = style.sparse if _n(ln) < style.sparse_max_points else style.loop
            _apply(ln, role, err, keep_lines, size, base_size)
            ln._cryosweep_role_done = True
            lab = ln.get_label()
            if lab and not lab.startswith("_"):
                restyled[lab] = ln
            try:
                by_color.setdefault(to_hex(ln.get_color()), ln)
            except (ValueError, TypeError):
                pass
    for ax in fig.axes:
        _sync_legend(ax.get_legend(), restyled, by_color)
    for leg in fig.legends:
        _sync_legend(leg, restyled, by_color)
