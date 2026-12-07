"""Fit-line colour pass (figure request 1a, owner decision 2026-11-20: "red where it hides").

Runs once per render, after the style roles have settled which data lines carry markers:

- `GlobalStyle.fit_color` set: that colour for every fit line, its dotted extrapolation and
  its legend entry -- including fits the renderers draw in a fixed colour (the rho(T) inset's
  grey fit, a grouped kind's fit series).
- `fit_color` None (auto): a fit drawn in the colour of a marker series and HIDDEN by that
  series' markers turns red -- black when a series on that axes is already red, magenta
  when black is taken too. Hidden is measured, not assumed: the share of the fit's
  on-screen length that lies under one of the same-coloured markers. A fit that shows
  between its markers keeps the series colour that ties it to its curve; every other fit is
  left exactly as drawn. A recoloured fit keeps its series colour as
  `_cryosweep_series_color`.

Display only: nothing here touches data, fits or exports."""
from __future__ import annotations

import numpy as np
from matplotlib.colors import to_hex, to_rgb

#: Fraction of the fit's visible length under its own markers at which it counts as hidden.
HIDDEN_COVERAGE = 0.5
AUTO_FIT_COLOR = "red"
AUTO_FIT_COLOR_ON_RED = "black"
AUTO_FIT_COLOR_LAST = "magenta"
_FIT_GIDS = ("fit",)
_EXTRAP_GID = "fit-extrap"
_NOT_DATA_GIDS = ("fit", "fit-extrap", "refline", "fit-window")


def mark_fit(line):
    """Tag a fit line drawn without gid='fit' (a fixed-colour inset fit, a grouped kind's fit
    series) so this pass sees it. Returns the line."""
    if line is not None:
        line._cryosweep_fit = True
    return line


def _is_fit(ln) -> bool:
    return ln.get_gid() in _FIT_GIDS or bool(getattr(ln, "_cryosweep_fit", False))


def _hex(c):
    try:
        return to_hex(c)
    except (ValueError, TypeError):
        return None


def _all_axes(fig):
    out, seen = [], set()
    stack = list(fig.axes)
    while stack:
        a = stack.pop(0)
        if id(a) in seen:
            continue
        seen.add(id(a)); out.append(a)
        stack.extend(getattr(a, "child_axes", []))
    return out


def _has_marker(ln) -> bool:
    return (ln.get_marker() not in (None, "None", "none", "", " ")
            and ln.get_markersize() > 0 and ln.get_visible())


def _marker_colour(ln):
    face = ln.get_markerfacecolor()
    if isinstance(face, str) and face.lower() == "none":
        return _hex(ln.get_markeredgecolor())
    return _hex(face)


def _shown_points(ln):
    x = np.asarray(ln.get_xdata(), float); y = np.asarray(ln.get_ydata(), float)
    if x.size != y.size:
        return np.empty((0, 2))
    me = ln.get_markevery()
    idx = np.arange(x.size)
    if isinstance(me, (int, np.integer)) and not isinstance(me, bool) and me > 1:
        idx = idx[::int(me)]
    pts = np.column_stack([x[idx], y[idx]])
    return pts[np.isfinite(pts).all(axis=1)]


def _coverage(ax, fit, markers) -> float:
    """Share of the fit's on-axes length (display px) within a marker radius plus half the
    fit's line width of a marker centre in `markers`."""
    fig = ax.get_figure()
    xy = np.column_stack([np.asarray(fit.get_xdata(), float),
                          np.asarray(fit.get_ydata(), float)])
    xy = xy[np.isfinite(xy).all(axis=1)]
    if len(xy) < 2 or not markers:
        return 0.0
    px = ax.transData.transform(xy)
    # resample by arc length, 1 px apart (capped), keeping the samples inside the axes box
    seg = np.hypot(*np.diff(px, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if not np.isfinite(s[-1]) or s[-1] <= 0:
        return 0.0
    n = int(min(max(s[-1], 2), 4000))
    t = np.linspace(0.0, s[-1], n)
    samp = np.column_stack([np.interp(t, s, px[:, 0]), np.interp(t, s, px[:, 1])])
    bb = ax.get_window_extent()
    inside = ((samp[:, 0] >= bb.x0) & (samp[:, 0] <= bb.x1)
              & (samp[:, 1] >= bb.y0) & (samp[:, 1] <= bb.y1))
    samp = samp[inside]
    if not len(samp):
        return 0.0
    pt = fig.dpi / 72.0
    covered = np.zeros(len(samp), bool)
    half_lw = 0.5 * fit.get_linewidth() * pt
    for ln in markers:
        pts = _shown_points(ln)
        if not len(pts):
            continue
        mp = ax.transData.transform(pts)
        r = 0.5 * ln.get_markersize() * pt + half_lw
        for i in range(0, len(mp), 512):
            d2 = ((samp[:, None, :] - mp[None, i:i + 512, :]) ** 2).sum(axis=2)
            covered |= (d2 <= r * r).any(axis=1)
    return float(covered.mean())


def _reddish(c) -> bool:
    r, g, b = to_rgb(c)
    return r > 0.6 and g < 0.4 and b < 0.4


def _blackish(c) -> bool:
    return max(to_rgb(c)) < 0.3


def _magentaish(c) -> bool:
    r, g, b = to_rgb(c)
    return r > 0.6 and b > 0.6 and g < 0.4


def _contrast_colour(series_colours) -> str:
    """Red, unless a series on the axes is already red (the fit would read as that series):
    then black; magenta when both red and black are taken."""
    for colour, taken in ((AUTO_FIT_COLOR, _reddish), (AUTO_FIT_COLOR_ON_RED, _blackish),
                          (AUTO_FIT_COLOR_LAST, _magentaish)):
        if not any(taken(c) for c in series_colours):
            return colour
    return AUTO_FIT_COLOR


def _sync_legends(fig, changes):
    """Recolour legend proxies of recoloured fits: same label text, same old colour."""
    if not changes:
        return
    legends = [a.get_legend() for a in _all_axes(fig)] + list(fig.legends)
    for leg in legends:
        if leg is None:
            continue
        for h, t in zip(leg.legend_handles, leg.get_texts()):
            if not hasattr(h, "set_color") or not hasattr(h, "get_color"):
                continue
            key = (t.get_text(), _hex(h.get_color()))
            if key in changes:
                h.set_color(changes[key])


def _extraps_of(ax, fit, old_hex):
    """Dotted continuations drawn for `fit` (same colour, sharing an end x with it)."""
    fx = np.asarray(fit.get_xdata(), float)
    fx = fx[np.isfinite(fx)]
    if not fx.size:
        return []
    ends = (fx[0], fx[-1])
    out = []
    for ln in ax.lines:
        if ln.get_gid() != _EXTRAP_GID or _hex(ln.get_color()) != old_hex:
            continue
        ex = np.asarray(ln.get_xdata(), float)
        ex = ex[np.isfinite(ex)]
        if ex.size and any(np.isclose(e, f, rtol=1e-9, atol=1e-12)
                           for e in (ex[0], ex[-1]) for f in ends):
            out.append(ln)
    return out


def apply_fit_color(fig, style) -> None:
    if style is None:
        return
    user = getattr(style, "fit_color", None)
    changes: dict = {}
    for ax in _all_axes(fig):
        fits = [ln for ln in ax.lines if _is_fit(ln)]
        if not fits:
            continue
        if user is not None:
            from cryosweep_core.plotting.acted import mark
            mark("style.fit_color")                  # D4: there is a fit to colour
            for ln in fits + [ln for ln in ax.lines if ln.get_gid() == _EXTRAP_GID]:
                old = _hex(ln.get_color())
                if old != _hex(user):
                    changes[(ln.get_label(), old)] = user
                    ln.set_color(user)
            continue
        data = [ln for ln in ax.lines
                if ln.get_gid() not in _NOT_DATA_GIDS and not _is_fit(ln) and _has_marker(ln)]
        if not data:
            continue
        series_colours = {c for ln in data for c in (_marker_colour(ln), _hex(ln.get_color()))
                          if c is not None}
        for fit in fits:
            c = _hex(fit.get_color())
            if c is None:
                continue
            own = [ln for ln in data if _marker_colour(ln) == c or _hex(ln.get_color()) == c]
            if not own or _coverage(ax, fit, own) < HIDDEN_COVERAGE:
                continue
            new = _contrast_colour(series_colours)
            for ext in _extraps_of(ax, fit, c):
                ext.set_color(new)
            changes[(fit.get_label(), c)] = new
            fit._cryosweep_series_color = fit.get_color()   # the pairing survives the recolour
            fit.set_color(new)
    _sync_legends(fig, changes)
