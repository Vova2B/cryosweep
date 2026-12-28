"""D4 (consolidation stage C): which figure options a render actually acted on.

A figure option that changes nothing must say so (no silent no-ops). Most options act on a
fixed set of kinds (options.Option.kinds, the static rule). For the options in TRACKED that is
not enough -- a thinning step on a series too short to thin, a switch-off of a fit block a kind
never draws, an MR display knob in compare mode -- so the renderer marks them where they take
effect:

    with acted.track() as seen:        # the caller: CLI, GUI, the G6 gate
        fig = render_kind(...)
    # seen = {"spec.thin", ...}        # OPTIONS names the render acted on

`mark()` outside a `track()` block is a no-op, so the renderer pays nothing when nobody asks.
options.no_effect_warnings() turns the marks and the static rule into the warnings.
Qt-free and matplotlib-free (core invariant).
"""
from __future__ import annotations

import contextlib
import contextvars

_SEEN: contextvars.ContextVar = contextvars.ContextVar("cryosweep_acted", default=())

#: options decided by the renderer's marks (not by the static kinds list): a kind listed for
#: them may still have nothing to act on (no fit, no legend, too few points, compare mode)
TRACKED = frozenset({
    "spec.thin", "spec.axes_from_zero", "spec.field_grid", "spec.fit_line", "spec.legend_on",
    "spec.annotation", "spec.tc_marker", "spec.lowt_inset", "spec.fit_inset", "spec.title",
    "spec.raw_style", "spec.mr_display", "spec.mr_layout", "spec.split_t_K",
    "spec.mr_fields_T", "spec.cp_fits", "spec.mr_raw_fallback", "spec.loop_lines_only",
    "spec.mr_loops_T", "spec.mr_exclude_loops",
    "style.fit_color", "style.tdep.bin_segments", "style.tdep.bin_fine",
    "style.channel_labels",
})


def mark(*names: str) -> None:
    """Record that the current render acted on these OPTIONS names (no-op when untracked)."""
    for seen in _SEEN.get():
        seen.update(names)


def flag(spec, field: str, has: bool = True):
    """Read spec.<field> where the renderer honours it, and record that it acted -- only when
    `has` says there is something for it to act on (a fit to draw or hide, a block, a marker):
    a switch-off of a fit the figure never draws changed nothing (verify round 1, N2)."""
    if has:
        mark(f"spec.{field}")
    return getattr(spec, field)


@contextlib.contextmanager
def track():
    """Collect the OPTIONS names the renders inside the block acted on (the marks also reach
    every enclosing block)."""
    seen: set = set()
    tok = _SEEN.set(_SEEN.get() + (seen,))
    try:
        yield seen
    finally:
        _SEEN.reset(tok)
