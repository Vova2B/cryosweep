"""Row-free time gaps: where a file must never be joined across (StabilityCfg.max_gap_s).

A measurement file can hold runs that are hours or days apart: a second measurement series
of the same sample, a VSM re-mount, the first-contact rows of a cooldown. Nothing in the
rows themselves says so -- the temperature and field setpoints can be identical on both
sides -- only the time column does. Before this module, segmentation never looked at it:
rows logged before the contacts settled could become part of a loop recorded hours
later, and a VSM M(H) block could run across a re-mount.

A GAP is two consecutive timed rows more than max_gap_s apart (either direction: a
backwards jump means two files were appended). Rows with no time value join the preceding
chunk. A file with no time column, or one whose time column is constant (scrubbed or never
written), has no gaps: the guard can only split, never invent timing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_MAX_GAP_S = 1800.0


def max_gap_s(cfg) -> float | None:
    """The configured threshold, or None when the guard is off (None or <= 0)."""
    if cfg is None:
        return DEFAULT_MAX_GAP_S
    v = getattr(getattr(cfg, "stability", None), "max_gap_s", DEFAULT_MAX_GAP_S)
    return float(v) if v is not None and v > 0 else None


def time_seconds(df, cmap) -> np.ndarray | None:
    """The time column as float seconds, or None when the file carries no usable timing."""
    col = cmap.logical.get("time") if cmap is not None else None
    if col is None or col not in df.columns:
        return None
    t = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
    fin = t[np.isfinite(t)]
    if fin.size < 2 or float(np.ptp(fin)) == 0.0:
        return None
    return t


def gap_rows(t, limit) -> list[int]:
    """Row indices i (> 0) that start a new chunk: |t_i - t_j| > limit, j the previous timed
    row."""
    if t is None or limit is None:
        return []
    starts = []
    prev = None
    for i, v in enumerate(t):
        if not np.isfinite(v):
            continue
        if prev is not None and abs(v - t[prev]) > limit:
            starts.append(i)
        prev = i
    return starts


def gap_chunks(df, cmap, cfg) -> list[tuple[int, int]]:
    """[(start, end), ...] end-exclusive positional row ranges with no gap inside. One chunk
    covering the whole frame when there is no gap (or no timing, or the guard is off)."""
    n = len(df)
    if n == 0:
        return []
    starts = gap_rows(time_seconds(df, cmap), max_gap_s(cfg))
    bounds = [0, *starts, n]
    return [(a, b) for a, b in zip(bounds[:-1], bounds[1:])]


def chunk_ids(df, cmap, cfg) -> np.ndarray:
    """Per-row chunk index (0, 1, ...) matching gap_chunks."""
    ids = np.zeros(len(df), dtype=int)
    for k, (a, b) in enumerate(gap_chunks(df, cmap, cfg)):
        ids[a:b] = k
    return ids


def time_origin(df, cmap) -> float | None:
    t = time_seconds(df, cmap)
    return float(np.nanmin(t)) if t is not None else None


def describe_gaps(df, cmap, cfg, row_offset=0, origin_s=None) -> list[dict]:
    """The gaps the guard acts on, for reporting: {row, t_h, gap_h}. `row` is the first row
    after the gap, + row_offset (so a caller that sliced leading rows can report raw-file
    rows); t_h is the time of that row relative to origin_s (default: the first timed row)."""
    t = time_seconds(df, cmap)
    lim = max_gap_s(cfg)
    if t is None or lim is None:
        return []
    t0 = float(np.nanmin(t)) if origin_s is None else float(origin_s)
    out = []
    timed = np.where(np.isfinite(t))[0]
    prev_of = {int(b): int(a) for a, b in zip(timed[:-1], timed[1:])}
    for i in gap_rows(t, lim):
        j = prev_of[i]
        out.append({"row": int(i + row_offset), "t_h": float((t[i] - t0) / 3600.0),
                    "gap_h": float((t[i] - t[j]) / 3600.0)})
    return out


def gap_warning(gaps, limit, what="sweeps") -> str | None:
    """One sentence naming the gaps the guard split on, or None."""
    if not gaps:
        return None
    big = max(gaps, key=lambda g: abs(g["gap_h"]))
    return (f"{len(gaps)} time gap(s) longer than {limit:.0f} s without a reading "
            f"(longest {abs(big['gap_h']):.2f} h, before row {big['row']} at t = "
            f"{big['t_h']:.2f} h): {what} are never joined across them "
            f"(StabilityCfg.max_gap_s; --max-gap-s)")
