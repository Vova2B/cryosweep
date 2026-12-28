"""Symmetric field grid for loop plots (R11, display only).

`field_grid = [[bmax_T, step_T], ...]` (PlotSpec / GlobalStyle; None = off) defines ONE fixed
grid of bin centres shared by +B and -B and by every branch: 0, +-step, +-2 step, ... with each
segment's step up to its bmax (e.g. 0.1 T steps to 2 T, then 0.5 T steps to 9 T). Readings
beyond the last bmax continue at the last step, so no reading is dropped. The grid decides
which readings are averaged together; each point is drawn at the mean measured |B| of its bin
(the same |B| for +B and -B), and a reading at exactly B = 0 stays the vertex.

Each sweep branch (a monotonic run of a loop, split in acquisition order) is averaged into the
bins on its own -- the down and the return branch are never mixed. Points sit at the
mean measured |B| of their bin; empty bins are skipped. A branch-paired even/odd part drawn at the main-branch fields
B pairs down(B) with return(-B), so binning it on the symmetric grid averages down(+c) with
return(-c) at the same |c|, the same way for both signs.

The grid is never denser than the data: a segment step finer than the native field step of the
readings in that segment (median |dB| between consecutive readings of one branch) is raised to
that step, with a warning. Fits, exports and the JSON keep every reading.
"""
from __future__ import annotations

import warnings

import numpy as np

#: a reversal counts once the field has moved back by more than this fraction of the span
_RUN_FRAC = 0.05
#: a segment step within this fraction of the native step is not "finer" (setpoint jitter)
_STEP_TOL = 0.02


def parse_field_grid(text: str) -> list[list[float]]:
    """'2:0.1,9:0.5' -> [[2.0, 0.1], [9.0, 0.5]] (CLI --field-grid). Raises ValueError."""
    out = []
    for item in str(text).split(","):
        item = item.strip()
        if not item:
            continue
        a, sep, b = item.partition(":")
        if not sep:
            raise ValueError(f"--field-grid: expected BMAX:STEP pairs, got {item!r}")
        bmax, step = float(a), float(b)
        out.append([bmax, step])
    validate_field_grid(out)
    return out


def validate_field_grid(grid) -> None:
    if not grid:
        raise ValueError("field_grid: at least one [bmax_T, step_T] pair is needed")
    for pair in grid:
        if len(pair) != 2:
            raise ValueError(f"field_grid: expected [bmax_T, step_T], got {pair!r}")
        bmax, step = float(pair[0]), float(pair[1])
        if not (np.isfinite(bmax) and np.isfinite(step) and bmax > 0 and step > 0):
            raise ValueError(f"field_grid: bmax and step must be positive, got {pair!r}")


def split_branches(x) -> list[np.ndarray]:
    """Index arrays of the monotonic runs of x (acquisition order). A reversal counts once x
    has moved back by more than 5 % of its span; the turning point stays with the earlier run.
    Non-finite readings are dropped."""
    x = np.asarray(x, float)
    idx = np.flatnonzero(np.isfinite(x))
    if idx.size < 2:
        return [idx] if idx.size else []
    h = x[idx]
    thr = _RUN_FRAC * float(h.max() - h.min())
    n = h.size
    lo = hi = 0
    d, i0 = 0, n
    for i in range(1, n):
        if h[i] > h[hi]:
            hi = i
        if h[i] < h[lo]:
            lo = i
        if h[hi] - h[lo] > thr:
            d, i0 = (1 if hi > lo else -1), i
            break
    if d == 0:
        return [idx]
    cuts, ext = [], (hi if d > 0 else lo)
    for i in range(i0 + 1, n):
        if (h[i] - h[ext]) * d >= 0:
            ext = i
        elif (h[ext] - h[i]) * d > thr:
            cuts.append(ext)
            d, ext = -d, i
    out, start = [], 0
    for c in cuts:
        out.append(idx[start:c + 1])
        start = c + 1
    out.append(idx[start:])
    return [o for o in out if o.size]


def native_step(branches_abs, lo, hi) -> float | None:
    """Median |dB| between consecutive readings of one branch with |B| in [lo, hi]; pooled over
    the branches given (arrays of |B| in acquisition order). None when no pair qualifies."""
    steps = []
    for a in branches_abs:
        a = np.asarray(a, float)
        if a.size < 2:
            continue
        inside = (a >= lo) & (a <= hi)
        both = inside[1:] & inside[:-1]
        d = np.abs(np.diff(a))[both]
        steps.extend(d[d > 0].tolist())
    return float(np.median(steps)) if steps else None


def build_grid(segments, bmax_data: float, branches_abs=()) -> tuple[np.ndarray, list[str]]:
    """Bin centres (both signs, ascending) and the warnings. `segments` = [[bmax, step], ...]
    in the plotted unit; `branches_abs` = |B| of each branch, for the native-step rule."""
    segs = sorted((float(b), float(s)) for b, s in segments)
    notes: list[str] = []
    pos = [0.0]
    lo = 0.0
    last = segs[-1][1]
    for bmax, step in segs:
        nat = native_step(branches_abs, lo, bmax)
        if nat is not None and step < nat * (1 - _STEP_TOL):
            notes.append(f"field grid: the step {step:g} up to {bmax:g} is finer than the "
                         f"measured field step {nat:.3g} there; raised to {nat:.3g}")
            step = nat
        last = step
        c = pos[-1]
        while c + step <= bmax * (1 + 1e-9):
            c += step
            pos.append(c)
        lo = bmax
    # readings beyond the last segment continue at its step (never dropped)
    c = pos[-1]
    while c + 0.5 * last < bmax_data:
        c += last
        pos.append(c)
    pos = np.array(pos)
    return np.concatenate([-pos[:0:-1], pos]), notes


def bin_on_grid(x, y, centres) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average each branch of (x, y) into the bins of the grid. Returns (x, y_mean, y_spread)
    in branch order (each branch in its own sweep direction, bins in the order the branch
    reaches them); empty bins skipped; y_spread = max - min of the readings in the bin.

    A point is drawn at the MEAN MEASURED |B| of its bin -- over every reading of the line in
    that |B| bin, both signs and all branches -- with the sign of its side, so the +B and -B
    points of a pair (down(+c), return(-c)) sit at the same |B| and never at the grid value
    (one reading per bin can sit well off the centre; drawing it at the centre would shift a
    steep low-field feature). A reading at exactly B = 0 is its own point at 0 (the vertex),
    never averaged with the +-B readings of the centre bin."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    centres = np.asarray(centres, float)
    pos = centres[centres >= 0]
    # binned on |B| and signed after, so +B and -B are cut identically (a reading on an edge
    # goes to the smaller |c| on both signs)
    edges = 0.5 * (pos[1:] + pos[:-1])
    tol = 1e-9 * max(float(pos[-1]), 1.0)
    ok = np.isfinite(x) & np.isfinite(y)
    kall = np.searchsorted(edges, np.abs(x) - tol)
    nz = ok & (x != 0)
    mean_abs = {int(k): float(np.abs(x[nz & (kall == k)]).mean())
                for k in np.unique(kall[nz])}
    ox, oy, os = [], [], []
    for br in split_branches(x):
        br = br[ok[br]]
        if not br.size:
            continue
        bx, by, kb = x[br], y[br], kall[br]
        key = [(0, -1) if v == 0 else (int(np.sign(v)), int(k)) for v, k in zip(bx, kb)]
        for kk in dict.fromkeys(key):                  # first-reached order = sweep order
            sel = by[[q == kk for q in key]]
            sgn, k = kk
            ox.append(0.0 if sgn == 0 else sgn * mean_abs[k])
            oy.append(float(sel.mean()))
            os.append(float(sel.max() - sel.min()))
    return np.array(ox), np.array(oy), np.array(os)


def x_per_tesla(xlabel: str) -> float | None:
    """The plotted field unit per tesla from an axis label ('Field (Oe)' -> 1e4), or None."""
    lab = (xlabel or "").lower().replace(" ", "")
    for tag, k in (("(koe)", 10.0), ("(oe)", 1e4), ("(mt)", 1e3), ("(t)", 1.0)):
        if tag in lab:
            return k
    return None


def warn(notes) -> None:
    for n in dict.fromkeys(notes):
        warnings.warn(n, stacklevel=3)
