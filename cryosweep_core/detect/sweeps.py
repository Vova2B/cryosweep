from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from cryosweep_core.primitives import normalized_span, robust_slope
from cryosweep_core.model import Axis, Segment
from cryosweep_core.detect.gaps import gap_chunks

DEFAULT_WHITELIST = ("temperature", "field", "angle", "frequency", "current")

@dataclass(frozen=True)
class Block:
    start: int
    end: int
    swept_axis: str

def _axis_tol(axis, cfg):
    return cfg.stability.drift_max.get(axis, 1.0)

def _col(df, cmap, axis):
    return pd.to_numeric(df[cmap.logical[axis]], errors="coerce").to_numpy(float)

def _candidate_axes(cmap, whitelist):
    return [a for a in whitelist if a in cmap.logical]

def find_blocks(df, cmap, cfg, whitelist=DEFAULT_WHITELIST):
    axes = _candidate_axes(cmap, whitelist)
    n = len(df)
    if n == 0 or not axes:
        return []
    w = cfg.stability.window
    cols = {a: _col(df, cmap, a) for a in axes}
    # per-row rolling activity = local peak-to-peak (centered window) / drift_max
    act = np.zeros((len(axes), n))
    for k, a in enumerate(axes):
        v = cols[a]; tol = _axis_tol(a, cfg)
        for i in range(n):
            seg = v[max(i - w, 0):min(i + w, n)]
            seg = seg[np.isfinite(seg)]
            act[k, i] = (np.ptp(seg) / tol) if seg.size else 0.0
    winner = np.argmax(act, axis=0)
    maxact = np.max(act, axis=0)
    labels = np.where(maxact >= cfg.stability.activity_min, winner, -1)
    last = -1
    for i in range(n):                       # forward-fill settling rows
        if labels[i] == -1:
            labels[i] = last
        else:
            last = labels[i]
    if (labels == -1).all():
        return []
    # group consecutive identical labels
    raw = []
    start = 0
    for i in range(1, n):
        if labels[i] != labels[start]:
            raw.append((start, i, labels[start])); start = i
    raw.append((start, n, labels[start]))
    blocks = []
    leftovers = set()                        # recovered blocks swept by the confounder
    for s, e, lab in raw:
        if lab < 0 or e - s < cfg.stability.min_segment_len:
            continue
        if _span_dominates(cols, axes, s, e, cfg):
            blocks.append(Block(s, e, axes[lab]))
            continue
        # The guard rejected this block: a SECOND axis moves across it almost as much as
        # the winner does. Classically a multi-field M(T) -- several temperature ramps at
        # different held fields, run back to back and merged into one label. The guard is
        # right that the MERGED block is ambiguous; nothing had tried splitting it.
        # Strictly ADDITIVE: only blocks already being discarded reach here, so every file
        # that segments today segments identically.
        pieces, rest = _recover_ambiguous_block(cols, axes, s, e, lab, cfg)
        blocks.extend(pieces)
        blocks.extend(rest)
        leftovers.update(rest)
    blocks.sort(key=lambda b: b.start)
    return _join_leftovers(blocks, leftovers)


def _join_leftovers(blocks, leftovers):
    """Join each leftover block to a row-adjacent block swept along the same axis.

    A leftover is usually the head of a sweep whose activity windows reached back across an
    abrupt jump of the other axis (the virgin field sweep right after a temperature sweep
    and a jump to 300 K); the rest of that sweep is the next block. Joined, the head and
    its sweep are split by direction like any other block, so the turnaround reading goes
    to the run that ends there."""
    out, joinable = [], []
    for b in blocks:
        p = out[-1] if out else None
        if (p is not None and p.end == b.start and p.swept_axis == b.swept_axis
                and (joinable[-1] or b in leftovers)):
            out[-1] = Block(p.start, b.end, b.swept_axis)
            joinable[-1] = joinable[-1] and b in leftovers
        else:
            out.append(b)
            joinable.append(b in leftovers)
    return out


def _span_dominates(cols, axes, s, e, cfg) -> bool:
    """Winner must beat the runner-up axis by span_drift_ratio_min over [s, e)."""
    spans = sorted((normalized_span(cols[a][s:e], _axis_tol(a, cfg)) for a in axes), reverse=True)
    return not (len(spans) > 1 and spans[1] > 0
                and spans[0] / spans[1] < cfg.stability.span_drift_ratio_min)


def _plateau_runs(v, tol, min_len):
    """Maximal index runs over which `v` never steps by more than `tol` between rows.

    A held field reads as one run; a ramp steps every row and yields runs shorter than
    min_len, which are dropped. Non-finite rows never trigger a split (they carry no
    evidence of a setpoint change).
    """
    n = len(v)
    if n == 0:
        return []
    runs, start = [], 0
    for i in range(1, n):
        a, b = v[i - 1], v[i]
        if np.isfinite(a) and np.isfinite(b) and abs(b - a) > tol:
            runs.append((start, i))
            start = i
    runs.append((start, n))
    return [(a, b) for a, b in runs if b - a >= min_len]


def _recover_ambiguous_block(cols, axes, s, e, lab, cfg):
    """Split a guard-rejected block on the confounding axis; keep unambiguous pieces.

    The confounding axis is the runner-up by span -- the one whose motion made the block
    ambiguous. Splitting on ITS plateaus isolates the held-setpoint stretches; each is
    then re-tested against the same guard, so nothing is admitted that the guard would
    not admit on its own.

    Returns (pieces, leftovers). The rows outside the kept pieces are tested too: a
    stretch of >= short_ramp_min_len rows over which the CONFOUNDER is the unambiguous
    sweep (it dominates by the same guard and moves at least span_drift_ratio_min drift
    units) is a sweep of the confounder whose rows the rolling activity gave to the
    winner -- the windows of a short field sweep right after an abrupt temperature jump
    span the jump. It is returned as a leftover block swept by the confounder.
    """
    win = axes[lab]
    ranked = sorted(axes, key=lambda a: normalized_span(cols[a][s:e], _axis_tol(a, cfg)),
                    reverse=True)
    confounder = next((a for a in ranked if a != win), None)
    if confounder is None:
        return [], []
    runs = _plateau_runs(cols[confounder][s:e], _axis_tol(confounder, cfg),
                         cfg.stability.min_segment_len)
    out = []
    for a, b in runs:
        s2, e2 = s + a, s + b
        if _span_dominates(cols, axes, s2, e2, cfg):
            out.append(Block(s2, e2, win))
    st = cfg.stability
    rest = []
    for g0, g1 in zip([s] + [b.end for b in out], [b.start for b in out] + [e]):
        if g1 - g0 < st.short_ramp_min_len:
            continue
        spans = {a: normalized_span(cols[a][g0:g1], _axis_tol(a, cfg)) for a in axes}
        if (max(spans, key=spans.get) == confounder
                and spans[confounder] >= st.span_drift_ratio_min
                and _span_dominates(cols, axes, g0, g1, cfg)):
            rest.append(Block(g0, g1, confounder))
    return out, rest

def select_swept_axis(df, cmap, cfg, whitelist=DEFAULT_WHITELIST):
    axes = _candidate_axes(cmap, whitelist)
    if not axes:                              # Bug 6: no whitelisted axes
        return (None, 0.0, ["no candidate axes"])
    spans = {a: normalized_span(_col(df, cmap, a), _axis_tol(a, cfg)) for a in axes}
    ranked = sorted(spans, key=spans.get, reverse=True)
    swept = ranked[0]; conf = 1.0; warn = []
    if len(ranked) > 1 and spans[ranked[1]] > 0 and spans[swept] / spans[ranked[1]] < cfg.stability.span_drift_ratio_min:
        conf = 0.5; warn.append(f"ambiguous swept axis: {swept} vs {ranked[1]}")
    return swept, conf, warn

def _keep_run(x, a, b, block_span, cfg):
    """A direction run [a, b) is a sweep if it is long enough, or if it is a short but real
    ramp: >= short_ramp_min_len readings covering >= short_ramp_span_frac of the block span.

    Coarse field sweeps are short by design (a 0 -> 5 T virgin sweep in 1 T steps is six
    readings), and dropping them loses whole branches of a loop. Noise fragments (a
    turnaround overshoot, jitter inside a ramp) are short AND cover a negligible fraction of
    the block, so the span test keeps them out.
    """
    st = cfg.stability
    if b - a >= st.min_segment_len:
        return True
    if b - a < st.short_ramp_min_len or not (block_span > 0):
        return False
    xs = x[a:b]
    xs = xs[np.isfinite(xs)]
    return xs.size >= st.short_ramp_min_len and np.ptp(xs) >= st.short_ramp_span_frac * block_span


def split_by_direction(x, cfg):
    x = np.asarray(x, float)
    sign = np.sign(np.diff(x))
    runs = []; start = 0; cur = 0
    for i, s in enumerate(sign):
        if s != 0 and cur != 0 and s != cur:
            runs.append((start, i + 1)); start = i + 1
        if s != 0:
            cur = s
    runs.append((start, len(x)))
    xf = x[np.isfinite(x)]
    block_span = float(np.ptp(xf)) if xf.size else 0.0
    return [r for r in runs if _keep_run(x, r[0], r[1], block_span, cfg)] or [(0, len(x))]


def _run_segment(sub, blk, a, b, xb, swept, fixed_axes, cmap, cfg):
    """Build the Segment for rows [a, b) of block `blk`, or return (None, axis) naming the
    first "fixed" axis that actually moves across the run (Bug 3a)."""
    swept_col = cmap.logical[swept]
    xs = xb[a:b]
    slope = robust_slope(xs)
    direction = (int(np.sign(slope)) if np.isfinite(slope) else 0) or 0
    branch = {1: "up", -1: "down", 0: None}[direction]
    fixed = {}; setpoint = {}; tol = {}
    moving = None                            # Bug 3a: a "fixed" axis that is actually moving
    for ax in fixed_axes:
        cv_raw = pd.to_numeric(sub.iloc[a:b][cmap.logical[ax]], errors="coerce").to_numpy(float)
        cv = cv_raw[np.isfinite(cv_raw)]
        fixed[ax] = float(np.median(cv)) if cv.size else float("nan")
        setpoint[ax] = fixed[ax]
        tol[ax] = float(np.ptp(cv)) if cv.size else 0.0
        # If a non-swept whitelisted axis drifts as much as a real sweep would, this
        # block is a transition / diagonal (e.g. T resetting while field steps), not a
        # clean sweep. Drop it. Real field-loops hold T to span~0.01 K (kept); real
        # T-ramps hold field to ~1 Oe (kept).
        if moving is None and normalized_span(cv_raw, _axis_tol(ax, cfg)) >= cfg.stability.span_drift_ratio_min:
            moving = ax
    if moving is not None:
        return None, moving
    return Segment(
        swept=Axis(name=swept, column=swept_col, unit=cmap.unit.get(swept, "")),
        direction=direction, branch=branch, fixed=fixed, tol=tol, setpoint=setpoint,
        idx=np.arange(blk.start + a, blk.start + b), confidence=1.0,
        x=xs, data={}, normalized=set(),
    ), None


def segment_sweeps(df, cmap, cfg, whitelist=DEFAULT_WHITELIST):
    """Segments in row order. Rows on either side of a time gap (detect/gaps.py,
    StabilityCfg.max_gap_s) are segmented independently and never stitched: each gap-free
    chunk goes through the unchanged pipeline below, and segment idx are positional rows of
    the whole frame. A file with no gap is one chunk, i.e. exactly the previous behaviour."""
    chunks = gap_chunks(df, cmap, cfg)
    if len(chunks) <= 1:
        return _segment_chunk(df, cmap, cfg, whitelist)
    segs = []
    for a, b in chunks:
        # A chunk shorter than the shortest admissible sweep cannot hold one. Without this
        # the whole-chunk fallback below would mint a 1-row "sweep" from a stray reading
        # logged after a pause.
        if b - a < cfg.stability.short_ramp_min_len:
            continue
        for s in _segment_chunk(df.iloc[a:b], cmap, cfg, whitelist):
            s.idx = s.idx + a
            segs.append(s)
    return segs


def _segment_chunk(df, cmap, cfg, whitelist=DEFAULT_WHITELIST):
    blocks = find_blocks(df, cmap, cfg, whitelist)
    if not blocks:                            # generic fallback: whole frame, single swept axis
        swept, conf, _ = select_swept_axis(df, cmap, cfg, whitelist)
        if swept is None:                     # Bug 6: no candidate axes -> no segments
            return []
        blocks = [Block(0, len(df), swept)]
    axes = _candidate_axes(cmap, whitelist)
    segs = []
    for blk in blocks:
        sub = df.iloc[blk.start:blk.end]
        swept = blk.swept_axis
        xb = pd.to_numeric(sub[cmap.logical[swept]], errors="coerce").to_numpy(float)
        xf = xb[np.isfinite(xb)]
        block_span = float(np.ptp(xf)) if xf.size else 0.0
        fixed_axes = [a for a in axes if a != swept]
        for (a, b) in split_by_direction(xb, cfg):
            seg, moving = _run_segment(sub, blk, a, b, xb, swept, fixed_axes, cmap, cfg)
            if seg is not None:
                segs.append(seg)
                continue
            # The run was rejected because `moving` changes across it. A loop sequence with
            # no settle rows between temperatures (return -5 -> 0 T at 155 K, then virgin
            # 0 -> +5 T at 151 K) gives ONE same-direction run holding two setpoints: the
            # run is two sweeps, not a transition. Split it where `moving` steps to a new
            # setpoint and keep each piece that is a sweep and passes the same 3a test.
            # Strictly additive: only runs already being discarded reach here.
            cv = pd.to_numeric(sub.iloc[a:b][cmap.logical[moving]], errors="coerce").to_numpy(float)
            for a2, b2 in _plateau_runs(cv, _axis_tol(moving, cfg), 1):
                if not _keep_run(xb, a + a2, a + b2, block_span, cfg):
                    continue
                piece, _ = _run_segment(sub, blk, a + a2, a + b2, xb, swept, fixed_axes, cmap, cfg)
                if piece is not None:
                    segs.append(piece)
    return _merge_consecutive(segs, df, cmap, axes, cfg)


def _merge_consecutive(segs, df, cmap, axes, cfg):
    """Bug 3b: merge consecutive (row-order) segments with the same swept axis, same
    direction, and matching fixed setpoints. Splits caused by settle gaps inside one
    physical ramp are stitched back into a single segment.

    "Matching" is within cluster_rel_tol AND within the axis' hold drift (drift_max). The
    relative test alone is 10 K at 200 K: on a loop sequence measured on cooling in 4 K
    steps it stitched the return sweep of one temperature to the virgin sweep of the next,
    and reported a held temperature that was never measured (153 K). Two halves of one
    physical ramp hold the same setpoint, so their medians differ by hold noise only."""
    if not segs:
        return segs
    rtol = cfg.stability.cluster_rel_tol
    out = [segs[0]]
    for s in segs[1:]:
        p = out[-1]
        same = (p.swept.name == s.swept.name and p.direction == s.direction)
        if same:
            fixed_axes = [a for a in axes if a != s.swept.name]
            for ax in fixed_axes:
                pa, sa = p.setpoint.get(ax), s.setpoint.get(ax)
                if pa is None or sa is None or np.isnan(pa) or np.isnan(sa):
                    continue
                scale = max(abs(pa), abs(sa), 1e-12)
                if abs(pa - sa) > min(rtol * scale, _axis_tol(ax, cfg)):
                    same = False
                    break
        if same:
            out[-1] = _stitch(p, s, df, cmap, axes)
        else:
            out.append(s)
    return out


def _stitch(p, s, df, cmap, axes):
    idx = np.concatenate([p.idx, s.idx])
    swept = p.swept.name
    swept_col = cmap.logical[swept]
    xs = pd.to_numeric(df.iloc[idx][swept_col], errors="coerce").to_numpy(float)
    fixed = {}; setpoint = {}; tol = {}
    for ax in [a for a in axes if a != swept]:
        cv = pd.to_numeric(df.iloc[idx][cmap.logical[ax]], errors="coerce").to_numpy(float)
        cv = cv[np.isfinite(cv)]
        fixed[ax] = float(np.median(cv)) if cv.size else float("nan")
        setpoint[ax] = fixed[ax]
        tol[ax] = float(np.ptp(cv)) if cv.size else 0.0
    return Segment(
        swept=Axis(name=swept, column=swept_col, unit=cmap.unit.get(swept, "")),
        direction=p.direction, branch=p.branch, fixed=fixed, tol=tol, setpoint=setpoint,
        idx=idx, confidence=min(p.confidence, s.confidence), x=xs, data={}, normalized=set(),
    )
