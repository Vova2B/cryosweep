"""What cryosweep makes of a file, as a flat {path: digest} signature (keyed baseline tests).

`test_realdata_fm_baseline.py` compares the signature of each local real-data file (or a row
window of it) with the one recorded in the local oracle when F0 was built. The signature holds
digests only -- never a value -- so the oracle and any failure message carry no measurement:
a mismatch is reported by `first_difference` as the first differing path.

What is covered: the detected probe, status, warning texts, the segmentation (axis, first and
last row of every segment) and the result envelope (`data`), walked to scalar leaves. Floats
are rounded to `SIG_DIGITS` significant digits before hashing, so a last-bit change in a
library does not move the baseline while any change of an analysis outcome does. Long numeric
arrays contribute their length only (their content is pinned by the scalars derived from
them). A later PR that changes segmentation or an analysis by design updates the baseline and
states the change as a count of paths.
"""
from __future__ import annotations

import hashlib
import json
import math

SIG_DIGITS = 4
MAX_ARRAY = 8


def _round(x):
    if isinstance(x, bool) or x is None or isinstance(x, (int, str)):
        return x
    if isinstance(x, float):
        if not math.isfinite(x):
            return repr(x)
        return float(f"{x:.{SIG_DIGITS}g}")
    return str(x)


def _digest(value) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=True, default=str)
    return hashlib.sha256(raw.encode("ascii")).hexdigest()[:16]


def _walk(prefix, obj, out):
    if isinstance(obj, dict):
        for k in sorted(obj, key=str):
            _walk(f"{prefix}.{k}", obj[k], out)
    elif isinstance(obj, (list, tuple)):
        if len(obj) > MAX_ARRAY and all(isinstance(v, (int, float)) or v is None for v in obj):
            out[f"{prefix}#len"] = _digest(len(obj))
            return
        out[f"{prefix}#len"] = _digest(len(obj))
        for i, v in enumerate(obj):
            _walk(f"{prefix}[{i}]", v, out)
    else:
        out[prefix] = _digest(_round(obj))


def _window(rt, rows):
    if rows is None:
        return rt
    from cryosweep_core.model import RawTable
    a, b = rows
    return RawTable(df=rt.df.iloc[a:b].reset_index(drop=True), header=rt.header, path=rt.path)


def configs_from(spec: dict) -> dict:
    """{name: RunConfig} from {name: {"probe_override": ..., "<section>": {field: value}}}."""
    from cryosweep_core.config import RunConfig
    out = {}
    for name, s in sorted(spec.items()):
        top = {k: v for k, v in s.items() if not isinstance(v, dict)}
        cfg = RunConfig(**top)
        for section, fields in s.items():
            if isinstance(fields, dict):
                cfg = cfg.model_copy(update={section: getattr(cfg, section).model_copy(
                    update=fields)})
        out[name] = cfg
    return out


def file_signature(path, rows=None, configs=None) -> dict:
    """Signature of one `.dat` file (optionally rows [a, b)). `configs`: name -> RunConfig;
    default: the default configuration only."""
    from cryosweep_core.analyzers.dispatch import analyze_file
    from cryosweep_core.config import RunConfig
    from cryosweep_core.detect.sweeps import segment_sweeps
    from cryosweep_core.io.columns import canonicalize_columns
    from cryosweep_core.io.loader import load_dat
    from cryosweep_core.registry import build_default_registry

    rt = _window(load_dat(str(path)), rows)
    out = {"rows": _digest(len(rt.df))}
    df, cmap = canonicalize_columns(rt.df, rt.header)
    segs = segment_sweeps(df, cmap, RunConfig())
    out["segments#len"] = _digest(len(segs))
    for i, s in enumerate(segs):
        out[f"segments[{i}]"] = _digest([s.swept.name, s.direction, int(s.idx.min()),
                                         int(s.idx.max()), int(s.idx.size)])
    reg = build_default_registry()
    for name, cfg in sorted((configs or {"default": RunConfig()}).items()):
        res = analyze_file(rt, cfg, reg)
        out[f"{name}.status"] = _digest(res.status)
        out[f"{name}.warnings"] = _digest(sorted(res.warnings))
        _walk(f"{name}.data", res.data, out)
    return out


def tree_signature(root) -> dict:
    """Signature of a directory: one digest per file (relative path -> content digest)."""
    import pathlib
    root = pathlib.Path(root)
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out["file:" + _digest(p.relative_to(root).as_posix())] = hashlib.sha256(
                p.read_bytes()).hexdigest()[:16]
    return out


def source_sha256(path) -> str:
    """sha256 of a file, or of a directory's sorted (relative path, sha256) listing."""
    import pathlib

    def file_sha(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    p = pathlib.Path(path)
    if p.is_dir():
        listing = [[q.relative_to(p).as_posix(), file_sha(q)] for q in sorted(p.rglob("*"))
                   if q.is_file()]
        return hashlib.sha256(json.dumps(listing).encode()).hexdigest()
    return file_sha(p)


def first_difference(expected: dict, actual: dict):
    """The first path (sorted) whose digest differs or that only one side has; None if equal."""
    for k in sorted(set(expected) | set(actual)):
        if expected.get(k) != actual.get(k):
            return k
    return None
