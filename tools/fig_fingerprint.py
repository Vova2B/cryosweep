"""Run the cryosweep CLI of the tree on PYTHONPATH and record, for every figure it saves, a
layout-independent fingerprint (tools/compare_tips.py, verify round 1 S2).

    PYTHONPATH=<tree> python tools/fig_fingerprint.py <fingerprints.json> <cli args...>

The CLI runs in-process exactly as `python -m cryosweep_cli <cli args...>` (same stdout
envelope, same exit code); plotting.export.save_figure is wrapped so that, after each save,
the saved figure is described as JSON:

  body      what the figure SHOWS, independent of where things sit on the canvas: per axes
            (insets included, colour-bar axes left out) the scales, limits, axis labels,
            title, every line (gid, label, style, data), every collection (type, offsets,
            colours), every visible text (gid, text with its line breaks collapsed) except
            the declared ones below, and the legend's labels;
  declared  the visible text of the stage C declared artists: the figure caption
            (supxlabel), the MR note above the frame (gid mr_parts_note) and the "N series"
            box (gid legend-summary);
  legend    whether a legend is drawn, and its labels (T4 is allowed to change this);
  cbar      the number of colour-bar axes (T4).

Running this file as a script puts tools/ (not the tree) first on sys.path, so the tree under
test is the one on PYTHONPATH.
"""
from __future__ import annotations

import hashlib
import json
import sys

DECLARED_GIDS = ("mr_parts_note", "legend-summary")


def _sig(values) -> str:
    import numpy as np
    a = np.asarray(values, dtype=float).ravel()
    txt = ",".join("nan" if not np.isfinite(v) else f"{v:.6g}" for v in a)
    return hashlib.md5(txt.encode()).hexdigest()[:16] + f"/{a.size}"


def _color(c):
    from matplotlib.colors import to_hex
    try:
        return to_hex(c, keep_alpha=True)
    except (ValueError, TypeError):
        return str(c)


def _norm(text) -> str:
    return " ".join(str(text).split())


def _is_cbar(ax) -> bool:
    return ax.get_label() == "<colorbar>" or hasattr(ax, "_colorbar")


def _axes(ax, out):
    import numpy as np
    leg = ax.get_legend()
    d = {
        "scales": [ax.get_xscale(), ax.get_yscale()],
        "lim": [f"{v:.4g}" for v in (*ax.get_xlim(), *ax.get_ylim())],
        "labels": [_norm(ax.get_xlabel()), _norm(ax.get_ylabel()), _norm(ax.get_title())],
        "lines": [],
        "collections": [],
        "texts": [],
    }
    for ln in ax.lines:
        if not ln.get_visible():
            continue
        d["lines"].append([ln.get_gid(), ln.get_label() if not str(ln.get_label()).startswith(
            "_child") else "_", _color(ln.get_color()), str(ln.get_marker()),
            str(ln.get_linestyle()), f"{ln.get_linewidth():.3g}",
            f"{ln.get_markersize():.3g}", _color(ln.get_markerfacecolor()),
            _sig(np.asarray(ln.get_xdata(), float)), _sig(np.asarray(ln.get_ydata(), float))])
    for c in ax.collections:
        if not c.get_visible():
            continue
        try:
            off = c.get_offsets()
        except Exception:                       # noqa: BLE001 (any collection type)
            off = []
        d["collections"].append([type(c).__name__, c.get_gid(), _sig(off),
                                 _sig(np.asarray(c.get_facecolor(), float))])
    for t in ax.texts:
        if not t.get_visible() or not t.get_text():
            continue
        if t.get_gid() in DECLARED_GIDS:
            out["declared"].append(_norm(t.get_text()))
        else:
            d["texts"].append([t.get_gid(), _norm(t.get_text())])
    if leg is not None and leg.get_visible():
        out["legend"].append([_norm(x.get_text()) for x in leg.get_texts()])
    d["insets"] = []
    for ch in getattr(ax, "child_axes", []):
        if ch.get_visible():
            sub = {"declared": out["declared"], "legend": out["legend"]}
            d["insets"].append(_axes(ch, sub))
    return d


def fingerprint(fig) -> dict:
    out = {"body": [], "declared": [], "legend": [], "cbar": 0}
    for ax in fig.axes:
        if _is_cbar(ax):
            out["cbar"] += 1
            continue
        if ax.get_visible():
            out["body"].append(_axes(ax, out))
    cap = getattr(fig, "_supxlabel", None)
    if cap is not None and cap.get_visible() and cap.get_text():
        out["declared"].insert(0, _norm(cap.get_text()))
    sup = getattr(fig, "_suptitle", None)
    out["suptitle"] = _norm(sup.get_text()) if sup is not None else ""
    for sub in getattr(fig, "_cryosweep_split_children", None) or []:
        child = fingerprint(sub)
        out["body"].append({"split_child": child["body"]})
        out["declared"] += child["declared"]
        out["legend"] += child["legend"]
        out["cbar"] += child["cbar"]
    return out


def main(argv) -> int:
    fp_path, cli_args = argv[0], argv[1:]
    import pathlib
    from cryosweep_core.plotting import export
    records = {}
    orig = export.save_figure

    def save_and_fingerprint(fig, stem, *a, **k):
        path = orig(fig, stem, *a, **k)
        p = pathlib.Path(path)
        if p.suffix.lower() == ".png":
            records[p.name] = fingerprint(fig)
        return path
    export.save_figure = save_and_fingerprint
    import cryosweep_cli.__main__ as cli
    if hasattr(cli, "save_figure"):
        cli.save_figure = save_and_fingerprint
    try:
        code = cli.main(cli_args)
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
    pathlib.Path(fp_path).write_text(json.dumps(records, indent=1, ensure_ascii=False),
                                     encoding="utf-8")
    return int(code or 0)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
