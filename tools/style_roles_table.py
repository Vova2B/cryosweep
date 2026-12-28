"""List every built-in plot kind with the style role it gets (O6i G2, dev tool).

For each kind, render it on the first shipped example that backs it and report, per axes:
the x label, the role label inference picks (`_axis_role`), the role the catalog declares
(`PlotKind.style_role`) and the point counts of the marker-bearing data lines. Kinds no
example backs are listed as such (their declared role is still shown).

    python tools/style_roles_table.py [--md out.md]
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cryosweep_core.analyzers.dispatch import analyze_file  # noqa: E402
from cryosweep_core.config import RunConfig  # noqa: E402
from cryosweep_core.io.loader import load_dat  # noqa: E402
from cryosweep_core.plotting import roles  # noqa: E402
from cryosweep_core.plotting.catalog import BUILTIN_PLOTKINDS  # noqa: E402
from cryosweep_core.plotting.render import _RENDERERS  # noqa: E402
from cryosweep_core.registry import build_default_registry  # noqa: E402


def _hall_cfg(base, probe):
    """The examples README settings: Hall channel 1, 0.5 mm thick (synthetic geometry)."""
    from cryosweep_core.config import HallCfg
    return base.model_copy(update={"probe_override": probe,
                                   "hall": HallCfg(hall_channel=1, thickness_mm=0.5)})


def _results():
    reg = build_default_registry()
    out = []
    base = RunConfig.load()
    for f in sorted((ROOT / "examples").glob("*.dat")):
        # the Hall examples auto-detect as resistivity; the Hall probes need the override
        cfgs = [base] + ([_hall_cfg(base, p)
                          for p in ("hall", "hall_tdep")] if f.name.startswith("hall") else [])
        for cfg in cfgs:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    out.append((f.name, analyze_file(load_dat(str(f)), cfg, reg)))
            except Exception as e:  # an example that does not analyze is reported, not fatal
                print(f"# {f.name}: analyze failed: {e!r}", file=sys.stderr)
    return out


def _inferred(fig):
    """Role per axes from the raw renderer output, before any restyle."""
    rows = []
    for ax in fig.axes:
        lines = [ln for ln in ax.get_lines() if roles._has_marker(ln)]
        if not lines:
            continue
        r = roles._axis_role(ax)
        n = [int(np.count_nonzero(np.isfinite(np.asarray(ln.get_xdata(), float)))) for ln in lines]
        rows.append((ax.get_xlabel() or "(shared x)", r, n))
    return rows


def table():
    results = _results()
    out = []
    for k in BUILTIN_PLOTKINDS:
        fn = _RENDERERS.get(k.key)
        src = next(((n, r) for n, r in results
                    if (r.data or {}).get("probe") == k.probe and k.series(r)), None)
        declared = getattr(k, "style_role", "auto")
        if src is None or fn is None:
            out.append((k.key, k.probe, declared, "(no example)", None, []))
            continue
        try:
            # roles off for the probe: we want the label the renderer drew, untouched
            from cryosweep_core.plotting.spec import GlobalStyle
            fig = fn([src[1]], None, GlobalStyle(style_roles=False), None)
        except Exception as e:
            out.append((k.key, k.probe, declared, f"(render failed: {type(e).__name__})", None, []))
            continue
        for lab, r, n in _inferred(fig) or [("(no marker lines)", None, [])]:
            out.append((k.key, k.probe, declared, lab, r, n))
        plt.close(fig)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", help="also write a markdown table here")
    a = ap.parse_args(argv)
    rows = table()
    lines = ["| kind | probe | declared | x label | inferred | points per series |",
             "|---|---|---|---|---|---|"]
    for key, probe, dec, lab, inf, n in rows:
        nn = ",".join(map(str, n[:6])) + ("..." if len(n) > 6 else "")
        lines.append(f"| {key} | {probe} | {dec} | {lab} | {inf} | {nn} |")
    text = "\n".join(lines)
    print(text)
    if a.md:
        pathlib.Path(a.md).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
