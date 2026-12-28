"""O6i G2: the declared role table changes no render of a shipped example (2026-11-15).

Steps 1-5 of O6i must leave the owner's shipped look exactly as it was; switching any kind's
role is the owner's later pick (step 6). So every kind an example backs must draw the same
with the table as with an empty table (= label inference only)."""
import pathlib
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from cryosweep_core.plotting import catalog

EX = pathlib.Path(__file__).resolve().parents[2] / "examples"


def _results():
    from cryosweep_core.analyzers.dispatch import analyze_file
    from cryosweep_core.config import HallCfg, RunConfig
    from cryosweep_core.io.loader import load_dat
    from cryosweep_core.registry import build_default_registry
    reg, base, out = build_default_registry(), RunConfig.load(), []
    for f in sorted(EX.glob("*.dat")):
        cfgs = [base]
        if f.name.startswith("hall"):   # the examples README settings for the Hall tabs
            cfgs += [base.model_copy(update={"probe_override": p,
                                             "hall": HallCfg(hall_channel=1, thickness_mm=0.5)})
                     for p in ("hall", "hall_tdep")]
        for cfg in cfgs:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out.append(analyze_file(load_dat(str(f)), cfg, reg))
    return out


def _sig(fig):
    return [(ln.get_marker(), round(ln.get_markersize(), 3), str(ln.get_markerfacecolor()),
             ln.get_linestyle(), round(ln.get_linewidth(), 3), len(ln.get_xdata()))
            for ax in fig.axes for ln in ax.get_lines()]


#: step 6, the owner's picks: kinds whose declared role deliberately differs from inference
#: (R9 round 7: sparse |B| Hall sweeps take the field role -> open markers)
OWNER_PICKS = {"hall_asym_vs_B"}


def test_declared_table_is_neutral_on_every_shipped_example(monkeypatch):
    from cryosweep_core.plotting.render import NothingToPlot, render_kind
    results = _results()
    table0 = dict(catalog.STYLE_ROLES)
    checked, diffs = 0, []
    for k in catalog.BUILTIN_PLOTKINDS:
        if k.key not in table0:
            continue
        r = next((r for r in results
                  if (r.data or {}).get("probe") == k.probe and k.series(r)), None)
        if r is None:
            continue
        sigs = []
        for table in (table0, {}):
            monkeypatch.setattr(catalog, "STYLE_ROLES", table)
            try:
                fig = render_kind([r], k.key)
            except NothingToPlot:
                sigs.append(None); continue
            sigs.append(_sig(fig)); plt.close(fig)
        checked += 1
        if sigs[0] != sigs[1]:
            diffs.append(k.key)
    assert checked >= 30 and set(diffs) <= OWNER_PICKS, (checked, diffs)
