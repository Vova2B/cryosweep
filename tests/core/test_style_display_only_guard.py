"""O6i G5: style roles and fills are display only (2026-11-15). Rendering every kind of a
result -- with the owner style, with 2 K binning and with a forced fill -- must leave the
result JSON and every exported table byte-identical: binning averages what is DRAWN, never
the rows."""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from cryosweep_core.plotting.spec import GlobalStyle

EX = pathlib.Path(__file__).resolve().parents[2] / "examples"


def _snapshot(result, d):
    from cryosweep_core.io.export import export_result
    out = export_result(result, d / "run")
    files = {p.name: p.read_bytes() for p in sorted(d.glob("run*"))}
    return json.dumps(result.data, sort_keys=True, default=str), files, out


@pytest.mark.parametrize("fname", ["magnetization_vsm.dat", "magnetization_vsm_multifield.dat",
                                   "resistivity_superconductor.dat"])
def test_rendering_with_any_style_changes_no_row(tmp_path, fname):
    from cryosweep_core.analyzers.dispatch import analyze_file
    from cryosweep_core.config import RunConfig
    from cryosweep_core.io.loader import load_dat
    from cryosweep_core.plotting.catalog import BUILTIN_PLOTKINDS
    from cryosweep_core.plotting.render import NothingToPlot, render_kind
    from cryosweep_core.registry import build_default_registry
    r = analyze_file(load_dat(str(EX / fname)), RunConfig.load(), build_default_registry())
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    before = _snapshot(r, tmp_path / "a")
    kinds = [k.key for k in BUILTIN_PLOTKINDS
             if k.probe == (r.data or {}).get("probe") and k.series(r)]
    assert kinds
    for st in (GlobalStyle(), GlobalStyle(marker_fill="filled", marker_size=6.0),
               GlobalStyle(style_roles=False, marker_fill="open")):
        for k in kinds:
            try:
                plt.close(render_kind([r], k, style=st))
            except NothingToPlot:
                pass
    after = _snapshot(r, tmp_path / "b")
    assert before[0] == after[0]
    assert before[1] == after[1]
