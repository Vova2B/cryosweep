"""Consolidation stage C, D4: no silent no-ops. A figure option that acts on none of the drawn
kinds yields exactly one warning per option, naming the kinds it did not act on; none when it
acted on at least one. The same rule in compare mode (overlay) and for the deferred MR cases
(the mr_display aliases / mr_display / mr_layout on MR(T) and Kohler; raw_style on a part
without a raw loop).

No local data: examples/ and committed fixtures only.
"""
import functools
import json
import pathlib
import subprocess
import sys

import matplotlib
import matplotlib.pyplot as plt
import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting import options as O
from cryosweep_core.plotting.acted import track
from cryosweep_core.plotting.catalog import OverlayFile
from cryosweep_core.plotting.render import render_kind
from cryosweep_core.plotting.spec import PlotSpec
from cryosweep_core.registry import build_default_registry

matplotlib.use("Agg")
ROOT = pathlib.Path(__file__).resolve().parents[2]
EX = ROOT / "examples"
FIX = pathlib.Path(__file__).parent / "fixtures"


@functools.lru_cache(maxsize=None)
def _res(path):
    return analyze_file(load_dat(str(path)), RunConfig.load(), build_default_registry())


def _warn(res, kind, spec, used, overlay=None):
    results = [res, res] if overlay else res
    with track() as seen:
        fig = render_kind(results, kind, spec, overlay=overlay)
    plt.close(fig)
    probe = (res.data or {}).get("probe")
    return O.no_effect_warnings(used, [(kind, probe, seen)])


def _cli(*argv):
    r = subprocess.run([sys.executable, "-m", "cryosweep_cli", "plot", *argv],
                       capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    return json.loads(r.stdout)


def _no_effect(d):
    return [w for w in d["warnings"] if w.startswith(O.NO_EFFECT_PREFIX)]


def test_cli_one_warning_per_flag_naming_the_kind(tmp_path):
    d = _cli(str(EX / "resistivity_superconductor.dat"), "--plot-kind", "resistivity_rho_t",
             "--out", str(tmp_path / "a"), "--cw-tmin", "5", "--mr-display", "paired",
             "--thin", "3")
    w = _no_effect(d)
    assert len([x for x in w if "--cw-tmin" in x]) == 1
    assert len([x for x in w if "--mr-display" in x]) == 1
    assert all("resistivity_rho_t" in x for x in w)
    assert not any("--thin" in x for x in w)            # it acted: no warning


def test_cli_all_warns_only_when_no_drawn_kind_acted(tmp_path):
    d = _cli(str(EX / "resistivity_superconductor.dat"), "--all", "--out",
             str(tmp_path / "b"), "--lines-only", "--thin", "2")
    w = _no_effect(d)
    assert len([x for x in w if "--lines-only" in x]) == 1     # no MR loop kind was drawn
    assert not any("--thin" in x for x in w)


def test_mr_display_and_layout_not_applicable_on_mr_t_and_kohler():
    res = _res(FIX / "rho_mr_fm_synth.dat")
    for kind in ("resistivity_mr_pct_t", "resistivity_kohler"):
        for name, field, value in (("spec.mr_display", "mr_display", "paired"),
                                   ("spec.mr_display", "mr_display", "lines_even"),
                                   ("spec.mr_layout", "mr_layout", "stacked")):
            spec = PlotSpec().model_copy(update={field: value})     # the CLI path
            w = _warn(res, kind, spec, [(name, f"{field} {value}")])
            assert len(w) == 1 and f"not applicable to {kind}" in w[0], (kind, value, w)


def test_raw_style_on_a_part_without_a_raw_loop_says_so():
    res = _res(FIX / "rho_mr_fm_synth.dat")
    w = _warn(res, "resistivity_mr_pct", PlotSpec(mr_parts="even", raw_style="lines",
                                                 mr_display="measured"),
              [("spec.raw_style", "--raw-style lines")])
    assert len(w) == 1 and "nothing to act on in resistivity_mr_pct" in w[0]
    ok = _warn(res, "resistivity_mr_pct", PlotSpec(mr_parts="even+raw", raw_style="lines",
                                                  mr_display="paired"),
               [("spec.raw_style", "--raw-style lines")])
    assert ok == []


def test_compare_mode_ignores_the_mr_display_and_says_so():
    res = _res(FIX / "rho_mr_fm_synth.dat")
    ov = [OverlayFile(0, "A"), OverlayFile(1, "B")]
    w = _warn(res, "resistivity_mr_pct", PlotSpec(mr_display="half"),
              [("spec.mr_display", "mr_display = half")], overlay=ov)
    assert len(w) == 1 and "resistivity_mr_pct" in w[0]
    single = _warn(res, "resistivity_mr_pct", PlotSpec(mr_display="half"),
                   [("spec.mr_display", "mr_display = half")])
    assert single == []


def test_nothing_drawn_gives_no_no_effect_warning():
    assert O.no_effect_warnings([("spec.thin", "--thin 2")], []) == []
