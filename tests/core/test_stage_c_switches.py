"""Consolidation stage C, D5: the switches for layout-only fields (--no-fit-lines, --title,
--no-legend, --no-annotation) and the --no-* twins of the boolean flags, so a value a layout
file (or a --config) set to True can be switched off from the command line.

No local data: examples/ only.
"""
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from cryosweep_cli.__main__ import build_parser
from cryosweep_core.plotting import options as O

ROOT = pathlib.Path(__file__).resolve().parents[2]
RHO = ROOT / "examples" / "resistivity_superconductor.dat"


def _parse(*argv):
    return build_parser().parse_args(["plot", "x.dat", *argv])


@pytest.mark.parametrize("argv,dest,value", [
    ((), "fit_line", None), (("--no-fit-lines",), "fit_line", False),
    (("--fit-lines",), "fit_line", True),
    ((), "legend", None), (("--no-legend",), "legend", False),
    ((), "annotation", None), (("--no-annotation",), "annotation", False),
    (("--title", "T"), "title", "T"),
    ((), "lines_only", None), (("--lines-only",), "lines_only", True),
    (("--no-lines-only",), "lines_only", False),
    ((), "mr_raw_fallback", None), (("--no-mr-raw-fallback",), "mr_raw_fallback", False),
    ((), "tight", None), (("--no-tight",), "tight", False), (("--tight",), "tight", True),
    (("--no-ahe-branch",), "ahe_branch", False),
    (("--no-combine-repeat-loops",), "combine_repeat_loops", False),
    (("--no-hall-fit-through-origin",), "hall_fit_through_origin", False),
])
def test_switch_parses(argv, dest, value):
    assert getattr(_parse(*argv), dest) == value


def test_every_twin_is_registered_with_its_flag():
    for name, flags in (("spec.fit_line", ("--fit-lines", "--no-fit-lines")),
                        ("spec.legend_on", ("--legend", "--no-legend")),
                        ("spec.annotation", ("--annotation", "--no-annotation")),
                        ("spec.title", ("--title",)),
                        ("spec.loop_lines_only", ("--lines-only", "--no-lines-only")),
                        ("spec.mr_raw_fallback", ("--mr-raw-fallback", "--no-mr-raw-fallback")),
                        ("save.tight", ("--tight", "--no-tight"))):
        assert O.BY_NAME[name].cli == flags
    assert "--tight" not in O.CLI_NOT_OPTIONS


def _plot(tmp, name, *argv):
    out = tmp / f"{name}.png"
    r = subprocess.run([sys.executable, "-m", "cryosweep_cli", "plot", str(RHO), "--out",
                        str(out), *argv], capture_output=True, text=True, encoding="utf-8",
                       cwd=ROOT)
    d = json.loads(r.stdout)
    assert d["data"]["plot"], d["warnings"]
    import matplotlib.image as mpimg
    return mpimg.imread(out), d


def test_layout_true_is_switched_off_by_the_twin(tmp_path):
    """A layout file asking for a legend and the value block; the --no-* twins win."""
    lay = tmp_path / "lay.json"
    lay.write_text(json.dumps({"plots": [{"kind": "resistivity_rho_t",
                                          "spec": {"legend_on": True, "annotation": True}}]}),
                   encoding="utf-8")
    base, _ = _plot(tmp_path, "base", "--layout-file", str(lay))
    off, _ = _plot(tmp_path, "off", "--layout-file", str(lay), "--no-legend",
                   "--no-annotation")
    assert base.shape != off.shape or not np.array_equal(base, off)
    titled, _ = _plot(tmp_path, "titled", "--title", "a title")
    assert not np.array_equal(base, titled)
