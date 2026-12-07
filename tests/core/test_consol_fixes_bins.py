"""Consolidation verify round 1 (S1): --bin-segments that leave fewer than 40 bins keep the
default 2 K bins (not raw points) and say so in one accurate warning.

No local data: examples/ only.
"""
import functools
import pathlib
import warnings

import matplotlib
import matplotlib.pyplot as plt
import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting import acted
from cryosweep_core.plotting.render import caption_full, render_kind
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.registry import build_default_registry

matplotlib.use("Agg")
ROOT = pathlib.Path(__file__).resolve().parents[2]


@functools.lru_cache(maxsize=None)
def _res(name):
    return analyze_file(load_dat(str(ROOT / "examples" / name)), RunConfig.load(),
                        build_default_registry())


def _style(segs):
    st = GlobalStyle()
    return st.model_copy(update={"tdep": st.tdep.model_copy(update={"bin_segments": segs})})


def _npts(fig):
    from cryosweep_core.plotting.render import _plotted_data_lines
    return sorted(len(ln.get_xdata()) for a in fig.axes for ln in _plotted_data_lines(a))


@pytest.mark.parametrize("kind,segs", [("vsm_moment_t", [(2.0, 300.0, 10.0)]),
                                       ("inverse_chi", [(100.0, 200.0, 10.0)])])
def test_coarse_segments_keep_the_default_bins_and_warn(kind, segs):
    res = _res("magnetization_vsm.dat")
    default = render_kind(res, kind, PlotSpec(), GlobalStyle())
    n_default, cap_default = _npts(default), caption_full(default)
    plt.close(default)
    with warnings.catch_warnings(record=True) as rec, acted.track() as seen:
        warnings.simplefilter("always")
        fig = render_kind(res, kind, PlotSpec(), _style(segs))
    msgs = [str(w.message) for w in rec if "too coarse" in str(w.message)]
    assert len(msgs) == 1, [str(w.message) for w in rec]
    lo, hi, w = segs[0]
    assert msgs[0].startswith(f"--bin-segments {lo:g}:{hi:g}:{w:g} too coarse (")
    assert "< 40): kept the default 2 K bins" in msgs[0]
    assert _npts(fig) == n_default                 # the default bins, not raw readings
    assert caption_full(fig) == cap_default and "2 K bins" in cap_default
    assert "style.tdep.bin_segments" in seen       # reported by its own warning, once
    plt.close(fig)


def test_fine_enough_segments_do_not_warn():
    res = _res("magnetization_vsm.dat")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fig = render_kind(res, "vsm_moment_t", PlotSpec(),
                          _style([(2.0, 20.0, 0.5), (20.0, 300.0, 5.0)]))
    assert not [w for w in rec if "too coarse" in str(w.message)]
    assert "adaptive" in (caption_full(fig) or "")
    plt.close(fig)
