"""O6i G1: the owner's role style must survive a GUI store save + reload and a `.style.json`
export (2026-11-15). Before the fix, `save_store` wrote every GlobalStyle field, so on reload
`marker_size`/`connect_lines` looked user-set and every role drew 3.0 pt markers, and dense
field loops kept their markers. None now means "auto" (role decides), and old stores holding
the old defaults (3.0 / True) migrate to auto once."""
import json
import pathlib
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from cryosweep_core.plotting.presets import PresetStore, load_store, save_store
from cryosweep_core.plotting.roles import apply_style_roles
from cryosweep_core.plotting.spec import STYLE_SCHEMA, GlobalStyle, PlotSpec

EX = pathlib.Path(__file__).resolve().parents[2] / "examples"


def _reloaded(tmp_path, store=None):
    save_store(store or PresetStore(), tmp_path / "presets.json")
    return load_store(tmp_path / "presets.json").global_style


def _fig(xlabel, x, y, style=None):
    from cryosweep_core.plotting.spec import eff_marker_size
    f, ax = plt.subplots()   # drawn as a renderer would: at the effective global size
    ax.plot(x, y, marker="o", ms=eff_marker_size(style) if style else 3.0, ls="-", label="s")
    ax.set_xlabel(xlabel); ax.legend()
    return f


def _dense_loop(style):
    H = np.concatenate([np.linspace(-9, 9, 400), np.linspace(9, -9, 400)])
    f = _fig("Magnetic Field (T)", H, np.tanh(H), style); apply_style_roles(f, style)
    ln = f.axes[0].get_lines()[0]; plt.close(f)
    return ln


def _tdep(style):
    T = np.linspace(2, 300, 600)
    f = _fig("Temperature (K)", T, 1 / T, style); apply_style_roles(f, style)
    ln = f.axes[0].get_lines()[0]; plt.close(f)
    return ln


def _sig(ln):
    return (ln.get_marker(), round(ln.get_markersize(), 3), str(ln.get_markerfacecolor()),
            ln.get_linestyle(), round(ln.get_linewidth(), 3), len(ln.get_xdata()))


def test_reloaded_store_keeps_the_owner_style_on_a_dense_loop(tmp_path):
    ln = _dense_loop(_reloaded(tmp_path))
    assert ln.get_marker() in ("None", "none", None, "")
    assert ln.get_linestyle() == "-" and ln.get_linewidth() == pytest.approx(1.0)


def test_reloaded_store_keeps_the_owner_style_on_tdep(tmp_path):
    assert _sig(_tdep(_reloaded(tmp_path))) == _sig(_tdep(GlobalStyle()))
    ln = _tdep(_reloaded(tmp_path))
    assert ln.get_markersize() == pytest.approx(5.0) and ln.get_linestyle() == "None"


def test_style_json_export_round_trip_keeps_the_owner_style():
    sj = GlobalStyle.model_validate(json.loads(GlobalStyle().model_dump_json()))
    assert _sig(_dense_loop(sj)) == _sig(_dense_loop(GlobalStyle()))
    assert _sig(_tdep(sj)) == _sig(_tdep(GlobalStyle()))


@pytest.mark.parametrize("kind,fname,probe", [
    ("vsm_moment_t", "magnetization_vsm.dat", None),               # tdep
    ("vsm_mh", "magnetization_vsm_multifield.dat", None),          # sparse field sweeps
    ("resistivity_mr", "hall_field_sweeps.dat", None),             # dense loops (159-162 pts)
    ("hall_rxy_vs_B", "hall_mixed_sweeps.dat", "hall")])           # Hall sparse sweeps
def test_real_render_unchanged_by_store_round_trip(tmp_path, kind, fname, probe):
    from cryosweep_core.analyzers.dispatch import analyze_file
    from cryosweep_core.config import HallCfg, RunConfig
    from cryosweep_core.io.loader import load_dat
    from cryosweep_core.registry import build_default_registry
    from cryosweep_core.plotting.render import render_kind
    cfg = RunConfig.load()
    if probe:   # the examples README settings for the Hall tab
        cfg = cfg.model_copy(update={"probe_override": probe,
                                     "hall": HallCfg(hall_channel=1, thickness_mm=0.5)})
    r = analyze_file(load_dat(str(EX / fname)), cfg, build_default_registry())
    sigs = []
    for st in (GlobalStyle(), _reloaded(tmp_path)):
        fig = render_kind([r], kind, style=st)
        sigs.append([_sig(ln) for ax in fig.axes for ln in ax.get_lines()])
        plt.close(fig)
    assert sigs[0] == sigs[1]


def test_none_means_auto_and_is_the_default():
    s = GlobalStyle()
    assert s.marker_size is None and s.connect_lines is None


def test_explicit_values_still_win(tmp_path):
    st = _reloaded(tmp_path, PresetStore(global_style=GlobalStyle(marker_size=7.0,
                                                                   connect_lines=False)))
    assert st.marker_size == 7.0 and st.connect_lines is False
    assert _tdep(st).get_markersize() == pytest.approx(7.0)


def test_v1_store_with_old_defaults_migrates_to_auto(tmp_path):
    p = tmp_path / "presets.json"
    p.write_text(json.dumps({"version": 1, "global_style": {"marker_size": 3.0,
                                                            "connect_lines": True,
                                                            "font_pt": 11.0}}))
    st = load_store(p)
    assert st.version == STYLE_SCHEMA     # 3 since figure request 5 (appended fields); v1 still migrates
    assert st.global_style.marker_size is None and st.global_style.connect_lines is None
    assert st.global_style.font_pt == 11.0


def test_v1_store_with_a_chosen_size_keeps_it(tmp_path):
    p = tmp_path / "presets.json"
    p.write_text(json.dumps({"global_style": {"marker_size": 6.0, "connect_lines": False}}))
    st = load_store(p).global_style
    assert st.marker_size == 6.0 and st.connect_lines is False


def test_v2_store_keeps_an_explicit_3pt(tmp_path):
    st = _reloaded(tmp_path, PresetStore(global_style=GlobalStyle(marker_size=3.0,
                                                                   connect_lines=True)))
    assert st.marker_size == 3.0 and st.connect_lines is True


def test_style_file_migration():
    from cryosweep_core.plotting.spec import migrate_style_dict
    old = {"marker_size": 3.0, "connect_lines": True, "dpi": 600}
    assert migrate_style_dict(old) == {"dpi": 600}
    new = {"style_schema": 2, "marker_size": 3.0, "connect_lines": True}
    assert migrate_style_dict(new) == {"marker_size": 3.0, "connect_lines": True}


def test_non_role_path_keeps_lines_and_3pt_when_auto():
    """style_roles=False: None must read as the historical True / 3.0, not as falsy."""
    from cryosweep_core.plotting.spec import eff_connect, eff_marker_size
    s = GlobalStyle(style_roles=False)
    assert eff_connect(s, PlotSpec()) is True and eff_marker_size(s) == 3.0
    assert eff_connect(s, PlotSpec(connect_lines=False)) is False


def test_no_raw_marker_size_or_connect_lines_readers():
    """Grep gate: every reader goes through eff_marker_size / eff_connect (None = auto)."""
    root = pathlib.Path(__file__).resolve().parents[2]
    bad = []
    for f in list((root / "cryosweep_core" / "plotting").glob("*.py")):
        if f.name == "spec.py":
            continue
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"\bstyle\.(marker_size|connect_lines)\b(?!\s*=[^=])", line):
                bad.append(f"{f.name}:{i}")
    assert not bad, bad
