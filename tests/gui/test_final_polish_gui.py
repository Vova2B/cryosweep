"""Final-polish screenshot tour (2026-11-16), GUI side.

D4/D6: the note strip and the result table showed raw result keys ("mh_loops:",
"capability:RRR", "ch1.", "rho_source", "anomalous_hall:") -- they must read as labels.
Item 6: a late or duplicate reanalysis signal (`_on_reanalyzed` with no job in flight, or
from a worker that is no longer the current one) crashed with "cannot unpack NoneType"; it
must be ignored.
"""
import os; os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pathlib
import re

import pytest

from cryosweep_core.io.loader import load_dat
from cryosweep_core.config import RunConfig
from cryosweep_core.registry import build_default_registry
from cryosweep_core.analyzers.dispatch import analyze_file

EX = pathlib.Path(__file__).resolve().parents[2] / "examples"
_REG = build_default_registry()


def _data(fname, probe=None, **hall):
    cfg = RunConfig.load(probe_override=probe) if probe else RunConfig()
    for k, v in hall.items():
        setattr(cfg.hall, k, v)
    return analyze_file(load_dat(str(EX / fname)), cfg, _REG).data


_RAW_KEY = re.compile(r"^[a-z]+(_[a-zA-Z]+)+\b|^capability:|^ch\d+\.")

_CASES = [("magnetization_vsm.dat", None, {}),
          ("resistivity_semiconductor.dat", None, {}),
          ("hall_field_sweeps.dat", "hall", {"hall_channel": 1}),
          ("hall_temperature_dependence.dat", "hall_tdep",
           {"hall_channel": 1, "thickness_mm": 0.5}),
          ("heat_capacity.dat", None, {}),
          ("thermal_transport.dat", None, {})]


@pytest.mark.parametrize("fname,probe,hall", _CASES)
def test_table_rows_carry_labels_not_raw_keys(fname, probe, hall):
    from cryosweep_gui.output_panel import flatten_rows
    raw = [k for k, _v in flatten_rows(_data(fname, probe, **hall)) if _RAW_KEY.search(k)]
    assert not raw, raw


@pytest.mark.parametrize("fname,probe,hall", _CASES)
def test_note_strip_names_capabilities_by_label(fname, probe, hall):
    from cryosweep_gui.output_panel import _capability_hint
    hint = _capability_hint(_data(fname, probe, **hall))
    assert not re.search(r"\b[a-z]+(_[a-z]+)+:", hint), hint


def test_every_core_capability_has_a_label():
    import cryosweep_core.analyzers as an
    from cryosweep_gui.output_panel import _CAP_LABELS
    root = pathlib.Path(an.__file__).parent
    names = set()
    for f in root.glob("*.py"):
        names |= set(re.findall(r'name\s*=\s*"([A-Za-z_]+)"', f.read_text(encoding="utf-8")))
    names -= {"rich_field_recommended"}            # advisory, never shown in the strip
    missing = sorted(n for n in names if n not in _CAP_LABELS)
    assert not missing, missing


# ---------------- item 6: a late reanalysis signal is ignored ----------------
def test_on_reanalyzed_without_a_job_is_ignored(qapp):
    from cryosweep_gui.main_window import MainWindow
    from cryosweep_gui.worker import _error_result
    win = MainWindow()
    tab = win.tabs.currentWidget()
    tab._reanalyze_job = None
    tab._on_reanalyzed(_error_result("late", probe=tab.probe))   # must not raise


def test_a_superseded_workers_signal_is_ignored(qapp):
    """Worker A finished (thread stopped) but its queued `done` had not been delivered when a
    second request started worker B: A's signal must not consume B's job."""
    from PySide6.QtCore import QObject, Signal
    from cryosweep_gui.main_window import MainWindow
    from cryosweep_gui.worker import _error_result

    class _W(QObject):
        done = Signal(object)

    win = MainWindow()
    tab = win.tabs.currentWidget()
    delivered = []
    a, b = _W(), _W()
    a.done.connect(tab._on_reanalyzed)
    b.done.connect(tab._on_reanalyzed)
    tab._reanalyze_job = (("k",), lambda t, r: delivered.append(r))
    tab._reanalyze_worker = b
    a.done.emit(_error_result("stale", probe=tab.probe))
    assert tab._reanalyze_job is not None, "a stale worker consumed the live job"
    assert not delivered
