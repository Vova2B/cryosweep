"""A ProbeTab collected by the cyclic GC must not raise from its event filter.

Root cause of an order-dependent failure (test_probe_tab_vsm_parity_with_direct_pipeline red
only in the full suite): an earlier test's ProbeTab sits in a reference cycle; when the cyclic
GC collects it, tp_clear empties the wrapper's __dict__ first, then the C++ widget is deleted,
its children send ChildRemoved/Destroy events to the filtered OutputPanel, and
ProbeTab.eventFilter read self.output -> AttributeError, raised inside whatever unrelated code
triggered that GC pass (here: the next test's PresetBar constructor)."""
import gc

from cryosweep_core.registry import build_default_registry
import cryosweep_gui.inputs.vsm   # noqa: F401  (register VSM panel)


def test_collected_probe_tab_event_filter_does_not_raise(qapp, recwarn):
    from cryosweep_gui.probe_tab import ProbeTab
    from cryosweep_gui.inputs.base import build_panel
    from PySide6.QtCore import QEvent
    tab = ProbeTab(probe="vsm", panel=build_panel("vsm"), registry=build_default_registry(),
                   get_raw=lambda: None, get_unit=lambda: "CGS")
    out = tab.output
    tab.__dict__.clear()         # what tp_clear does to a wrapper in a collected cycle
    # the filter still runs for the output panel's events while the C++ side lives on
    assert tab.eventFilter(out, QEvent(QEvent.Type.Resize)) is False
    del tab, out
    gc.collect()
