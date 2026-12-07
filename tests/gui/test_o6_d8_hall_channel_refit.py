"""GUI review D8: editing the Hall channel box must refit like every other Hall input.

U3e: leave-field refits go through the shared InputPanel mechanism -- the panel emits
inputs_committed when a field is LEFT CHANGED (the tab coalesces those into one refit)."""
import os; os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_hall_channel_edit_requests_refit(qapp):
    from cryosweep_gui.inputs.hall import HallInputPanel
    p = HallInputPanel()
    p.wire_auto_refit()                          # ProbeTab does this
    hits = []
    p.inputs_committed.connect(lambda: hits.append(1))
    p.hall_channel_edit.editingFinished.emit()   # left unchanged: no refit
    assert hits == []
    p.hall_channel_edit.setText("3")
    p.hall_channel_edit.editingFinished.emit()
    assert hits == [1]
