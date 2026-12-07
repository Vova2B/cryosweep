"""Figure request 2a: the channel-label field in the Legend group (display only)."""
from cryosweep_core.plotting.spec import GlobalStyle


def _panel(qapp):
    from cryosweep_gui.plot_controls import PlotControlsPanel
    from cryosweep_core.registry import build_default_registry
    return PlotControlsPanel(build_default_registry())


def test_channel_labels_field_parses_and_emits(qapp):
    p = _panel(qapp)
    assert p._channel_labels.text() == ""
    got = []
    p.style_changed.connect(lambda s: got.append(dict(s.channel_labels)))
    p._channel_labels.setText("1=Alpha; 2 = Beta two")
    p._channel_labels.editingFinished.emit()
    assert p.style.channel_labels == {1: "Alpha", 2: "Beta two"}
    assert got and got[-1] == {1: "Alpha", 2: "Beta two"}


def test_channel_labels_field_ignores_malformed_items(qapp):
    p = _panel(qapp)
    p._channel_labels.setText("x=1; 3=Gamma; 4=")
    p._channel_labels.editingFinished.emit()
    assert p.style.channel_labels == {3: "Gamma"}


def test_channel_labels_field_syncs_from_style_and_resets(qapp):
    p = _panel(qapp)
    p.style = GlobalStyle(channel_labels={2: "B"})
    p._sync_styling_widgets()
    assert p._channel_labels.text() == "2=B"
    p._reset_styling()
    assert p._channel_labels.text() == "" and p.style.channel_labels == {}
