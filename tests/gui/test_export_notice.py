"""The notice after "Export plots…": a kind that failed to render is named, a kind that
simply has no data in this file is not."""
from cryosweep_gui.probe_tab import export_notice


def test_plain_export():
    assert export_notice(3, [], "out") == "Exported 3 file(s) → out"


def test_gated_kinds_are_not_listed():
    assert export_notice(2, [("hall_n_t", "no series selected")], "out") == "Exported 2 file(s) → out"


def test_a_failed_render_is_named():
    msg = export_notice(2, [("hall_n_t", "no series"), ("hall_r2_t", "render failed: TypeError: boom")], "out")
    assert msg == "Exported 2 file(s) → out — not drawn: hall_r2_t (render failed: TypeError: boom)"
