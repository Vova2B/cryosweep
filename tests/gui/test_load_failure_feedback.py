"""GUI review 2026-11-14, D3: a file that cannot be read must say so on screen instead of
failing silently (the exception used to escape the Load button's slot to stderr)."""
import os; os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pathlib
import pytest

EX = pathlib.Path(__file__).resolve().parents[2] / "examples"


@pytest.mark.parametrize("content", [None, "", "hello world\nthis is not a PPMS file\n1,2,3\n",
                                     "[Header]\nTITLE,x\n[Data]\n"],
                         ids=["missing", "empty", "garbage", "header_only"])
def test_unreadable_file_reported_in_banner(qapp, tmp_path, monkeypatch, content):
    from cryosweep_gui import main_window as mw_mod
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow()
    win.load_path(EX / "magnetization_vsm.dat")
    raw_before = win.state.get_raw()
    bad = tmp_path / "bad_input.dat"
    if content is not None:
        bad.write_text(content, encoding="utf-8")
    monkeypatch.setattr(mw_mod.QFileDialog, "getOpenFileName",
                        staticmethod(lambda *a, **k: (str(bad), "")))
    win._on_load()                                     # must not raise out of the slot
    text = win.banner.text()
    assert "bad_input.dat" in text
    assert "could not load" in text.lower()
    assert "#b71c1c" in win.banner.styleSheet()        # error colour, not the neutral message
    # the previous file is still the loaded one, and the banner says which
    assert win.state.get_raw() is raw_before
    assert "magnetization_vsm.dat" in text
