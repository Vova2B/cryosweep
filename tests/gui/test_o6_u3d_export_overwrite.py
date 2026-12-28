"""GUI batch 2, U3d: Export plots asks before overwriting existing files, and remembers the
last export folder (QSettings) instead of defaulting to the raw-data folder."""
import pathlib
from cryosweep_gui.main_window import MainWindow


def _vsm_tab(vsm_path):
    win = MainWindow(); win.load_path(str(vsm_path)); win.select_probe("vsm")
    return win, win.tabs.currentWidget()


def _fake_dialog(seen, out_dir, prefix="zz"):
    class FakeDialog:
        def __init__(self, entries, style, default_dir, pfx, parent=None):
            seen.setdefault("default_dirs", []).append(pathlib.Path(default_dir))
        def exec(self): return 1
        def assemble(self):
            return {"kinds": ["inverse_chi"], "formats": ["png"], "dpi": 300,
                    "tight": False, "out_dir": out_dir, "prefix": prefix}
    return FakeDialog


def test_existing_file_prompts_and_cancel_writes_nothing(qapp, vsm_path, monkeypatch, tmp_path):
    import cryosweep_gui.probe_tab as pt
    win, tab = _vsm_tab(vsm_path)
    (tmp_path / "zz_inverse_chi.png").write_bytes(b"old")
    seen = {}
    monkeypatch.setattr(pt, "ExportPlotsDialog", _fake_dialog(seen, tmp_path))
    monkeypatch.setattr(pt, "export_plots", lambda *a, **k: seen.setdefault("exported", True) and [])
    monkeypatch.setattr(pt, "_confirm_overwrite",
                        lambda parent, paths: seen.update(asked=[p.name for p in paths]) or False)
    tab._on_export_plots()
    assert seen["asked"] == ["zz_inverse_chi.png"]
    assert "exported" not in seen
    monkeypatch.setattr(pt, "_confirm_overwrite", lambda parent, paths: True)
    tab._on_export_plots()
    assert seen.get("exported")


def test_no_prompt_when_nothing_would_be_overwritten(qapp, vsm_path, monkeypatch, tmp_path):
    import cryosweep_gui.probe_tab as pt
    win, tab = _vsm_tab(vsm_path)
    seen = {}
    monkeypatch.setattr(pt, "ExportPlotsDialog", _fake_dialog(seen, tmp_path))
    monkeypatch.setattr(pt, "export_plots", lambda *a, **k: seen.setdefault("exported", True) and [])
    monkeypatch.setattr(pt, "_confirm_overwrite", lambda *a: (_ for _ in ()).throw(AssertionError))
    tab._on_export_plots()
    assert seen.get("exported")


def test_last_export_folder_is_remembered(qapp, vsm_path, monkeypatch, tmp_path):
    import cryosweep_gui.probe_tab as pt
    out = tmp_path / "exports"; out.mkdir()
    win, tab = _vsm_tab(vsm_path)
    seen = {}
    monkeypatch.setattr(pt, "ExportPlotsDialog", _fake_dialog(seen, out))
    monkeypatch.setattr(pt, "export_plots", lambda *a, **k: [])
    tab._on_export_plots()
    assert seen["default_dirs"][0] == pathlib.Path(vsm_path).parent    # first time: data folder
    win2, tab2 = _vsm_tab(vsm_path)                                     # "next session"
    tab2._on_export_plots()
    assert seen["default_dirs"][1] == out
