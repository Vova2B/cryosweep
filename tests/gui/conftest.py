import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")   # MUST be set before QApplication
import pathlib
import pytest
from PySide6.QtWidgets import QApplication

FIX = pathlib.Path(__file__).resolve().parent.parent / "core" / "fixtures"

@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app

@pytest.fixture
def vsm_path():
    return FIX / "vsm_synth.dat"

@pytest.fixture
def hall_path():
    return FIX / "hall_synth.dat"

@pytest.fixture
def hc_synth_path():
    return FIX / "hc_synth.dat"

@pytest.fixture
def hall_long_synth_path():
    return FIX / "hall_long_synth.dat"

@pytest.fixture(autouse=True)
def _isolate_preset_store(tmp_path, monkeypatch):
    import cryosweep_gui.presets_io as pio
    monkeypatch.setattr(pio, "default_store_path", lambda: tmp_path / "presets.json")
    # BLOCKER B3: default_store_path alone is NOT enough once a legacy fallback exists. The
    # patched new path is absent in every GUI test, so an unpatched legacy_store_path would
    # send all 20+ MainWindow-building tests to the developer's real
    # ~/.ppms_v2_plot_presets.json — measured: 5 failures, and a suite that is a function of
    # $HOME (green here, red in CI, able to mask a real regression).
    monkeypatch.setattr(pio, "legacy_store_path", lambda: tmp_path / "legacy-absent.json")
    # S1: the schema-3 file is a second read-only seed; it must never reach $HOME either
    monkeypatch.setattr(pio, "previous_store_path", lambda: tmp_path / "previous-absent.json")
    assert not (tmp_path / "presets.json").exists()
    assert not (tmp_path / "legacy-absent.json").exists()
    yield

_HALL_TDEP_SYNTH = FIX / "hall_tdep_synth.dat"
# Same geometry plus the bridge-1 Std. Dev. column: the noiseless fixture publishes no
# carrier density since the residual-sigma floor, so kinds that need an n series use this.
_HALL_TDEP_STD_SYNTH = FIX / "hall_tdep_std_synth.dat"


@pytest.fixture
def hall_tdep_synth_path():
    assert _HALL_TDEP_SYNTH.exists(), _HALL_TDEP_SYNTH
    return _HALL_TDEP_SYNTH


@pytest.fixture
def hall_tdep_std_synth_path():
    assert _HALL_TDEP_STD_SYNTH.exists(), _HALL_TDEP_STD_SYNTH
    return _HALL_TDEP_STD_SYNTH


# Same logical-key indirection as tests/core/conftest.py. Duplicated rather than imported:
# the two suites are independent packages and this project keeps helpers module-local.
#: Local-only development markers; see tools/real_data.py for the same list and rationale.
#: NOT a `.git` walk — cryosweep is its own repo nested in the dev tree, so the nearest
#: `.git` is the app's own and every key would silently resolve to None.
_DEV_MARKERS = ("real_data_map.json", "docs/superpowers/pq-reference-gallery")


def _real(key):
    import json
    p = pathlib.Path(__file__).resolve()
    root = next((d for d in (p, *p.parents)
                 if any((d / m).exists() for m in _DEV_MARKERS)), p.parents[2])
    m = root / "real_data_map.json"
    rel = ""
    if m.exists():
        try:
            rel = json.loads(m.read_text()).get(key) or ""
        except (ValueError, OSError):
            rel = ""
    f = (root / rel) if rel else None
    return f if (f is not None and f.exists()) else None


def require_real(key):
    f = _real(key)
    if f is None:
        pytest.skip(f"local-only measurement file for key {key!r} is not available")
    return f


# --- the foreign-import guard: same as tests/core/conftest.py, duplicated on purpose (the
# two suites share no helpers). A `pytest tests/gui` run never loads the core conftest.
APP_ROOT = pathlib.Path(__file__).resolve().parents[2]
_ALLOW_FOREIGN_IMPORT = "CRYOSWEEP_ALLOW_FOREIGN_IMPORT"


def foreign_import_problem(core_file, app_root, env):
    """Why the imported `cryosweep_core` (its `__file__`) is not under `app_root`, or None."""
    if env.get(_ALLOW_FOREIGN_IMPORT) == "1":
        return None
    root = pathlib.Path(app_root).resolve()
    if core_file is None:
        return (f"cryosweep_core has no __file__ (a namespace package?); this checkout is "
                f"{root}. Set {_ALLOW_FOREIGN_IMPORT}=1 to run anyway.")
    core = pathlib.Path(core_file).resolve()
    if core.is_relative_to(root):
        return None
    return (f"the imported cryosweep_core is {core}, outside this checkout {root}: the suite "
            f"would test another tree. Run pytest from the checkout root with its own "
            f"install, or set {_ALLOW_FOREIGN_IMPORT}=1 to run anyway.")


def pytest_report_header(config):
    import cryosweep_core
    return f"cryosweep_core: {cryosweep_core.__file__}"


def pytest_collection_modifyitems(session, config, items):
    # Not at import time: pytest.exit from a conftest import becomes exit 2.
    import cryosweep_core
    msg = foreign_import_problem(getattr(cryosweep_core, "__file__", None), APP_ROOT,
                                 os.environ)
    if msg:
        pytest.exit(msg, returncode=4)


@pytest.fixture
def hall_real_path():
    return require_real("hall")


@pytest.fixture
def vsm_real_path():
    return require_real("vsm")


@pytest.fixture
def tto_real_path():
    return require_real("tto")


@pytest.fixture
def hc_path():
    return require_real("hc")


@pytest.fixture(autouse=True)
def _isolate_qsettings(tmp_path, monkeypatch):
    """Window geometry and the last export folder persist through QSettings (GUI batch 2).
    Every test gets its own INI file so the suite never reads or writes the developer's real
    settings and no test sees another's remembered geometry or folder."""
    from PySide6.QtCore import QSettings
    import cryosweep_gui.settings as gs
    ini = tmp_path / "cryosweep-gui.ini"
    monkeypatch.setattr(gs, "app_settings",
                        lambda: QSettings(str(ini), QSettings.Format.IniFormat))
    yield


@pytest.fixture(autouse=True)
def _sync_tab_switch(monkeypatch):
    """GUI review U3a moved the tab-switch analysis onto a worker (MainWindow.async_reanalyze).
    Most GUI tests load a file and inspect the tab on the next line; they pin the synchronous
    seam here. test_o6e_refit_cache.py turns the shipped async path back on and tests it."""
    from cryosweep_gui.main_window import MainWindow
    monkeypatch.setattr(MainWindow, "async_reanalyze", False)
    yield
